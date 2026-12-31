"""The standard test of a policy with the whole robot, B-F (rules: knowledge/tasks/ee_pitch.md, 3): the most likely motion of the 128 development starts (src/ee_motion/cache/cand_<NAME>.pt, physics of the gripper alone in phys_<NAME>.pt).

  python -m ee_whole_body.standard search NAME   -> cache/bf_<NAME>.pt         base only forwards, >= 0.1 m/s, friction, load, joints, collisions; planned pitch as asked for, axis of the hand within 5 deg of it
  python -m ee_whole_body.standard follow NAME   -> cache/bf_track_<NAME>.pt   the whole robot in the simulator, all that could be searched, found or not
  python -m ee_whole_body.standard decide NAME BASE  -> results/bf_<NAME>_decide.json; exit code 0: go on, 3: stop (rules: ee_pitch.md, 6)
  python -m ee_whole_body.standard report NAME [OTHER ..] -> results/bf_<NAME>.json, against the others start by start"""
import json
import sys

import torch

from . import HERE, OLD
from . import forward as F
from . import plans as PL

SIDES, D = PL.SIDES, F.D


def motions(name):
    """The 128 as in cache/chosen.pt, and what the gripper alone did."""
    name = name.split('+')[0]                                                # G_g2_25+P1: the same motions, another way of searching (free_pitch.py)
    from ee_geometry_rl import geometry as G
    from ee_geometry_rl.evaluate import pitch_of
    import main5 as M5
    c, j = (torch.load(OLD / f'cache/{f}_{name}.pt', map_location='cpu', weights_only=False) for f in ('cand', 'phys'))
    j, s, n = j['judged'], {k: v[:128].float() for k, v in c['scene'].items() if torch.is_tensor(v) and v.dim()}, c['ticks'].long()
    five = lambda z: torch.nn.functional.pad(z, (0, 5 - z.shape[-1])).float()
    T = int(n.max())
    k = torch.arange(T)[None].expand(128, T).minimum(n[:, None] - 1)[..., None].expand(-1, -1, 5)
    g = {q: v.cpu() for q, v in G.costs(dict(R=[c['motion'][q].to('cuda:0') for q in ('pref', 'vref')], ticks=c['ticks'].to('cuda:0'), tg=c['t_grasp'].to('cuda:0')), {q: v.to('cuda:0') for q, v in s.items()}).items()}
    fine = c['some'] if len(c.get('some', ())) == 128 else torch.ones(128, dtype=torch.bool)
    got = fine & (j['held_after'] > 0).cpu()
    flow = got & ((j['slowest'] >= .2) & (j['turn'] <= 90)).cpu()
    d = dict(pref=five(c['motion']['pref']).gather(1, k), ticks=n, scene=s, beam=j['beam'].long().cpu(), hold=j['hold'].long().cpu(), side=M5.side_of(s), v_hold=j['v_hold'].float().cpu())
    return d, dict(fine=fine, grasp=got, no_stop=flow, across=g['crossing'].bool(), rear=g['rear'], deep=g['deep'], seconds=n * .01, **{q: j[q].float().cpu() for q in ('v_hold', 'slowest', 'jerk', 'jerk_yaw', 'jerk_pitch') if q in j}, **pitch_of(c)), fine & (d['beam'] >= 0) & (d['hold'] > 0)


def some(d, i):
    return {k: {h: z[i] for h, z in v.items()} if isinstance(v, dict) else v[i] for k, v in d.items()}


def search(name):
    d, _, can = motions(name)
    i = can.nonzero()[:, 0]
    torch.save(F.solve_set({k: v for k, v in some(d, i).items() if k in ('pref', 'ticks', 'beam', 'hold', 'scene')}, False, old=None, pitch='cone', log=name) | dict(item=i), HERE / f'cache/bf_{name}.pt')


def tracked(name):
    d, own, can = motions(name)
    L = torch.load(HERE / f'cache/bf_{name}.pt', weights_only=False)
    e = some(d, L['item'])
    last = (e['ticks'] - 1) // 10
    return e | dict(x=PL.smooth(L['x'], last), last=last, rows=[('', int(a)) for a in L['item']]), own, L


def follow(name):
    from . import track as T
    T.run(data=tracked(name)[0], out=f'bf_track_{name}', hand=True), T.finish()


def pitch_of_axis(axis, yaw):
    """Pitch and roll [deg] of the hand from its axis (z of the TCP, level: straight down) and yaw."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    x, y, z = c * axis[..., 0] + s * axis[..., 1], -s * axis[..., 0] + c * axis[..., 1], axis[..., 2]
    return torch.atan2(-x, -z) / D, torch.asin(y.clamp(-1, 1)) / D


def attitudes(name):
    """Pitch and roll of the hand at the times of the simulator [n, L]: planned, in the motion of the search, measured in the simulator (yaw of each). -> dict, windows"""
    from model import Robot
    e, _, L = tracked(name)
    f = HERE / f'cache/bf_track_{name}.pt'
    X = torch.load(f, weights_only=False)
    N, T, r = len(L['item']), X['base'].shape[1], Robot(F.DEV)
    k = torch.arange(1, T + 1)[None]
    end = e['last'][:, None] * 10
    on = k <= end
    t = (k * .01).expand(N, T).minimum(end * .01)
    y = PL.at(e['x'], e['last'], t)[0].reshape(-1, 10)
    A = []
    for a in y.split(60000):
        a = a.to(F.DEV)
        H = r.stand(a[:, :3], a[:, 3:5].clamp(0, .252)) @ r.arm(a[:, 5:])
        A.append(torch.stack(pitch_of_axis(H[:, :3, 2], torch.atan2(H[:, 1, 0], H[:, 0, 0])), 1).cpu())
    s = torch.cat(A).view(N, T, 2)
    p = e['pref'][..., 4].gather(1, k.expand(N, T).minimum(e['ticks'][:, None] - 1)) / D
    m, q = pitch_of_axis(X['axis'], X['tcp_yaw'])
    near = (k >= e['beam'][:, None] - 30) & (k <= e['hold'][:, None] + 30) & on
    return dict(plan=p, search=s[..., 0], search_roll=s[..., 1], real=m, real_roll=q), near, on


def rows(name):
    """Everything per start [128]; what could not be searched has failed."""
    from .forward_report import rolling
    from .report import measure
    e, own, L = tracked(name)
    full = lambda v, fill=0.: torch.full((128, *v.shape[1:]), fill, dtype=v.dtype).index_copy_(0, L['item'], v)
    r = {k: v for k, v in own.items()} | dict(side=motions(name)[0]['side'], whole=full(L['ok'], False), base_mean=full(L['mean_speed'], torch.nan), base_slowest=full(L['slowest'], torch.nan))
    r['conditions'] = L['kinds'][:, :14]
    r['main'] = r['no_stop'] & r['whole']
    r['around_main'] = r['main'] & ~r['across']
    f = HERE / f'cache/bf_track_{name}.pt'
    if f.exists():
        X = torch.load(f, weights_only=False)
        m, c = measure(X, e, X['item'])
        q = rolling(X, e)
        phi = F.both_edges({k: v.to(F.DEV) for k, v in e['scene'].items()})[0][:, 0].cpu()
        t = torch.arange(1, X['base'].shape[1] + 1)[None]
        near = (t >= e['beam'][:, None] - 30) & (t <= e['hold'][:, None] + 30)
        from pose import FLIP, matrix
        p = c['p']
        want = (matrix(X['tcp_yaw'].flatten(), p[..., 4].flatten()) * torch.tensor(FLIP))[:, :3, 2].view(*p.shape[:2], 3) if 'axis' in X else None
        r |= {k: full(m[k]) for k in ('success', 'upright', 'good_tcp', 'grasped', 'tcp_grasp', 'yaw_grasp', 'touches_part')} | dict(rolls_on=full(q['rolls_on'], False), sim_slowest=full(q['slowest_all'], torch.nan), sim_mean=full(q['mean'], torch.nan), sim_top=full(m['speed'], torch.nan), angle=full(torch.where(near, F.half_turn(X['base'][..., 2] - phi[:, None]).abs() / D, 0.).amax(1), torch.nan))
        if want is not None:
            A, near, on = attitudes(name)
            big = lambda v, w: torch.where(w, v.abs(), 0.).amax(1)
            for a, b, n in (('search', 'plan', 'search_minus_plan'), ('real', 'plan', 'real_minus_plan'), ('real', 'search', 'real_minus_search')):
                r[f'pitch_{n}_grasp'], r[f'pitch_{n}_all'] = full(big(A[a] - A[b], near), torch.nan), full(big(A[a] - A[b], on), torch.nan)
            mean = lambda v, w: (v * w).sum(1) / w.sum(1).clamp_min(1)
            k_, b_, h_ = torch.arange(1, near.shape[1] + 1)[None], e['beam'][:, None], e['hold'][:, None]
            for q, w in (('approach', on & (k_ < b_ - 30)), ('grasp', near), ('leaving', on & (k_ > h_ + 30))):       # signed: > 0: fingers lower than planned
                r[f'signed_search_{q}'], r[f'signed_real_{q}'] = full(mean(A['search'] - A['plan'], w), torch.nan), full(mean(A['real'] - A['plan'], w), torch.nan)
            r |= {f'roll_{a}_{w}': full(big(A[f'{a}_roll'], z), torch.nan) for a in ('search', 'real') for w, z in (('grasp', near), ('all', on))}
            for a in ('search', 'real'):
                for w in ('grasp', 'all'):
                    r[f'{a}_within_2_deg_{w}'] = full(big(A[a] - A['plan'], near if w == 'grasp' else on) <= 2., False)
            r['main_and_search_within_2_deg'] = r['main'] & r['search_within_2_deg_grasp']
            r['end_and_real_within_2_deg'] = r['no_stop'] & r['whole'] & r['success'] & r['rolls_on'] & r['real_within_2_deg_grasp']
            r['axis_grasp'] = full(torch.where(near, torch.rad2deg(torch.acos((want * X['axis']).sum(-1).clamp(-1, 1))), 0.).amax(1), torch.nan)
        r['end'] = r['no_stop'] & r['whole'] & r['success'] & r['rolls_on']
    return r


def report(name, *others):
    import evaluator5 as V
    from collision import PARTS
    ci = lambda v: [round(100 * x, 1) for x in V.ci(v.float())]
    q3 = lambda v: [round(float(z), 3) for z in v[torch.isfinite(v)].float().quantile(torch.tensor([.1, .5, .9]))] if bool(torch.isfinite(v).any()) else None
    shares = ('fine', 'grasp', 'no_stop', 'whole', 'main', 'around_main', 'end', 'main_and_search_within_2_deg', 'end_and_real_within_2_deg')
    out = dict(note=__doc__, sets={}, minus={})
    R = {n: rows(n) for n in (name, *others)}
    for n, r in R.items():
        masks = dict(all=torch.ones(128, dtype=torch.bool), **{s: r['side'] == j for j, s in enumerate(SIDES)})
        out['sets'][n] = dict(share={a: {k: ci(r[k][m]) for k in shares if k in r} | dict(starts=int(m.sum())) for a, m in masks.items()}, conditions_kept={k: int(v) for k, v in zip(F.KINDS, r['conditions'].sum(0))}, searched=len(r['conditions']),
                              of_all={k: q3(r[k][r['fine']]) for k in ('seconds', 'jerk', 'jerk_yaw', 'jerk_pitch', 'rear', 'deep', 'pitch_grasp', 'pitch_before', 'pitch_behind', 'pitch_rate', 'pitch_acceleration', 'pitch_jerk') if k in r}, of_the_grasps={k: q3(r[k][r['grasp']]) for k in ('v_hold', 'slowest')}, of_the_found={k: q3(r[k][r['whole']]) for k in ('base_mean', 'base_slowest', 'sim_mean', 'sim_slowest', 'sim_top', 'angle', 'tcp_grasp', 'yaw_grasp', 'axis_grasp') if k in r})
        if 'success' in r:
            w = r['whole']
            out['sets'][n]['attitude of the found ones, deg, largest error, 10 / 50 / 90 %'] = {k: q3(r[k][w]) for k in r if k.startswith(('pitch_search', 'pitch_real', 'roll_', 'signed_'))} | {k: [int((r[k] & w).sum()), int(w.sum())] for k in r if '_within_2_deg_' in k}
            out['sets'][n]['simulator, found ones'] = dict(motions=int(w.sum()), **{k: int((r[k] & w).sum()) for k in ('success', 'upright', 'good_tcp', 'grasped', 'rolls_on')}, touches={p: int(v) for p, v in zip(PARTS, (r['touches_part'][w] < 0).sum(0)) if v})
        if n != name:
            a = R[name]
            out['minus'][n] = {s: {k: ci(a[k][m].float() - r[k][m].float()) for k in shares if k in r and k in a} for s, m in masks.items()}
    json.dump(out, open(HERE / f'results/bf_{name}.json', 'w'), indent=1)
    for n, o in out['sets'].items():
        print(n, json.dumps({k: v for k, v in o.items()}))
    print('MINUS', json.dumps(out['minus']))


def decide(name, base):
    """Fixed before the training (ee_pitch.md, 6)."""
    a, b = rows(name), rows(base)
    s = lambda r, k: round(100 * float(r[k].float().mean()), 1)
    d = {k: [s(a, k), s(b, k)] for k in ('grasp', 'no_stop', 'whole', 'main', 'end')}
    rules = dict(grasp_at_least_85=d['grasp'][0] >= 85, main_above_the_base=d['main'][0] > d['main'][1], no_stop_not_much_worse=d['no_stop'][0] >= d['no_stop'][1] - 10, end_not_worse=d['end'][0] >= d['end'][1])
    json.dump(dict(values=d, rules=rules, go_on=all(rules.values())), open(HERE / f'results/bf_{name}_decide.json', 'w'), indent=1)
    print('DECIDE', d, rules)
    sys.exit(0 if all(rules.values()) else 3)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
