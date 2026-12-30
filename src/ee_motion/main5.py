"""Main training with whole motions as actions (rules: knowledge/tasks/ee_learning_design.md, 18 and 19): at most 97 updates of 4,096 motions, seed 0, new weights, mixture of Gaussians, pitch fixed at 0. Reward, physics and plans are those of train5.py.

  bash main5.sh                    everything below in order, stops where the rules say so
  python main5.py starts G         -> cache/main_starts_<G>.pt: 512 new tables and objects for part G, one set of starts per update (PhysX only to draw them)
  python main5.py train G          -> results/actor/main/log.jsonl, cache/main_state.pt (weights, optimiser, random numbers), cache/main_u<n>.pt every 5 updates
  python main5.py cands N          -> cand_M<N>_{mode,E1,draw}.pt on the 128 fixed starts (then candidates.py phys / solve)
  python main5.py judge N          -> results/actor/main/eval_<N>.json; exit code 3: a rule for stopping is met
  python main5.py latency N        -> results/actor/main/latency.json: time from the observation to the motion, one start
  python main5.py summary          -> results/actor/main/summary.json, figures/actor_main.png, best model"""
import json
import math
import os
import sys
import time

import torch

import actor5 as A
import candidates as C
import evaluator5 as V
import train5 as T5
from pose import HERE

DEV, D = A.DEV, A.D
PARTS_ = (25, 24, 24, 24)                                                    # updates per part: new tables and objects after about 100,000 motions; 397,312 motions in all
SIZES, SEEDS = (71, 72, 73, 74), (440077, 441077, 442077, 443077)
SET = dict(lr=3e-4, clip=.2, kl_stop=.1, entropy=1e-3, entropy_choice=.02)
OUT = HERE / 'results/actor/main'
SIDES = ('front', 'side', 'behind')
end_of = lambda g: sum(PARTS_[:g + 1])


def side_of(s):
    """0 front (< 45 deg from the way out over the nearest edge), 1 side, 2 behind (>= 135 deg): far_g.py."""
    d = s['p0'][:, :2] - s['obj'][:, :2]
    a = torch.atan2(d[:, 1], d[:, 0]) - torch.atan2(s['edge_n'][:, 1], s['edge_n'][:, 0])
    a = torch.rad2deg(torch.atan2(torch.sin(a), torch.cos(a)).abs())
    return (a >= 45).long() + (a >= 135).long()


def starts(g):
    g = int(g)
    sys.path.insert(0, str(C.FAR))
    os.environ['EE_SIM_EVENTS'] = str(HERE / 'results/sim_events.jsonl')
    import far_d5 as D5
    import far_eighteen as E
    import far_eval as FE
    f, n = HERE / f'cache/main_starts_{g}.pt', T5.STARTS
    assert not f.exists()
    c = D5.settings(n, 1, SIZES[g])
    env, out = E.env_of(c, FE.backend(c, tiles=1), 1, 'S1b', record=True), []
    env.gen.manual_seed(SEEDS[g]), torch.manual_seed(g)
    for _ in range(PARTS_[g]):
        env.reset(torch.ones(n, dtype=torch.bool, device=DEV))
        out.append({k: env.scene[k].clone().cpu() for k in ('centre', 'tyaw', 'half', 'top', 'thick', 'obj', 'region', 'edge_n', 'd', 'h', 'm', 'v_max')} | {q: x.clone().cpu() for q, x in zip(('p0', 'v0', 'a0'), env.ref)})
    T = torch.load(HERE / 'cache/starts_T.pt', weights_only=False)
    near = min(float((torch.cdist(o['half'].float(), T['half'].float()) + torch.cdist(o['obj'].float(), T['obj'].float()) + torch.cdist(o['p0'][:, :3].float(), T['p0'][:, :3].float())).min()) for o in out)
    print('STARTS', g, len(out), 'x', n, 'smallest difference to the 128 of the evaluation', round(near, 3), flush=True)
    torch.save(out, f)
    FE.leave()


def train(g):
    from reach5 import F1Pitch
    g, n, state = int(g), T5.STARTS, HERE / 'cache/main_state.pt'
    pool = torch.load(HERE / f'cache/main_starts_{g}.pt', weights_only=False)
    row = torch.arange(n, device=DEV).repeat_interleave(A.GROUP)
    tiled = lambda s: {k: v[row] if torch.is_tensor(v) and v.dim() and len(v) == n else v for k, v in s.items()}
    t_all = time.time()
    world = T5.World(tiled({k: v.to(DEV) for k, v in pool[0].items()}))
    f1, e2 = F1Pitch(), V.Evaluator('E2')
    actor = A.Actor(A.observe(T5.ready(pool[0])).shape[1], seed=0).to(DEV)
    opt, gen, weight = torch.optim.Adam(actor.parameters(), SET['lr']), torch.Generator(device=DEV).manual_seed(SEEDS[0]), T5.W['whole']
    F = actor.net[0].in_features
    save = lambda u: torch.save(dict(net=actor.state_dict(), F=F, head='mixture', update=u, motions=u * n * A.GROUP), HERE / f'cache/main_u{u}.pt')
    if g == 0:
        assert not state.exists() and not OUT.exists(), 'there is a main training already'
        OUT.mkdir(parents=True)
        save(0)
        json.dump(dict(SET, seed=0, updates=PARTS_, starts=n, group=A.GROUP, reward=T5.W, not_allowed=T5.WORST, sizes=SIZES, start_seeds=SEEDS, head='mixture', components=A.PARTS, pitch='fixed at 0', parameters=sum(p.numel() for p in actor.parameters())), open(OUT / 'config.json', 'w'), indent=1)
        u = 0
    else:
        z = torch.load(state, map_location=DEV, weights_only=False)
        actor.load(z['net']), opt.load_state_dict(z['opt']), gen.set_state(z['gen'].cpu())
        u, weight = z['update'], z['weight']
        assert u == end_of(g - 1), (u, g)
    T5.W['whole'] = weight                                                   # halved by `judge` if E2 promises more than the search finds
    log = open(OUT / 'log.jsonl', 'a')
    for s0 in pool:
        t0, s = time.time(), tiled(T5.ready(s0))
        o, sd = A.observe(s), side_of(s)
        with torch.no_grad():
            k, c, x = actor.draw(o, gen)
            R, ticks, fine = T5.plans(s, k, x)
            t1 = time.time()
            j = world.run(s, R, ticks)
            t2 = time.time()
            p = T5.whole_probability(e2, f1, s, R, ticks)
            r, part = T5.reward(j, ticks * .01, p, fine)
            d = actor.dist(o)
            hc, hn = actor.head.entropies(d, (k, c, x))
        a, got, flow = A.advantage(r.view(n, A.GROUP)), fine & j['held_after'], (j['slowest'] >= .2) & (j['turn'] <= 90)
        m = lambda v, w=None: round(float(v.float().mean() if w is None else v[w].float().mean()), 4) if w is None or bool(w.any()) else None
        b = r.view(n, A.GROUP)
        std = actor.head.log_std.exp()
        q = dict(update=u, part=g, motions=len(r), reward=m(r), reward_error=round(float(b.mean(1).std() / n ** .5), 4), parts={h: m(v) for h, v in part.items()}, whole_weight=weight, strict_grasp=m(got), success=m(fine & j['success']), grasp_no_stop=m(got & flow), v_hold=m(j['v_hold'], got), slowest=m(j['slowest'], got),
                 whole_probability=m(p, fine), whole_probability_of_grasps=m(p, got), good_expected=m(p * (got & flow)), jerk=m(j['jerk'], fine), jerk_yaw=m(j['jerk_yaw'], fine), seconds=m(ticks * .01, fine), fine=m(fine),
                 why={h: m(fine & (j['why'] == i)) for i, h in enumerate(('', 'table', 'pushed', 'empty', 'drop', 'outside', 'time', 'no beam')) if i}, table_contact=m(fine & (j['contact'] > 2.)), kinds=[m(k == i) for i in range(3)], components=[m(c == i) for i in range(A.PARTS)], components_by_kind=[[m((k == i) & (c == h)) for h in range(A.PARTS)] for i in range(3)],
                 by_side={w: dict(share=m(sd == i), kinds=[m(k == h, sd == i) for h in range(3)], strict_grasp=m(got, sd == i), grasp_no_stop=m(got & flow, sd == i), whole_probability=m(p * fine, sd == i)) for i, w in enumerate(SIDES)},
                 std=dict(mean=m(std), least=round(float(std.min()), 3), largest=round(float(std.max()), 3)), entropy=m(hc + hn), entropy_choice=m(hc), entropy_numbers=m(hn), outside_of_the_range=m((x.abs() > 1)[actor.use[k]]), share_of_the_spread_within_a_start=round(float(b.var(1).mean() / b.var()), 3))
        q['update_'] = {h: round(v, 5) for h, v in A.update(actor, opt, o, k, c, x, a.reshape(-1), clip=SET['clip'], kl_stop=SET['kl_stop'], entropy=SET['entropy'], entropy_choice=SET['entropy_choice'], gen=gen).items()}
        assert all(bool(torch.isfinite(w).all()) for w in actor.parameters()), 'weights not finite'
        u += 1
        t3 = time.time()
        q |= dict(seconds_plans=round(t1 - t0, 1), seconds_physics=round(t2 - t1, 1), seconds_rest=round(t3 - t2, 1), motions_per_second=round(len(r) / (t3 - t0), 1), memory_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1))
        log.write(json.dumps(q) + '\n'), log.flush()
        print('UPDATE', u, q['reward'], q['strict_grasp'], q['grasp_no_stop'], q['whole_probability'], q['good_expected'], q['kinds'], flush=True)
        if u % 5 == 0 or u == end_of(g):
            save(u)
        torch.save(dict(net=actor.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), update=u, weight=weight), state)
    print('PART', g, 'done', round(time.time() - t_all), 's', flush=True)
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ evaluation
def policy(u):
    d = torch.load(HERE / f'cache/main_u{u}.pt', map_location=DEV, weights_only=False)
    return A.Actor(d['F'], head=d['head']).to(DEV).load(d['net'])


def shapes(s, k, x, points=24):
    """Plans as curves with the same number of points: approach and leaving each even in time. -> level places relative to the object [N, 2 * points, 2], heading of the grasp, angle of the leaving seen from the object, whole turns around the object, fine."""
    R, ticks, fine = T5.plans(s, k, x)
    p, N = R[0], len(x)
    i = torch.arange(N, device=DEV)
    rel = p[..., :2] - s['obj'][:, None, :2]
    on = torch.arange(p.shape[1], device=DEV)[None] < ticks[:, None]
    g = torch.where(on, rel.norm(dim=-1), 99.).argmin(1)
    u = torch.linspace(0, 1, points, device=DEV)[None]
    t = torch.cat((u * g[:, None], g[:, None] + u * (ticks - 1 - g)[:, None]), 1).round().long()
    q = rel[i[:, None], t]
    a = torch.atan2(rel[..., 1], rel[..., 0])
    far = (rel.norm(dim=-1) > .1) & on & (torch.arange(p.shape[1], device=DEV)[None] <= g[:, None])
    da = torch.diff(a, dim=1)
    turn = (torch.atan2(torch.sin(da), torch.cos(da)) * far[:, 1:]).sum(1)   # how far the approach goes around the object, with its sign
    return q, p[i, g, 3], a[i, (ticks - 1)], turn, fine


def different(s, k, x, few):
    """k, x: `few` motions per start [n * few]. -> mean over pairs and starts: distance of the curves [m], difference of the grasp heading and of the way around the object [deg]; share of pairs that go around on different sides (> 90 deg apart)."""
    n = len(x) // few
    q = C.tile(s, torch.arange(n, device=DEV).repeat_interleave(few))
    P, h, _, w, fine = (v.view(n, few, *v.shape[1:]) for v in shapes(q, k, x))
    i, j = torch.triu_indices(few, few, 1, device=DEV)
    ok = fine[:, i] & fine[:, j]
    d = (P[:, i] - P[:, j]).norm(dim=-1)
    ang = lambda a: torch.rad2deg(torch.atan2(torch.sin(a), torch.cos(a)).abs())
    m = lambda v: round(float(v[ok].float().mean()), 3)
    # shapes that differ by more than 0.3 m on the mean from one another, per start
    far = torch.zeros(n, few, few, device=DEV)
    far[:, i, j] = far[:, j, i] = d.mean(-1)
    count = torch.zeros(n, device=DEV)
    kept = torch.zeros(n, few, dtype=torch.bool, device=DEV)
    for a in range(few):
        new = fine[:, a] & ((far[:, a] > .3) | ~kept).all(1)
        kept[:, a] = new
        count += new
    return dict(curve_mean_m=m(d.mean(-1)), curve_approach_m=m(d[..., :P.shape[2] // 2].mean(-1)), curve_leaving_m=m(d[..., P.shape[2] // 2:].mean(-1)), curve_largest_m=m(d.amax(-1)), grasp_heading_deg=m(ang(h[:, i] - h[:, j])), way_around_deg=m(torch.rad2deg((w[:, i] - w[:, j]).abs())), other_side_of_the_object=m((w[:, i] - w[:, j]).abs() > math.pi / 2), shapes_apart_03_m=round(float(count.mean()), 2), of=few)


def variety(actor, s):
    """Do the components make different motions, or the same one four times?"""
    n, o = len(s['top']), A.observe(s)
    with torch.no_grad():
        d = actor.dist(o)
        i = torch.arange(n, device=DEV)
        k = d['kind'].argmax(1)
        P, few = d['part'][i, k].exp(), A.PARTS
        mean = d['mean'][i, k].reshape(n * few, -1)
        r, out = lambda v: v.repeat_interleave(few, 0), {}
        out['means_of_the_four_components'] = different(s, r(k), mean, few)
        c = P.argmax(1)
        gen = torch.Generator(device=DEV).manual_seed(9)
        noise = torch.randn(n * few, A.SIZE, device=DEV, generator=gen)
        out['four_drawn_from_one_component'] = different(s, r(k), r(d['mean'][i, k, c]) + r(d['log_std'][i, k, c].exp()) * noise, few)
        kk, _, x = actor.head.draw({q: r(v) for q, v in d.items()}, gen)
        out['four_drawn_from_the_policy'] = different(s, kk, x, few)
        out['four_random_actions'] = different(s, torch.multinomial(torch.tensor([.2, .4, .4], device=DEV), n * few, True, generator=gen), 2 * torch.rand(n * few, A.SIZE, device=DEV, generator=gen) - 1, few)
        used_ = P > .1
        out['components_with_more_than_10_percent_per_start'] = round(float(used_.sum(1).float().mean()), 2)
        out['share_of_the_most_probable_component'] = round(float(P.amax(1).mean()), 3)
        out['most_probable_component_over_the_starts'] = [round(float((c == h).float().mean()), 3) for h in range(few)]
        h = -(P * d['part'][i, k]).sum(1)
        out['component_known_from_the_start_bits'] = round(float((-(P.mean(0) * P.mean(0).log()).sum() - h.mean()) / math.log(2)), 3)
    return out


def cands(u, how=('mode', 'E1', 'draw')):
    """The three ways to use the policy; E1: eight drawn, those that fail the quick checks are out, E1 of stage 1 takes the best; ALL eight fail: no motion, counts as a failure, as for 256 random ones + E1 (stage1.pick)."""
    from reach5 import F1Pitch
    from stage1 import inputs, paths
    actor, f1, e1, e2 = policy(u), F1Pitch(), V.Evaluator('E1'), V.Evaluator('E2')
    s = T5.ready(torch.load(HERE / 'cache/starts_T.pt', weights_only=False))
    n = len(s['top'])
    o, gen = A.observe(s), torch.Generator(device=DEV).manual_seed(5)
    with torch.no_grad():
        sets = dict(mode=(*actor.most_likely(o), None), draw=(*actor.draw(o, gen), None))
        q = C.tile(s, torch.arange(n, device=DEV).repeat_interleave(8))
        k, c, x = actor.draw(A.observe(q), gen)
        rank = torch.full((8 * n,), -1., device=DEV)
        for h in range(3):
            b = (k == h).nonzero()[:, 0]
            if len(b):
                z = C.tile(q, b) if len(b) < len(k) else q
                m, cnt, _ = paths(z, h, A.to_plan(x[b]))
                g = C.look(m, z, h, f1)
                rank[b] = torch.where(g['ok'], e1(*inputs(m, cnt, z, f1))['rank']['joint'], -1.)
        best = torch.arange(n, device=DEV) * 8 + rank.view(n, 8).argmax(1)
        some = rank.view(n, 8).amax(1) >= 0
        sets['E1'] = (k[best], c[best], x[best], some)
    for name in how:
        k_, c_, x_, extra = sets[name]
        R, ticks, fine = T5.plans(s, k_, x_)
        on = torch.arange(R[0].shape[1], device=DEV)[None] < ticks[:, None]
        tg = torch.where(on, (R[0][..., :2] - s['obj'][:, None, :2]).norm(dim=-1), 99.).argmin(1) * .01 + .01
        ok = fine if extra is None else fine & extra
        torch.save(dict(name=f'M{u}_{name}', motion={h: v.cpu() for h, v in zip(('pref', 'vref', 'aref', 'jref'), R)}, ticks=ticks.cpu(), t_grasp=tg.cpu(), scene={h: v.cpu() for h, v in s.items() if torch.is_tensor(v) and v.dim() and len(v) == n}, action=x_.cpu(), kind=k_.cpu(), part=c_.cpu(), some=ok.cpu(),
                        checks_passed_of_eight=(rank.view(n, 8) >= 0).sum(1).cpu(), p_whole=T5.whole_probability(e2, f1, s, R, ticks).cpu(), starts=n), HERE / f'cache/cand_M{u}_{name}.pt')
        print('CAND', u, name, 'counted', round(float(ok.float().mean()), 3), 'all eight refused', int((~some).sum()), flush=True)
    json.dump(variety(actor, s), open(OUT / f'variety_{u}.json', 'w'), indent=1)


def table(name, c=None):
    """One set on the fixed starts: shares, by direction of the start, promise of E2 against the search."""
    import stage1 as S1
    c = c or torch.load(HERE / f'cache/cand_{name}.pt', weights_only=False)
    m, w = c['some'], (HERE / f'cache/whole_{name}.pt').exists()
    j = torch.load(HERE / f'cache/phys_{name}.pt', weights_only=False)['judged']
    flow = (j['slowest'] >= .2) & (j['turn'] <= 90)
    o = dict(strict_grasp=j['held_after'] & m, success=j['success'] & m, no_stop_of_the_gripper=j['held_after'] & m & flow, limits=m)
    if w:
        G = {k: v[0] for k, v in S1.outcome(name, m)[0].items()}
        roll = (G['whole'] > 0) & (G['base_slowest'] >= .1)
        o |= dict(whole=G['whole'], whole_and_base_does_not_stop=roll, good=G['good'], good_and_base_does_not_stop=G['good_base'])
    o = {k: v.float() for k, v in o.items()}
    sd, kind = side_of(c['scene']), c['kind'] if 'kind' in c else c['quick']['kind']
    g = j['held_after'] & m
    r = {k: V.ci(v) for k, v in o.items()}
    if w:
        r['base_does_not_stop_among_the_found'] = round(float(o['whole_and_base_does_not_stop'].sum() / o['whole'].sum().clamp_min(1)), 4)
    r |= {k: round(float(v[g].float().mean()), 3) for k, v in dict(v_hold=j['v_hold'], slowest=j['slowest'], jerk=j['jerk'], jerk_yaw=j['jerk_yaw'], seconds=c['ticks'] * .01).items()}
    r['kinds'] = [round(float((kind == i).float().mean()), 3) for i in range(3)]
    r['by_side'] = {q: dict(starts=int((sd == i).sum()), kinds=[round(float((kind[sd == i] == h).float().mean()), 3) for h in range(3)], **{k: round(float(v[sd == i].mean()), 3) for k, v in o.items()}) for i, q in enumerate(SIDES)}
    if 'p_whole' in c and w:
        p, y = c['p_whole'][m], o['whole'][m]
        f = lambda t: dict(said_to_exist=int((p >= t).sum()), of_these_not_found=round(float((y[p >= t] == 0).float().mean()), 3) if (p >= t).any() else None)
        r['E2_against_the_search'] = dict(motions=int(m.sum()), said=round(float(p.mean()), 4), found=round(float(y.mean()), 4), at_05=f(.5), at_08=f(.8), found_although_below_05=round(float((y[p < .5] > 0).float().mean()), 3) if (p < .5).any() else None, auc=round(V.auc(p, y), 3) if 0 < y.mean() < 1 else None)
    return r, o


def random256():
    c, z = torch.load(HERE / 'cache/cand_T_E1.pt', weights_only=False), torch.load(HERE / 'cache/cand_T_N1.pt', weights_only=False)
    return table('T_E1', dict(c, some=z['some'] & c['some']))


def judge(u):
    u = int(u)
    sets, O = {}, {}
    for q in ('mode', 'E1', 'draw'):
        sets[q], O[q] = table(f'M{u}_{q}')
    sets['random 256 + E1'], O['r'] = random256()
    pair = {f'{a} - random 256 + E1': {k: V.ci(O[a][k] - O['r'][k]) for k in O['r'] if k in O[a]} for a in ('mode', 'E1')}
    a, b, W = sets['mode'], sets['E1'], {}
    e = [sets[q]['E2_against_the_search'] for q in ('mode', 'E1')]
    n = sum(x['motions'] for x in e)
    gap = sum((x['said'] - x['found']) * x['motions'] for x in e) / n
    why = []
    if a['strict_grasp'][0] < .85:
        why.append('strict grasp of the most probable motion below 85 %')
    if u == end_of(1):
        if b['good'][0] < .5:
            why.append('200,000 motions: good below 50 % for 8 + E1')
        if a['whole'][0] <= .4609:
            why.append('200,000 motions: whole body of the most probable motion not above 46.1 %')
    z = torch.load(HERE / 'cache/main_state.pt', weights_only=False)
    halved = gap > .10 and z['update'] == u
    if halved:
        z['weight'] /= 2
        torch.save(z, HERE / 'cache/main_state.pt')
    out = dict(update=u, motions=u * 4096, sets=sets, paired=pair, E2_says_more_than_the_search_finds=round(gap, 4), whole_weight_halved=halved, variety=json.load(open(OUT / f'variety_{u}.json')), stop=why)
    json.dump(out, open(OUT / f'eval_{u}.json', 'w'), indent=1)
    s = lambda r: {k: r[k][0] for k in ('strict_grasp', 'no_stop_of_the_gripper', 'whole', 'whole_and_base_does_not_stop', 'good') if k in r}
    print('EVAL', u, {q: s(r) for q, r in sets.items()}, 'E2 - search', round(gap, 3), 'stop:', why, flush=True)
    sys.exit(3 if why else 0)


def latency(u, rounds=60):
    """One start, nothing else on the GPU: observation -> one motion (mode), or eight drawn, checked and one taken by E1. Median and 90 % in ms, the first 10 rounds left out."""
    from reach5 import F1Pitch
    from stage1 import inputs, paths
    actor, f1, e1, out = policy(int(u)), F1Pitch(), V.Evaluator('E1'), {}
    S = T5.ready(torch.load(HERE / 'cache/starts_T.pt', weights_only=False))

    def mode(s):
        k, _, x = actor.most_likely(A.observe(s))
        return T5.plans(s, k, x)

    def eight(s):
        q = C.tile(s, torch.zeros(8, dtype=torch.long, device=DEV))
        k, _, x = actor.draw(A.observe(q), None)
        rank = torch.full((8,), -1., device=DEV)
        for h in range(3):
            b = (k == h).nonzero()[:, 0]
            if len(b):
                z = C.tile(q, b)
                m, cnt, _ = paths(z, h, A.to_plan(x[b]))
                rank[b] = torch.where(C.look(m, z, h, f1)['ok'], e1(*inputs(m, cnt, z, f1))['rank']['joint'], -1.)
        return T5.plans(s, k[rank.argmax()][None], x[rank.argmax()][None])

    with torch.no_grad():
        for name, fn in dict(mode=mode, E1=eight).items():
            T = []
            for r in range(rounds):
                s = C.tile(S, torch.tensor([r % 128], device=DEV))
                torch.cuda.synchronize()
                t = time.time()
                fn(s)
                torch.cuda.synchronize()
                T.append(1000 * (time.time() - t))
            out[name] = [round(float(torch.tensor(T[10:]).quantile(q)), 1) for q in (.5, .9)]
    print('LATENCY', out, flush=True)
    json.dump(out, open(OUT / 'latency.json', 'w'), indent=1)


def summary():
    """All evaluations of the main training side by side, best model, figure. Files of the short check are only read (its first policy has the same weights as this one: checked here)."""
    U = [end_of(g) for g in range(4)]
    o = A.observe(T5.ready(torch.load(HERE / 'cache/starts_T.pt', weights_only=False)))
    z = torch.load(HERE / 'cache/actor_short_first.pt', map_location=DEV, weights_only=False)
    with torch.no_grad():                                                    # the names of the weights changed in between, so the distributions are compared
        x, y = policy(0).dist(o), A.Actor(o.shape[1]).to(DEV).load(z['net'] if 'net' in z else z).dist(o)
    same = {k: float((x[k] - y[k]).abs().max()) for k in x}
    ev = {u: json.load(open(OUT / f'eval_{u}.json')) for u in U}
    L = [json.loads(l) for l in open(OUT / 'log.jsonl')]
    best = max(U, key=lambda u: (ev[u]['sets']['mode']['good'][0], ev[u]['sets']['E1']['good'][0]))
    T = {u: {q: table(f'M{u}_{q}') for q in ('mode', 'E1', 'draw')} for u in U}
    first, (_, R) = {q: table(f'A_first_{q}') for q in ('mode', 'E1')}, random256()
    O = {u: {q: v[1] for q, v in t.items()} for u, t in T.items()}
    d = lambda x, y: {k: V.ci(x[k] - y[k]) for k in x if k in y}
    out = dict(note='development starts (128), one motion per start, share with 95 %. whole: kinematic and geometric search, "not found" is not "impossible". best: chosen among the four by these same starts, so its value is a little too high',
               best=dict(update=best, model=f'cache/main_u{best}.pt'), largest_difference_of_the_first_policy_to_that_of_the_short_check=same, first={q: v[0] for q, v in first.items()}, draw_of_the_last=T[U[-1]]['draw'][0],
               paired={f'best {q} - first {q}': d(O[best][q], first[q][1]) for q in ('mode', 'E1')} | {f'best {q} - random 256 + E1': d(O[best][q], R) for q in ('mode', 'E1')} | {'best E1 - best mode': d(O[best]['E1'], O[best]['mode'])}
               | {f'{y} - {x} {q}': d(O[y][q], O[x][q]) for q in ('mode', 'E1') for x, y in zip(U, U[1:])})
    # starts where the most probable motion has no whole-body motion: does the search know another motion there?
    import stage1 as S1
    c = torch.load(HERE / 'cache/cand_T_N1.pt', weights_only=False)
    pool = S1.outcome('T_N1', c['some'])[0]
    sd, w = side_of(c['scene'])[:128], O[best]['mode']['whole'] == 0
    any_, kinds = pool['whole'].amax(0) > 0, torch.load(HERE / 'cache/cand_T_E1.pt', weights_only=False)
    out['not_found_for_the_most_probable_motion'] = {q: dict(starts=int(m.sum()), found_for_8_drawn_and_E1=int((O[best]['E1']['whole'][m] > 0).sum()), found_for_random_256_and_E1=int((R['whole'][m] > 0).sum()), found_for_one_of_the_8_best_of_4096_random=int(any_[m].sum())) for q, m in dict(all=w, **{h: w & (sd == i) for i, h in enumerate(SIDES)}).items()}
    out['time'] = dict(updates=len(L), motions=sum(l['motions'] for l in L), training_minutes=round(sum(l['seconds_plans'] + l['seconds_physics'] + l['seconds_rest'] for l in L) / 60, 1), physics_share=round(sum(l['seconds_physics'] for l in L) / sum(l['seconds_plans'] + l['seconds_physics'] + l['seconds_rest'] for l in L), 3), motions_per_second=round(sum(l['motions_per_second'] for l in L) / len(L), 1), memory_gb=max(l['memory_gb'] for l in L),
                       online_ms_median_and_90=json.load(open(OUT / 'latency.json')) if (OUT / 'latency.json').exists() else None)
    json.dump(out, open(OUT / 'summary.json', 'w'), indent=1)
    print(json.dumps(out))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    B, G, O_, N, K = '#2a78d6', '#1baf7a', '#eb6834', '#6b7280', '#4a3aa7'
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.4))
    n, m = [l['motions'] * i / 1000 for i, l in enumerate(L)], [0] + [u * 4.096 for u in U]
    z = ax[0, 0]
    z.plot(n, [l['reward'] for l in L], color=B, lw=2), z.set_title('Training: mean reward per motion')
    z = ax[0, 1]
    for k, t, c_ in (('strict_grasp', 'strict grasp', B), ('grasp_no_stop', 'grasp, gripper does not stop', G), ('whole_probability', 'whole body exists (E2, predicted)', O_)):
        z.plot(n, [l[k] for l in L], color=c_, lw=2, label=t)
    z.set_title('Training: motions drawn from the policy')
    z = ax[0, 2]
    P = [max(l['components']) for l in L]
    z.plot(n, P, color=K, lw=2, label='share of the most used of 4 components')
    z.plot(n, [l['kinds'][0] for l in L], color=N, lw=2, label='share of motions without a via point')
    z.set_title('Training: what the policy chooses')
    for z, q, t in ((ax[1, 0], 'mode', 'Evaluation: most probable motion'), (ax[1, 1], 'E1', 'Evaluation: 8 drawn, E1 takes one')):
        for k, l_, c_ in (('strict_grasp', 'strict grasp', B), ('no_stop_of_the_gripper', 'grasp, gripper does not stop', G), ('whole', 'whole body found (search)', O_), ('whole_and_base_does_not_stop', 'whole body found and base >= 0.1 m/s', N), ('good', 'grasp + no stop + whole body', K)):
            v = [first[q][0][k]] + [T[u][q][0][k] for u in U]
            z.errorbar(m, [x[0] for x in v], [x[1] for x in v], color=c_, lw=2, marker='o', ms=5, elinewidth=1, label=l_)
        z.axhline(R['good'].mean(), color=K, lw=1, ls='--'), z.text(-4, float(R['good'].mean()) + .012, '256 random + E1: 62.5 %', ha='left', fontsize=8, color='#374151')
        z.set_title(t)
    z = ax[1, 2]
    va = [ev[u]['variety'] for u in U]
    for k, l_, c_ in (('means_of_the_four_components', 'means of the 4 components', K), ('four_drawn_from_one_component', '4 drawn from one component', G), ('four_drawn_from_the_policy', '4 drawn from the policy', B), ('four_random_actions', '4 random actions', N)):
        z.plot(m[1:], [v[k]['curve_mean_m'] for v in va], color=c_, lw=2, marker='o', ms=5, label=l_)
    z.set_title('Mean distance between motions of one start [m]'), z.set_ylim(0, .8)
    for z in ax.flat:
        z.set_xlabel('motions learned from [thousand]'), z.set_xlim(-8, 410), z.spines[['top', 'right']].set_visible(False), z.grid(alpha=.25)
        if z is not ax[0, 0]:
            z.legend(frameon=False, fontsize=8, loc='lower right' if z is not ax[1, 2] else 'lower left')
        if z not in (ax[0, 0], ax[1, 2]):
            z.set_ylim(0, 1.02)
    fig.tight_layout(), fig.savefig(HERE / 'figures/actor_main.png', dpi=130)


if __name__ == '__main__':
    w = sys.argv[1]
    if w == 'cands':
        cands(int(sys.argv[2]))
    else:
        {k: globals()[k] for k in ('starts', 'train', 'judge', 'latency', 'summary') if k in globals()}[w](*sys.argv[2:])
