"""Short check of the learning with whole motions as actions (rules: knowledge/tasks/ee_learning_design.md, 16). NOT the main training: at most 10 updates of 4,096 motions, new weights, weights not handed on.

  python train5.py starts     -> cache/starts_train.pt: 512 tables and objects, 13 starts each (PhysX only to draw them)
  python train5.py rewards    -> results/actor_reward_check.json: the reward of kinds of behaviour, from motions already run (no physics)
  python train5.py train      -> results/actor/<run>/log.jsonl, cache/actor_<run>_{first,last}.pt            (PhysX, one process for all updates)
  python train5.py cands      -> cand_A_first_mode .. cand_A_last_E1.pt on the 128 fixed starts of stage 1 (then candidates.py phys / solve, train5.py report)

One action = one motion, run to its planned end whatever happens (no early end: a failure saves neither time nor jerk). Nothing is drawn again, nothing is chosen by an evaluator while learning."""
import json
import math
import os
import sys
import time

import torch

import actor5 as A
import candidates as C
import evaluator5 as V
import motion as M
import pose as P
from pose import HERE

DEV, D = A.DEV, A.D
SIZES, SEED, STARTS, UPDATES, LONGEST = 61, 340077, 512, 10, 16.             # sizes and starts of their own; s
W = dict(grasp=1., flow=.5, flow_full=.5, whole=.5, time=.01, jerk=.10, jerk_half=50., yaw=.05, yaw_half=25., table=.3, pushed=.2)
WORST = -(W['table'] + W['time'] * LONGEST + W['jerk'] + W['yaw'])           # a plan outside of the limits: as bad as the worst that can be run


def reward(j, seconds, whole, fine):
    """j: judge5 (jerk, jerk_yaw of the reference over the whole plan), whole: probability of E2 that a whole-body motion exists. -> total [N], parts. No term for speed itself, for a pitch or for an angle; a slow grasp earns less, it is not punished."""
    got = j['held_after'].float()
    part = dict(grasp=W['grasp'] * got, flow=W['flow'] * got * (j['slowest'] / W['flow_full']).clamp(0, 1) * (j['turn'] <= 90), whole=W['whole'] * got * whole, time=-W['time'] * seconds, jerk=-W['jerk'] * j['jerk'] / (j['jerk'] + W['jerk_half']),
                yaw=-W['yaw'] * j['jerk_yaw'] / (j['jerk_yaw'] + W['yaw_half']), table=-W['table'] * ((j['why'] == 1) | (j['contact'] > 2.)), pushed=-W['pushed'] * (j['why'] == 2))
    part = {k: torch.where(fine, v.float(), 0.) for k, v in part.items()} | dict(not_allowed=torch.where(fine, 0., WORST))
    return sum(part.values()), part


# ------------------------------------------------------------------ plans
def plans(s, kind, x, pitch=False):
    """One plan per row, all kinds. -> reference p, v, a, j [N, T, 5] at 0.01 s, ticks, fine (limits kept and shorter than LONGEST), poses at 0.05 s."""
    N, y, got = len(x), A.to_plan(x), []
    for k in range(3):
        i = (kind == k).nonzero()[:, 0]
        for b in i.split(1024):
            if len(b):
                q = C.tile(s, b) if len(b) < N else s
                m = C.plan(q, k, y[b], pitch)
                got.append((b, m, C.over(m, q, m.t[:, k + 2])))
    te, fine = torch.zeros(N, device=DEV), torch.zeros(N, dtype=torch.bool, device=DEV)
    for b, m, t in got:
        te[b], fine[b] = t, m.ok & (t < LONGEST) & torch.isfinite(m.P).all(-1).all(-1)
    te = torch.where(fine, te, 1.)
    ticks = (te * 100).round().long()
    T = int(ticks.max())
    R = [torch.zeros(N, T, 5, device=DEV) for _ in range(4)]
    for b, m, _ in got:
        z = m.sample(.01 * torch.arange(1, T + 1, device=DEV)[None].expand(len(b), T))
        for r, u in zip(R, z):
            r[b] = u
    p0 = torch.nn.functional.pad(s['p0'], (0, 1))
    R[0] = torch.where(fine[:, None, None], R[0], p0[:, None])               # not run: stands still, its result is not used
    for i in (1, 2, 3):
        R[i] = R[i] * fine[:, None, None]
    return R, ticks, fine


def whole_probability(e2, f1, s, R, ticks, part=1024):
    p, out = R[0][:, 4::5], []
    p = torch.nn.functional.pad(p, (0, 0, 0, max(0, V.S - p.shape[1])))[:, :V.S]
    n = ((ticks - 5) // 5 + 1).clamp(2, V.S)
    for i in torch.arange(len(p), device=DEV).split(part):
        out.append(e2(*V.describe(p[i], n[i], {q: s[q][i] for q in V.SCENE}, f1))['whole'])
    return torch.cat(out)


# ------------------------------------------------------------------ physics
class World:
    """PhysX with fixed sizes, used again for every update; candidates.phys as a function."""

    def __init__(self, s):
        sys.path.append(str(C.FAR))
        os.environ['EE_SIM_EVENTS'] = str(HERE / 'results/sim_events.jsonl')
        from far_config import LEVELS, make
        import sim5
        self.N = len(s['top'])
        self.cfg = make(**{**LEVELS['L4'], 'num_envs': self.N, 'seed': SIZES})
        self.back = sim5.PhysicsBackend5(self.cfg, DEV, given={k: s[k] for k in ('half', 'thick', 'd', 'h', 'm')})

    def run(self, s, R, ticks):
        import gripper as G
        import judge5
        from map_provider import OracleMap
        N, L, k, back, five = self.N, int(ticks.max()) + 100, torch.arange(self.N, device=DEV), self.back, lambda x: torch.nn.functional.pad(x, (0, 5 - x.shape[-1]))
        pad = lambda x: torch.nn.functional.pad(x, (0, 0, 0, L - x.shape[1]))
        Pr, Ve, Ac, Je = (pad(x) for x in R)
        e = ticks - 1
        late = (torch.arange(L, device=DEV)[None] - e[:, None]).clamp_min(0)[..., None]
        pe, ve = Pr[k, e], Ve[k, e] * torch.tensor([1., 1., 0., 0., 0.], device=DEV)
        Pr, Ve, Ac, Je = torch.where(late > 0, pe[:, None] + .01 * late * ve[:, None], Pr), torch.where(late > 0, ve[:, None], Ve), torch.where(late > 0, 0., Ac), torch.where(late > 0, 0., Je)
        grip, z = G.GripperControl(self.cfg, N, DEV), torch.zeros(N, device=DEV)
        m = OracleMap(s['centre'], s['tyaw'], s['half'], s['top'], s['thick'])
        back.reset(torch.ones(N, dtype=torch.bool, device=DEV), five(s['p0']), five(s['v0']), s)
        ir, prev, S = z.bool(), (back.p.clone(), back.q.clone()), []
        with torch.no_grad():
            for i in range(L):
                back.advance(Pr[:, i], Ve[:, i], Ac[:, i], grip.tick(ir, back.q.mean(-1)))
                ir = z.bool()
                for pp, qq in ((back.p, back.q), ((back.p + prev[0]) / 2, (back.q + prev[1]) / 2)):
                    a, b = P.ir_segment(pp, qq)
                    ir = ir | G.segment_cylinder(a, b, back.obj_p, back.obj_axis, s['d'] / 2, s['h']) | G.segment_board(a, b, m)
                prev = back.p.clone(), back.q.clone()
                S.append([x.clone() for x in (back.p, back.v, back.q, ir, grip.state.to(torch.uint8), back.obj_p, back.held(), back.contact_max)])
        O = {q: torch.stack([x[i] for x in S], 1) for i, q in enumerate(('p', 'v', 'q', 'ir', 'state', 'obj', 'held', 'contact'))} | dict(pref=Pr, jref=Je)
        return {q: v.to(DEV) for q, v in judge5.judge(dict(O, end=ticks), s, self.cfg).items()}


def starts():
    sys.path.insert(0, str(C.FAR))
    os.environ['EE_SIM_EVENTS'] = str(HERE / 'results/sim_events.jsonl')
    import far_d5 as D5
    import far_eighteen as E
    import far_eval as FE
    f, c = HERE / 'cache/starts_train.pt', D5.settings(STARTS, 1, SIZES)
    assert not f.exists()
    env, out = E.env_of(c, FE.backend(c, tiles=1), 1, 'S1b', record=True), []
    env.gen.manual_seed(SEED), torch.manual_seed(0)
    for _ in range(UPDATES + 3):
        env.reset(torch.ones(STARTS, dtype=torch.bool, device=DEV))
        out.append({k: env.scene[k].clone().cpu() for k in ('centre', 'tyaw', 'half', 'top', 'thick', 'obj', 'region', 'edge_n', 'd', 'h', 'm', 'v_max')} | {q: x.clone().cpu() for q, x in zip(('p0', 'v0', 'a0'), env.ref)})
    same = all(torch.equal(o['half'], out[0]['half']) and torch.equal(o['d'], out[0]['d']) for o in out)
    T = torch.load(HERE / 'cache/starts_T.pt', weights_only=False)
    near = min(float((torch.cdist(o['half'].float(), T['half'].float()) + torch.cdist(o['obj'].float(), T['obj'].float()) + torch.cdist(o['p0'][:, :3].float(), T['p0'][:, :3].float())).min()) for o in out)
    print('STARTS', len(out), 'x', STARTS, 'sizes the same in all', same, 'smallest difference to the 128 of the evaluation', round(near, 3), flush=True)
    torch.save(out, f)
    FE.leave()


def ready(s):
    """Scene on the GPU with what candidates.plan needs."""
    q = C.starts('starts_T')
    s = {k: v.to(DEV) for k, v in s.items()}
    import gripper as G
    return s | dict(low=q['low'], ir_x=q['ir_x'], room=G.opening(G.TRAVEL) / 2 - s['d'] / 2, X=q['X'])


# ------------------------------------------------------------------ the reward before the learning
def rewards():
    from reach5 import F1Pitch
    f1, e2, rows, out = F1Pitch(), V.Evaluator('E2'), [], dict(note='motions run before, judged by judge5; reward of train5.reward. Shares and means per kind of behaviour', weights=W, not_allowed=WORST)
    import stage1 as T
    for q in ('S1b', 'S3a', 'N1', 'N1r', 'N0', 'T_N1'):
        c, j = torch.load(HERE / f'cache/cand_{q}.pt', weights_only=False), torch.load(HERE / f'cache/phys_{q}.pt', weights_only=False)['judged']
        c['motion']['pref'] = V.five(c['motion']['pref'])
        a = T.planned(c, f1)
        p = torch.cat([e2(*(z[i] for z in a))['whole'] for i in torch.arange(len(a[0]), device=DEV).split(2048)]).cpu()
        r, part = reward(j, c['ticks'] * .01, p, torch.ones(len(p), dtype=torch.bool))
        rows.append(dict(r=r, p=p, seconds=c['ticks'] * .01, **{k: j[k].float() for k in ('held_after', 'held_once', 'why', 'contact', 'slowest', 'turn', 'v_hold', 'jerk')}, **{'part_' + k: v for k, v in part.items()}))
    X = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
    g, flow = X['held_after'] > 0, (X['slowest'] >= .2) & (X['turn'] <= 90)
    kinds = {'fast, smooth, no stop (hold >= 0.4 m/s, jerk below 60), whole body likely (> 0.8)': g & flow & (X['v_hold'] >= .4) & (X['jerk'] < 60) & (X['p'] > .8),
             'the same, whole body unlikely (< 0.2)': g & flow & (X['v_hold'] >= .4) & (X['jerk'] < 60) & (X['p'] < .2),
             'grasp after a stop (slowest below 0.05 m/s)': g & (X['slowest'] < .05), 'the same, whole body likely (> 0.8)': g & (X['slowest'] < .05) & (X['p'] > .8), 'grasp, turning back': g & (X['turn'] > 90),
             'closed on nothing': X['why'] == 3, 'lost after the hold': (X['why'] == 4) | ((X['held_once'] > 0) & ~g & (X['why'] == 0)), 'object pushed away': X['why'] == 2, 'table touched': (X['why'] == 1) | (X['contact'] > 2.), 'outside or no beam': (X['why'] == 5) | (X['why'] == 7)}
    for k, m in kinds.items():
        if m.any():
            v = X['r'][m]
            out[k] = dict(motions=int(m.sum()), mean=round(float(v.mean()), 3), least=round(float(v.min()), 3), largest=round(float(v.max()), 3), parts={q[5:]: round(float(X[q][m].mean()), 3) for q in X if q.startswith('part_')}, seconds=round(float(X['seconds'][m].mean()), 1))
            print('REWARD', k, json.dumps(out[k]), flush=True)
    bad = ~g
    # is it worth to fail early? the best failure against the worst success, and what a failure saves by being short and smooth
    out['order'] = dict(largest_of_all_failures=round(float(X['r'][bad].max()), 3), least_of_all_successes=round(float(X['r'][g].min()), 3), most_that_time_and_jerk_can_cost=round(W['time'] * LONGEST + W['jerk'] + W['yaw'], 3), least_a_grasp_earns=W['grasp'], not_allowed=WORST, worst_that_was_run=round(float(X['r'].min()), 3),
                        a_grasp_with_the_worst_costs_and_no_extra=round(W['grasp'] - W['time'] * LONGEST - W['jerk'] - W['yaw'], 3), whole_body_can_add_at_most=W['whole'], and_only_with_a_grasp=True)
    print('ORDER', out['order'])
    json.dump(out, open(HERE / 'results/actor_reward_check.json', 'w'), indent=1)


# ------------------------------------------------------------------ learning
def train(run='short'):
    from reach5 import F1Pitch
    pool = torch.load(HERE / 'cache/starts_train.pt', weights_only=False)
    out = HERE / f'results/actor/{run}'
    out.mkdir(parents=True)                                                  # an old run is never written over
    row = torch.arange(STARTS, device=DEV).repeat_interleave(A.GROUP)
    tiled = lambda s: {k: v[row] if torch.is_tensor(v) and v.dim() and len(v) == STARTS else v for k, v in s.items()}
    t_all = time.time()
    world = World(tiled({k: v.to(DEV) for k, v in pool[0].items()}))
    f1, e2, up = F1Pitch(), V.Evaluator('E2'), time.time() - t_all
    obs = A.observe(ready(pool[0]))
    actor = A.Actor(obs.shape[1]).to(DEV)
    opt, gen = torch.optim.Adam(actor.parameters(), 3e-4), torch.Generator(device=DEV).manual_seed(SEED)
    save = lambda n: torch.save(dict(net=actor.state_dict(), F=obs.shape[1], note='short check, not to be used for the main training'), HERE / f'cache/actor_{run}_{n}.pt')
    save('first')
    log = open(out / 'log.jsonl', 'w')
    json.dump(dict(updates=UPDATES, starts=STARTS, group=A.GROUP, reward=W, not_allowed=WORST, observation=obs.shape[1], parameters=sum(p.numel() for p in actor.parameters()), lr=3e-4, clip=.2, kl_stop=.1, entropy=1e-3, pitch='fixed at 0', seconds_to_start=round(up)), open(out / 'config.json', 'w'), indent=1)
    for n in range(UPDATES + 1):                                             # the last round is only measured
        t0, s = time.time(), tiled(ready(pool[n]))
        o = A.observe(s)
        with torch.no_grad():
            k, c, x = actor.draw(o, gen)
            R, ticks, fine = plans(s, k, x)
            t1 = time.time()
            j = world.run(s, R, ticks)
            t2 = time.time()
            p = whole_probability(e2, f1, s, R, ticks)
        r, part = reward(j, ticks * .01, p, fine)
        a = A.advantage(r.view(STARTS, A.GROUP))
        got, flow = fine & j['held_after'], (j['slowest'] >= .2) & (j['turn'] <= 90)
        m = lambda v, w=None: round(float(v.float().mean() if w is None else v[w].float().mean()), 4)
        g = r.view(STARTS, A.GROUP)
        vw, vt = float(g.var(1).mean()), float(g.var())
        d = actor.dist(o)
        q = dict(update=n, motions=len(r), reward=m(r), reward_error=round(float(g.mean(1).std() / STARTS ** .5), 4), parts={h: m(v) for h, v in part.items()}, strict_grasp=m(got), success=m(fine & j['success']), grasp_no_stop=m(got & flow), v_hold=m(j['v_hold'], got), slowest=m(j['slowest'], got), whole_probability=m(p, fine), whole_probability_of_grasps=m(p, got),
                 good_expected=m(p * (got & flow)), jerk=m(j['jerk'], fine), jerk_yaw=m(j['jerk_yaw'], fine), seconds=m(ticks * .01, fine), fine=m(fine), why={h: m(fine & (j['why'] == i)) for i, h in enumerate(('', 'table', 'pushed', 'empty', 'drop', 'outside', 'time', 'no beam')) if i}, table_contact=m(fine & (j['contact'] > 2.)),
                 kinds=[m(k == i) for i in range(3)], components=[[m((k == i) & (c == h)) for h in range(A.PARTS)] for i in range(3)], grasp_by_kind=[m(got, k == i) if (k == i).any() else None for i in range(3)], grasp_by_component=[m(got, c == i) if (c == i).any() else None for i in range(A.PARTS)], std=dict(mean=m(actor.head.log_std.exp()), least=round(float(actor.head.log_std.exp().min()), 3), largest=round(float(actor.head.log_std.exp().max()), 3)),
                 entropy=m(actor.entropy(d)), outside_of_the_range=m((x.abs() > 1)[actor.use[k]]), share_of_the_spread_within_a_start=round(vw / vt, 3))
        if n < UPDATES:
            q['update_'] = {h: round(v, 5) for h, v in A.update(actor, opt, o, k, c, x, a.reshape(-1), kl_stop=.1, gen=gen).items()}
        t3 = time.time()
        q |= dict(seconds_plans=round(t1 - t0, 1), seconds_physics=round(t2 - t1, 1), seconds_rest=round(t3 - t2, 1), motions_per_second=round(len(r) / (t2 - t1), 1), motions_per_second_all=round(len(r) / (t3 - t0), 1), memory_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1))
        log.write(json.dumps(q) + '\n'), log.flush()
        print('UPDATE', json.dumps(q), flush=True)
        if n in (0, UPDATES // 2):
            torch.save(dict(obs=o.cpu(), kind=k.cpu(), part=c.cpu(), x=x.cpu(), r=r.cpu(), got=got.cpu(), p=p.cpu()), HERE / f'cache/actor_{run}_batch{n}.pt')
    save('last')
    print('DONE', round(time.time() - t_all), 's with the start', flush=True)
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ evaluation on the 128 fixed starts of stage 1
WHOLE = ('first_mode', 'last_mode', 'first_E1', 'last_E1', 'last_draw')


def cands(run='short'):
    """mode: most probable kind and component, ITS mean. draw: one action drawn. E1: eight drawn, checks and evaluator E1 of stage 1 choose one before anything is run."""
    from reach5 import F1Pitch
    f1, e1, e2 = F1Pitch(), V.Evaluator('E1'), V.Evaluator('E2')
    s = ready(torch.load(HERE / 'cache/starts_T.pt', weights_only=False))
    n = len(s['top'])
    for name in ('first', 'last'):
        d = torch.load(HERE / f'cache/actor_{run}_{name}.pt', map_location=DEV, weights_only=False)
        actor = A.Actor(d['F']).to(DEV)
        actor.load(d['net'])
        o, gen = A.observe(s), torch.Generator(device=DEV).manual_seed(5)
        with torch.no_grad():
            mode = actor.most_likely(o)
            one = actor.draw(o, gen)
            i = torch.arange(n, device=DEV).repeat_interleave(8)
            q = C.tile(s, i)
            k, c, x = actor.draw(o[i], gen)
            rank = torch.full((8 * n,), -1., device=DEV)
            for h in range(3):
                b = (k == h).nonzero()[:, 0]
                if len(b):
                    from stage1 import inputs, paths
                    z = C.tile(q, b) if len(b) < len(k) else q
                    m, cnt, _ = paths(z, h, A.to_plan(x[b]))
                    g = C.look(m, z, h, f1)
                    rank[b] = torch.where(g['ok'], e1(*inputs(m, cnt, z, f1))['rank']['joint'], -1.)
            best = torch.arange(n, device=DEV) * 8 + rank.view(n, 8).argmax(1)
        for how, (k_, c_, x_) in dict(mode=mode, draw=one, E1=(k[best], c[best], x[best])).items():
            R, ticks, fine = plans(s, k_, x_)
            tg = torch.where(torch.arange(R[0].shape[1], device=DEV)[None] < ticks[:, None], (R[0][..., :2] - s['obj'][:, None, :2]).norm(dim=-1), 99.).argmin(1) * .01 + .01
            p = whole_probability(e2, f1, s, R, ticks)
            torch.save(dict(name=f'A_{name}_{how}', motion={q_: v.cpu() for q_, v in zip(('pref', 'vref', 'aref', 'jref'), R)}, ticks=ticks.cpu(), t_grasp=tg.cpu(), scene={q_: v.cpu() for q_, v in s.items() if torch.is_tensor(v) and v.dim() and len(v) == n}, action=x_.cpu(), kind=k_.cpu(), part=c_.cpu(), some=fine.cpu(), p_whole=p.cpu(), starts=n), HERE / f'cache/cand_A_{name}_{how}.pt')
            print('CAND', name, how, 'within the limits', round(float(fine.float().mean()), 3), 'kinds', torch.bincount(k_, minlength=3).tolist(), 'components', torch.bincount(c_, minlength=4).tolist(), 'whole probability', round(float(p.mean()), 3), flush=True)


def report(run='short'):
    import evaluate5 as E
    import stage1 as T
    O, out = {}, dict(note='128 fixed starts (stage 1), one motion per start; share with 95 %. mode: mean of the most probable component; draw: one drawn; E1: one of eight drawn, chosen by E1 before running. random 256 + E1, + quick cost: stage 1. whole body by the kinematic search', sets={})
    for q in [f'A_{a}_{b}' for a in ('first', 'last') for b in ('mode', 'draw', 'E1')]:
        c, j = torch.load(HERE / f'cache/cand_{q}.pt', weights_only=False), torch.load(HERE / f'cache/phys_{q}.pt', weights_only=False)['judged']
        w, m = HERE / f'cache/whole_{q}.pt', c['some']
        r, part = reward(j, c['ticks'] * .01, c['p_whole'], m)
        flow = (j['slowest'] >= .2) & (j['turn'] <= 90)
        o = dict(success=(j['success'] & m).float(), strict=(j['held_after'] & m).float(), no_stop=(j['held_after'] & m & flow).float(), p_whole=c['p_whole'] * m, reward=r, limits=m.float())
        if w.exists():
            G = {k: v[0] for k, v in T.outcome(q, m)[0].items()}
            o |= dict(whole=G['whole'], good=G['good'], good_base=G['good_base'])
        O[q[2:]] = o
        g = j['held_after'] & m
        out['sets'][q[2:]] = {k: V.ci(v) for k, v in o.items()} | {k: round(float(v[g].float().mean()), 3) for k, v in dict(v_hold=j['v_hold'], slowest=j['slowest'], jerk=j['jerk'], jerk_yaw=j['jerk_yaw'], seconds=c['ticks'] * .01).items()} | dict(kinds=torch.bincount(c['kind'], minlength=3).tolist(), components=torch.bincount(c['part'], minlength=4).tolist())
    c0 = torch.load(HERE / 'cache/cand_T_N1.pt', weights_only=False)
    for q, n in (('T_E1', 'random 256 + E1'), ('T_E0', 'random 256 + quick cost')):
        G = {k: v[0] for k, v in T.outcome(q, c0['some'])[0].items()}
        O[n] = dict(success=G['success'], strict=G['strict'], no_stop=G['strict'] * G['flow'], whole=G['whole'], good=G['good'], good_base=G['good_base'])
        out['sets'][n] = {k: V.ci(v) for k, v in O[n].items()}
    out['paired'] = {f'{a} - {b}': {k: V.ci(O[a][k] - O[b][k]) for k in O[a] if k in O[b]} for a, b in (('last_mode', 'first_mode'), ('last_draw', 'first_draw'), ('last_E1', 'first_E1'), ('last_mode', 'random 256 + E1'), ('last_E1', 'random 256 + E1'))}
    out['predicted_and_real_whole_body'] = {q: dict(said=round(float(O[q]['p_whole'].mean()), 3), real=round(float(O[q]['whole'].mean()), 3)) for q in WHOLE if 'whole' in O[q]}
    L = [json.loads(l) for l in open(HERE / f'results/actor/{run}/log.jsonl')]
    json.dump(out, open(HERE / f'results/actor/{run}/evaluation.json', 'w'), indent=1)
    for k, v in out.items():
        print(k, json.dumps(v))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.2))
    n = [l['motions'] * i / 1000 for i, l in enumerate(L)]
    show = ((('reward', 'reward per motion', '#2a78d6'),), (('strict_grasp', 'strict grasp', '#2a78d6'), ('grasp_no_stop', 'grasp without a stop', '#1baf7a'), ('fine', 'plans within the limits', '#6b7280')), (('whole_probability', 'E2: whole body exists (predicted)', '#eb6834'), ('good_expected', 'grasp, no stop, whole body (predicted)', '#1baf7a')),
            (('v_hold', 'speed at the hold [m/s]', '#2a78d6'), ('slowest', 'slowest around the grasp [m/s]', '#1baf7a')), (('jerk', 'integral of the squared jerk', '#2a78d6'),), (('seconds', 'time of a motion [s]', '#2a78d6'),))
    for z, g in zip(ax.flat, show):
        for k, t, c in g:
            z.plot(n, [l[k] for l in L], '-o', color=c, lw=2, ms=4, label=t)
        z.set(xlabel='motions run before [thousand]', title=g[0][1] if len(g) == 1 else ''), z.spines[['top', 'right']].set_visible(False), z.grid(alpha=.25)
        if len(g) > 1:
            z.legend(frameon=False, fontsize=8)
            z.set_ylim(0, None if g[0][0] == 'v_hold' else 1)
    fig.tight_layout(), fig.savefig(HERE / f'figures/actor_{run}.png', dpi=130)


if __name__ == '__main__':
    {k: globals()[k] for k in ('starts', 'rewards', 'train', 'cands', 'report') if k in globals()}[sys.argv[1]](*sys.argv[2:])
