"""Phase D: what can be expressed at all? Several whole motions from the same starts, no learning. Diagnosis only: random motions are no teacher and no target.

  S1b, S3a   8 motions per start of the trained policies: first decision drawn from their wide distribution as in the training, the rest mean outputs (PhysX, ee_trajectory_far)
  N1, N2     motions of motion.py from uniformly random actions (RAW per start), N1 pitch 0, N2 pitch free: the same random numbers. Left out: limits broken, gripper into the board or into the object before the grasp, load dragged over the
             table. Of the rest the 8 (32) best by the quick cost along the motion (F1 with pitch, jerk, time, speed kept), different from one another. Then the same whole-body search and PhysX as for the others

  python candidates.py old [n=128]       -> cache/cand_S1b.pt, cand_S3a.pt, starts.pt                (PhysX)
  python candidates.py make              -> cache/cand_N1.pt, cand_N2.pt
  python candidates.py phys              -> true grasps of N1, N2 (open loop, beam and automatic closing) into the same files   (PhysX)
  python candidates.py old64             -> S1b64, S3a64: 64 motions per start of the trained policies, the 8 best by the same quick cost and the same rule of difference (what the choice alone gives)   (PhysX)
  python candidates.py random            -> N1r: 8 of the motions that pass the checks, drawn without the quick cost (what the representation alone gives); then `phys N1r`
  python candidates.py part              the searches so far, also unfinished ones
  python candidates.py solve NAME ..     -> cache/whole_<NAME>.pt
  python candidates.py report            -> results/candidates.json, figures/candidates.png

The starts are new draws (seed below), not the 2,048 kept for the last test, not the 512 of the evaluation."""
import json
import math
import os
import sys
import time

import torch

import motion as M
import pose as P
from pose import HERE

DEV, D = 'cuda:0', math.pi / 180
SEED, SIZES, K = 140077, 13, 8
RAW, CHUNK, STEP = 4096, 8192, .05
FAR = HERE.parent / 'ee_trajectory_far'


# ------------------------------------------------------------------ trained policies
def old(n):
    sys.path.insert(0, str(FAR))
    os.environ['EE_SIM_EVENTS'] = str(HERE / 'results/sim_events.jsonl')
    import far_d5 as D5
    import far_eighteen as E
    import far_eval as FE
    import far_flow as W
    import far_g as S
    import far_seventeen as Q
    c = D5.settings(n, K, SIZES)
    back = FE.backend(c, tiles=K)
    num = S.numbers(n, 77, K)
    for name, st in (('S1b', 'S1b'), ('S3a', 'S3a1')):
        t0 = time.time()
        env = E.env_of(c, back, K, st, record=True)
        w, keep, first = W.load(env, Q.MODELS[name]), {}, {}
        fn = S.blocks(env, [(w['B'], ('draw', i, num)) for i in range(K)], keep)

        def spy(e, fn=fn, first=first):
            if not first:
                first.update({k: e.scene[k].clone().cpu() for k in ('centre', 'tyaw', 'half', 'top', 'thick', 'obj', 'region', 'edge_n', 'd', 'h', 'm', 'v_max') if k in e.scene}, **{q: x.clone().cpu() for q, x in zip(('p0', 'v0', 'a0'), e.ref)})
            return fn(e)
        env.gen.manual_seed(SEED), torch.manual_seed(0)
        with torch.inference_mode():
            k, rec = FE.rollout(env, spy, keep_frames=True, stop=W.STOP)
        T = {q: torch.stack([f[q].cpu() for _, F_, _ in rec for f in F_], 1) for q in ('p', 'v', 'pref', 'ir', 'state', 'live', 'jref')}
        T['live'] &= ~torch.stack([d.cpu() for _, _, d in rec], 1).repeat_interleave(len(rec[0][1]), 1)
        ticks = T['live'].sum(1)
        T = {q: v[:, :int(ticks.max())].clone() for q, v in T.items()}
        k = {q: v for q, v in k.items() if v.dim() <= 2}
        assert torch.equal(k['i_key'].view(K, n), k['i_key'][:n][None].expand(K, n))
        torch.save(dict(name=name, motion=T, ticks=ticks, scene=first, stats=k, starts=n, seconds=time.time() - t0), HERE / f'cache/cand_{name}.pt')
        torch.save({q: v[:n] for q, v in first.items()}, HERE / 'cache/starts.pt')
        print('CANDIDATES', name, 'success', round(float((k['true_success'] > 0).float().mean()), 3), round(time.time() - t0), 's', flush=True)
    FE.leave()


def quick(rec, n, f1):
    """The quick cost of `_look` for recorded references (pitch 0)."""
    p, on = rec['pref'][:, 4::5].to(DEV), rec['live'][:, 4::5].to(DEV)
    v, J, s = rec['v'][:, 4::5, :2].to(DEV).norm(dim=-1), rec['jref'].to(DEV), {k: x.to(DEV) for k, x in rec['scene'].items()}
    N, L = p.shape[:2]
    r, q = lambda x: x.repeat_interleave(L, 0), p.reshape(-1, 4)
    d, co, sn = q[:, :2] - r(s['centre']), torch.cos(r(s['tyaw'])), torch.sin(r(s['tyaw']))
    f = f1(torch.stack((co * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + co * d[:, 1]), 1), q[:, 3] - r(s['tyaw']), q[:, 2], r(2 * s['half']), r(s['top']), 0 * q[:, 2]).view(N, L)
    F = 10 * (((.1 - f) / .1).clamp_min(0).square() * on).sum(1) * .05
    live = rec['live'].to(DEV)
    a = lambda c: (J[..., c].square().sum(-1) * live).sum(1) * .01
    t, tb = torch.arange(L, device=DEV)[None] * .05 + .05, rec['beam'].to(DEV)[:, None] * .01
    slow = torch.where(on & (t > tb - .5) & (t < tb + .85), v, 9.).amin(1)
    return dict(F1=F, jerk=a([0, 1, 2]), jerk_yaw=a([3]), slowest=slow, time=live.sum(1) * .01, score=F + .025 * a([0, 1, 2]) + a([3]) / (720 * D) ** 2 + .1 * live.sum(1) * .01 - 8 * (slow / .5).clamp(0, 1))


def differ(score, heading, kind, want):
    """Best first, headings of the grasp 25 deg apart (or another number of via states); filled up with the next best."""
    got, rest = [], []
    for a in score.argsort().tolist()[:3000]:
        near = any(abs(math.remainder(float(heading[a] - heading[b]), 2 * math.pi)) < 25 * D and int(kind[a]) == int(kind[b]) for b in got)
        (rest if near else got).append(a)
        if len(got) == want:
            break
    return (got + rest)[:want]


def old64(n, rounds=8):
    sys.path.insert(0, str(FAR))
    os.environ['EE_SIM_EVENTS'] = str(HERE / 'results/sim_events.jsonl')
    import far_d5 as D5
    import far_eighteen as E
    import far_eval as FE
    import far_flow as W
    import far_g as S
    import far_seventeen as Q
    from reach5 import F1Pitch
    c = D5.settings(n, K, SIZES)
    back, f1 = FE.backend(c, tiles=K), F1Pitch()
    old_ = torch.load(HERE / 'cache/starts.pt')
    for name, st in (('S1b', 'S1b'), ('S3a', 'S3a1')):
        t0, keep = time.time(), []
        for r in range(rounds):
            env, num = E.env_of(c, back, K, st, record=True), S.numbers(n, 200 + r, K)
            w, g, first = W.load(env, Q.MODELS[name]), {}, {}
            fn = S.blocks(env, [(w['B'], ('draw', i, num)) for i in range(K)], g)

            def spy(e, fn=fn, first=first):
                if not first:
                    first.update({k: e.scene[k].clone().cpu() for k in ('centre', 'tyaw', 'half', 'top', 'thick', 'obj', 'region', 'edge_n', 'd', 'h', 'm', 'v_max')}, **{q: x.clone().cpu() for q, x in zip(('p0', 'v0', 'a0'), e.ref)})
                return fn(e)
            env.gen.manual_seed(SEED), torch.manual_seed(0)
            with torch.inference_mode():
                k, rec = FE.rollout(env, spy, keep_frames=True, stop=W.STOP)
            assert torch.equal(first['obj'][:n], old_['obj']) and torch.equal(first['p0'][:n], old_['p0']), 'other starts'
            T = {q: torch.stack([f[q].cpu() for _, F_, _ in rec for f in F_], 1) for q in ('p', 'v', 'pref', 'ir', 'state', 'live', 'jref')}
            T['live'] &= ~torch.stack([d.cpu() for _, _, d in rec], 1).repeat_interleave(len(rec[0][1]), 1)
            ticks = T['live'].sum(1)
            T = {q: v[:, :1800].clone() for q, v in T.items()}
            beam = torch.where(T['ir'].any(1), T['ir'].float().argmax(1), ticks - 1)
            z = quick(dict(T, scene=first, beam=beam), n, f1)
            keep.append(dict(T=T, ticks=ticks, k={q: v for q, v in k.items() if v.dim() == 1}, z={q: v.cpu() for q, v in z.items()}, head=T['pref'][torch.arange(len(ticks)), beam.clamp_max(1799), 3], kind=g['g'][:, 0].cpu().round().long(), scene=first))
            del rec, env
            torch.cuda.empty_cache()
        L = max(x['T']['p'].shape[1] for x in keep)
        cat = lambda f: torch.cat([f(x) for x in keep])
        score, head, kind = cat(lambda x: x['z']['score']), cat(lambda x: x['head']), cat(lambda x: x['kind'])
        N = n * K
        pick = torch.zeros(K, n, dtype=torch.long)
        for s_ in range(n):
            i = torch.arange(s_, N * rounds, n)
            pick[:, s_] = i[torch.tensor(differ(score[i], head[i], kind[i], K))]
        i = pick.reshape(-1)
        pad = lambda x: torch.nn.functional.pad(x, (*([0, 0] * (x.dim() - 2)), 0, L - x.shape[1]))
        take = lambda f: torch.stack([f(keep[a // N])[a % N] for a in i.tolist()])
        out = dict(name=name + '64', motion={q: torch.stack([pad(keep[a // N]['T'][q][a % N:a % N + 1])[0] for a in i.tolist()]) for q in keep[0]['T']}, ticks=take(lambda x: x['ticks']), scene={q: take(lambda x: x['scene'][q]) for q in keep[0]['scene']}, stats={q: take(lambda x: x['k'][q]) for q in keep[0]['k']}, quick={q: take(lambda x: x['z'][q]) for q in keep[0]['z']}, starts=n, summary=dict(raw=N * rounds, seconds=round(time.time() - t0), success_of_all=round(float(cat(lambda x: x['k']['true_success']).gt(0).float().mean()), 4), F1_of_all=round(float(cat(lambda x: x['z']['F1']).mean()), 3), score_of_all=round(float(score.mean()), 3)))
        torch.save(out, HERE / f'cache/cand_{name}64.pt')
        print('CANDIDATES', name + '64', out['summary'], 'chosen: F1', round(float(out['quick']['F1'].mean()), 3), 'success', round(float((out['stats']['true_success'] > 0).float().mean()), 3), flush=True)
        del keep
    FE.leave()


# ------------------------------------------------------------------ random whole motions
def starts():
    import gripper as G
    s = {k: v.to(DEV) for k, v in torch.load(HERE / 'cache/starts.pt').items()}
    X = G.GripperPoints(DEV)
    grid = torch.linspace(-35, 35, 141, device=DEV) * D
    p = torch.zeros(141, 5, device=DEV)
    p[:, 4] = grid
    need = -P.gripper_points(X, p, torch.full((141, 2), G.TRAVEL, device=DEV))[..., 2].amin(1) + .011

    def low(th):
        i = ((th / D + 35) * 2).clamp(0, 139.99)
        j = i.floor().long()
        return need[j] + (i - j) * (need[j + 1] - need[j])
    s.update(low=low, ir_x=G.IR_X, room=G.opening(G.TRAVEL) / 2 - s['d'] / 2, X=X)
    return s


def tile(s, i):
    return {k: v[i] if torch.is_tensor(v) and v.dim() and len(v) == len(s['top']) else v for k, v in s.items()}


def plan(s, kind, x, pitch):
    """Actions x [n, SIZE] at the starts s (one row each) -> Motion with a departure knot: 0.6 - 1.6 s straight ahead along the gripper (the only place where the way ahead of the gripper is asked for)."""
    pad = lambda q: torch.nn.functional.pad(q, (0, 1))
    p0, v0, a0 = pad(s['p0']), pad(s['v0']), pad(s['a0'])
    f, sp = torch.stack((torch.cos(p0[:, 3]), torch.sin(p0[:, 3])), 1), v0[:, :2].norm(dim=-1)
    L, to, best = M.limits(s['v_max']), sp.clamp_min(.25), None
    for T in (.6, .9, 1.2, 1.6):                                            # straight on; height and yaw run out (stopping a yaw rate at once would break its limits); the shortest that keeps the limits
        q, w = p0.clone(), torch.zeros_like(p0)
        q[:, :2] += ((sp + to) / 2 * T)[:, None] * f
        q[:, 2:] += v0[:, 2:] * T / 2
        w[:, :2] = to[:, None] * f
        r = M.ratio(M.quintic(p0, v0, a0, q, w, 0 * w, torch.full_like(sp, T)), torch.full_like(sp, T), L).amax(-1)
        best = (q, w, r) if best is None else tuple(torch.where(((best[2] > .95) & (r < best[2])).view(-1, *([1] * (x.dim() - 1))), x, y) for x, y in zip((q, w, r), best))
    q, w, _ = best
    Pk, Vk, slow = M.decode(kind, x, dict(p=q, v=w), s, pitch)
    slow = torch.cat((torch.ones_like(slow[:, :1]), slow), 1)
    return M.build(torch.cat((p0[:, None], Pk), 1), torch.cat((v0[:, None], Vk), 1), a0, L, slow)


def over(m, s, tg):
    """End of the episode as in ee_trajectory_far: 0.5 s after the reference has come into the disc of the exit."""
    n = len(m.T)
    t = m.t[:, -1:] - 1.5 + .01 * torch.arange(151, device=DEV)
    d = (m.sample(t.clamp_min(0))[0][..., :2] - s['region'][:, None]).norm(dim=-1)
    into = (d <= .13) & (t > tg[:, None])
    return torch.where(into.any(1), t[torch.arange(n, device=DEV), into.float().argmax(1)], m.t[:, -1]) + .5


def look(m, s, kind, f1, part=768):
    """_look for the motions within the limits and shorter than 16 s; the others are out."""
    te = over(m, s, m.t[:, kind + 2])
    i = (m.ok & (te < 16)).nonzero()[:, 0]
    n, out = len(te), dict(limits=m.ok, time=te, ok=torch.zeros_like(m.ok), heading=m.P[:, kind + 2, 3], pitch_grasp=m.P[:, kind + 2, 4])
    R = [_look(m.pick(b), tile(s, b), kind, f1) for b in i.split(part)]
    for k in R[0] if R else ():
        if k not in ('limits', 'time', 'heading', 'pitch_grasp'):
            v = torch.cat([r[k] for r in R])
            out[k] = torch.zeros(n, dtype=v.dtype, device=DEV).index_copy_(0, i, v) if k != 'score' else torch.full((n,), 99., device=DEV).index_copy_(0, i, v)
    return out


def _look(m, s, kind, f1):
    """Quick checks and cost every 0.05 s. -> dict of [n]."""
    import gripper as G
    from map_provider import OracleMap
    n = len(m.T)
    tg = m.t[:, kind + 2]                                                   # knots: start, departure, via states, grasp ..
    te = over(m, s, tg)
    S = int(math.ceil(float(te.max()) / STEP))
    t = STEP * torch.arange(1, S + 1, device=DEV)[None].expand(n, S)
    p, v, a, j = m.sample(t)
    on = t <= te[:, None]
    f = p.reshape(-1, 5)
    r = lambda x: x.repeat_interleave(S, 0)
    # gripper points against the board and, before the grasp, against the object
    W = P.gripper_points(s['X'], f, torch.full((n * S, 2), G.TRAVEL, device=DEV)).view(n, S, -1, 3)
    mp = OracleMap(s['centre'], s['tyaw'], s['half'], s['top'] + .003, s['thick'] + .003)
    board = mp.hits(W.view(n, -1, 3)).view(n, S, -1).any(-1) & on
    d = W - s['obj'][:, None, None]
    inside = ((d[..., :2].norm(dim=-1) < s['d'][:, None, None] / 2 + .001) & (d[..., 2].abs() < s['h'][:, None, None] / 2)).any(-1) & (t < tg[:, None] - .02)
    zg = m.P[:, kind + 2, 2]
    drag = (t > tg[:, None]) & on & (p[..., 2] < zg[:, None] - .003)
    top = (p[..., 2] - s['top'][:, None] > .75) & on
    c, sn = torch.cos(s['tyaw'])[:, None], torch.sin(s['tyaw'])[:, None]
    e = p[..., :2] - s['centre'][:, None]
    l = torch.stack((c * e[..., 0] + sn * e[..., 1], -sn * e[..., 0] + c * e[..., 1]), -1).view(-1, 2)
    lack = ((.1 - f1(l, f[:, 3] - r(s['tyaw']), f[:, 2], r(2 * s['half']), r(s['top']), f[:, 4])) / .1).clamp_min(0).square().view(n, S) * on
    hs = v[..., :2].norm(dim=-1)
    near = (t > tg[:, None] - .5) & (t < tg[:, None] + .85)                 # about 0.5 s before the beam to 0.5 s after the hold
    slowest = torch.where(near, hs, 9.).amin(1)
    J = m.jerk2()
    F1 = 10 * lack.sum(1) * STEP
    late = 10 * (lack * (t > tg[:, None])).sum(1) * STEP
    ok = m.ok & ~board.any(1) & ~inside.any(1) & ~drag.any(1) & ~top.any(1) & (te < 16)
    score = F1 + .025 * J[0] + J[1] / (720 * D) ** 2 + J[2] / (720 * D) ** 2 + .1 * te - 8 * (slowest / .5).clamp(0, 1)
    return dict(ok=ok, limits=m.ok, board=board.any(1), object=inside.any(1), drag=drag.any(1), F1=F1, F1_after=late, jerk=J[0], jerk_yaw=J[1], jerk_pitch=J[2], time=te, slowest=slowest, score=score, heading=m.P[:, kind + 2, 3], pitch_grasp=m.P[:, kind + 2, 4])


def make(variant=''):
    from reach5 import F1Pitch
    f1, s = F1Pitch(), starts()
    n, t0 = len(s['top']), time.time()
    for name, pitch in ((('N1r', False),) if variant else (('N1', False), ('N2', True))):
        g = torch.Generator(device=DEV).manual_seed(4)
        rows, acts = [], []
        for kind, share in ((0, .2), (1, .4), (2, .4)):
            m_ = int(RAW * share)
            i = torch.arange(n, device=DEV).repeat(m_)
            x = 2 * torch.rand(len(i), M.SIZE, generator=g, device=DEV) - 1
            for k in range(0, len(i), CHUNK):
                b = i[k:k + CHUNK]
                q = tile(s, b)
                m = plan(q, kind, x[k:k + CHUNK], pitch)
                r = look(m, q, kind, f1)
                rows.append({**{a: v.cpu() for a, v in r.items()}, 'start': b.cpu(), 'kind': torch.full((len(b),), kind)})
                acts.append(x[k:k + CHUNK].cpu())
        R, X = {a: torch.cat([r[a] for r in rows]) for a in rows[0]}, torch.cat(acts)
        out = dict(raw=len(X), seconds=round(time.time() - t0), share={a: round(float(R[a].float().mean()), 4) for a in ('ok', 'limits', 'board', 'object', 'drag')}, starts_with_one=round(float(torch.stack([(R['ok'] & (R['start'] == k)).any() for k in range(n)]).float().mean()), 4))
        # the best that differ: heading of the grasp by 25 deg or number of via states
        pick = -torch.ones(n, 32, dtype=torch.long)
        for k in range(n):
            j = (R['ok'] & (R['start'] == k)).nonzero()[:, 0]
            j = j[R['score'][j].argsort()] if not variant else j[torch.randperm(len(j), generator=torch.Generator().manual_seed(k))]
            got, rest = [], []
            for a in j.tolist()[:3000]:
                near = not variant and any(abs(math.remainder(float(R['heading'][a] - R['heading'][b]), 2 * math.pi)) < 25 * D and int(R['kind'][a]) == int(R['kind'][b]) for b in got)
                (rest if near else got).append(a)
                if len(got) == 32:
                    break
            got = (got + rest)[:32]
            pick[k, :len(got)] = torch.tensor(got, dtype=torch.long)
        # paths at 0.01 s of the first K of every start: lane = candidate * n + start, as for the policies
        few = (pick[:, :K] < 0).sum(1)
        out['starts_with_fewer_than_8_filled_by_repeating'] = int((few > 0).sum())
        for k in few.nonzero()[:, 0].tolist():
            pick[k, :K] = torch.where(pick[k, :K] < 0, pick[k, 0], pick[k, :K])
        lanes = pick[:, :K].T.reshape(-1)
        print('PASS', name, json.dumps(out), 'by kind', [round(float(R['ok'][R['kind'] == q].float().mean()), 4) for q in (0, 1, 2)], 'per start, sorted', sorted(torch.bincount(R['start'][R['ok']], minlength=n).tolist())[:20], 'median', int(torch.bincount(R['start'][R['ok']], minlength=n).median()), 'time ok', round(float((R['time'] < 14).float().mean()), 3), flush=True)
        assert bool((lanes >= 0).all()), 'a start without candidates'
        L, paths = 0, {}
        for kind in (0, 1, 2):
            i = (R['kind'][lanes] == kind).nonzero()[:, 0]
            if len(i):
                a = lanes[i]
                q = tile(s, R['start'][a].to(DEV))
                m = plan(q, kind, X[a].to(DEV), pitch)
                te = over(m, q, m.t[:, kind + 2])
                T = int(math.ceil(float(te.max()) * 100))
                t = .01 * torch.arange(1, T + 1, device=DEV)[None].expand(len(i), T)
                paths[kind] = (i, *(x.cpu() for x in m.sample(t)), (te * 100).round().long().cpu(), m.t[:, kind + 2].cpu())
                L = max(L, T)
        F = {q: torch.zeros(len(lanes), L, 5) for q in ('pref', 'vref', 'aref', 'jref')}
        ticks, tg = torch.zeros(len(lanes), dtype=torch.long), torch.zeros(len(lanes))
        for i, p, v, a, j, tk, g_ in paths.values():
            for q, x in zip(('pref', 'vref', 'aref', 'jref'), (p, v, a, j)):
                F[q][i, :x.shape[1]] = x
                F[q][i, x.shape[1]:] = x[:, -1:] if q == 'pref' else 0.
            ticks[i], tg[i] = tk, g_
        scene = {k: v[torch.arange(n, device=DEV).repeat(K)].cpu() for k, v in s.items() if torch.is_tensor(v) and v.dim() and len(v) == n}
        torch.save(dict(name=name, motion=F, ticks=ticks, t_grasp=tg, scene=scene, quick={a: v[lanes] for a, v in R.items()}, quick32={a: torch.where(pick >= 0, v[pick.clamp_min(0)].float(), torch.nan) for a, v in R.items()}, action=X[lanes], starts=n, summary=out), HERE / f'cache/cand_{name}.pt')
        q = R['score'][lanes].view(K, n)
        print('MADE', name, json.dumps(out), 'chosen: F1', [round(float(R['F1'][lanes].view(K, n)[k].mean()), 2) for k in (0, K - 1)], 'without cost', round(float((R['F1'][lanes].view(K, n) < .05).any(0).float().mean()), 3), 'slowest', round(float(R['slowest'][lanes].mean()), 3), 'time', round(float(R['time'][lanes].mean()), 2), 'score', round(float(q[0].mean()), 2), flush=True)


# ------------------------------------------------------------------ PhysX
def phys(names):
    sys.path.append(str(FAR))
    os.environ['EE_SIM_EVENTS'] = str(HERE / 'results/sim_events.jsonl')
    import gripper as G
    from far_config import LEVELS, make as cfg_of
    import sim5
    C = [torch.load(HERE / f'cache/cand_{q}.pt', weights_only=False) for q in names or ('N1', 'N2')]
    cat = lambda f: torch.cat([f(c) for c in C]).to(DEV)
    s = {k: cat(lambda c: c['scene'][k]) for k in C[0]['scene']}
    N = len(s['top'])
    cfg = cfg_of(**{**LEVELS['L4'], 'num_envs': N, 'seed': SIZES})
    back = sim5.PhysicsBackend5(cfg, DEV, given={k: s[k] for k in ('half', 'thick', 'd', 'h', 'm')})
    L = max(c['motion']['pref'].shape[1] for c in C)
    pad = lambda x, last: torch.cat((x, (x[:, -1:] if last else 0 * x[:, -1:]).expand(-1, L - x.shape[1], -1)), 1)
    Pr, V, A = (cat(lambda c: pad(c['motion'][q], q == 'pref')) for q in ('pref', 'vref', 'aref'))
    ticks, t0 = cat(lambda c: c['ticks']), time.time()
    grip, z = G.GripperControl(cfg, N, DEV), torch.zeros(N, device=DEV)
    p0 = torch.nn.functional.pad(s['p0'], (0, 1))
    back.reset(torch.ones(N, dtype=torch.bool, device=DEV), p0, torch.nn.functional.pad(s['v0'], (0, 1)), s)
    o = dict(t_ir=z - 1, t_true=z - 1, contact=z, moved=z, hold=z, passed=z.bool(), pass_t=z, success=z.bool(), v_ir=z, v_hold=z, slow=z + 9)
    ir, prev, was, S = z.bool(), (back.p.clone(), back.q.clone()), z.bool(), []
    with torch.inference_mode():
        for k in range(L):
            run, t = k < ticks, .01 * (k + 1)
            back.advance(Pr[:, k], V[:, k], A[:, k], grip.tick(ir, back.q.mean(-1)))
            ir = z.bool()
            for pp, qq in ((back.p, back.q), ((back.p + prev[0]) / 2, (back.q + prev[1]) / 2)):
                ir = ir | G.segment_cylinder(*P.ir_segment(pp, qq), back.obj_p, back.obj_axis, s['d'] / 2, s['h'])
            prev = back.p.clone(), back.q.clone()
            hs = back.v[:, :2].norm(dim=-1)
            new = ir & (o['t_ir'] < 0) & run
            o['t_ir'], o['v_ir'] = torch.where(new, t, o['t_ir']), torch.where(new, hs, o['v_ir'])
            o['moved'] = torch.where(run & (o['t_ir'] < 0), torch.maximum(o['moved'], (back.obj_p[:, :2] - s['obj'][:, :2]).norm(dim=-1)), o['moved'])
            o['contact'] = torch.where(run, torch.maximum(o['contact'], back.contact_max), o['contact'])
            h = back.held()
            o['hold'] = torch.where(h, o['hold'] + .01, 0.)
            got = (o['hold'] >= .1) & (o['t_true'] < 0) & run
            o['t_true'], o['v_hold'] = torch.where(got, t, o['t_true']), torch.where(got, hs, o['v_hold'])
            bottom, d = back.obj_p[:, 2] - s['h'] / 2 - s['top'], (back.obj_p[:, :2] - s['region']).norm(dim=-1)
            o['passed'] = (o['passed'] | ((o['hold'] >= .5) & (bottom >= .05) & (d <= cfg.region_r))) & h
            o['pass_t'] = torch.where(o['passed'], o['pass_t'] + .01, 0.)
            o['success'] |= run & (o['pass_t'] >= .45) & (o['contact'] <= 2.)      # as ee_trajectory_far (0.5 s); its episodes end 0.5 s after the reference is 2 cm inside the disc: 0.05 s for the lag of the drive
            S.append((grip.state.clone().to(torch.uint8), hs.clone(), back.p.clone()))
    state, hs, p = (torch.stack([x[i] for x in S], 1).cpu() for i in range(3))
    o = {k: v.cpu() for k, v in o.items()}
    a = 0
    for c in C:
        i = slice(a, a + len(c['ticks']))
        a = i.stop
        c['phys'] = {k: v[i] for k, v in o.items()} | dict(state=state[i], speed=hs[i], p=p[i], seconds=time.time() - t0)
        torch.save(c, HERE / f"cache/cand_{c['name']}.pt")
        print('PHYSICS', c['name'], {k: round(float(v[i].float().mean()), 3) for k, v in o.items() if k in ('success', 'moved', 'contact')}, 'beam', round(float((o['t_ir'][i] > 0).float().mean()), 3), 'held once', round(float((o['t_true'][i] > 0).float().mean()), 3), 'v_hold', round(float(o['v_hold'][i][o['t_true'][i] > 0].mean()), 3), round(time.time() - t0), 's', flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    n = next((int(x[2:]) for x in sys.argv if x.startswith('n=')), 128)
    w = sys.argv[1]
    if w == 'old':
        old(n)
    elif w == 'old64':
        old64(n)
    elif w == 'phys':
        phys(sys.argv[2:])
    elif w in ('make', 'random'):
        make('' if w == 'make' else 'random')
    else:
        import evaluate5
        dict(solve=evaluate5.solve, report=evaluate5.report, part=evaluate5.part)[w]([x for x in sys.argv[2:] if '=' not in x])
