"""Phase D: what can be expressed at all? Several whole motions from the same starts, no learning. Diagnosis only: random motions are no teacher and no target.

  S1b, S3a   8 motions per start of the trained policies: first decision drawn from their wide distribution as in the training, the rest mean outputs (PhysX, ee_trajectory_far)
  N1, N2     motions of motion.py from uniformly random actions (RAW per start), N1 pitch 0, N2 pitch free: the same random numbers. Left out: limits broken, gripper into the board or into the object before the grasp, load dragged over the
             table. Of the rest the 8 (32) best by the quick cost along the motion (F1 with pitch, jerk, time, speed kept), different from one another. Then the same whole-body search and PhysX as for the others

  python candidates.py old [n=128]       -> cache/cand_S1b.pt, cand_S3a.pt, starts.pt                (PhysX)
  python candidates.py record            the same motions of S1b, S3a once more, everything kept that judge5.py needs -> cache/phys_S1b.pt, phys_S3a.pt; `phys S1b S3a`: their references in the simulator of N1, N2 (check)   (PhysX)
  python candidates.py make              -> cache/cand_N1.pt, cand_N2.pt
  python candidates.py phys              -> true grasps of N1, N2 (open loop, beam and automatic closing) into the same files   (PhysX)
  python candidates.py old64             -> S1b64, S3a64: 64 motions per start of the trained policies, the 8 best by the same quick cost and the same rule of difference (what the choice alone gives)   (PhysX)
  python candidates.py random            -> N1r: 8 of the motions that pass the checks, drawn without the quick cost (what the representation alone gives); then `phys N1r`
  python candidates.py select            -> cand_N1_8 .. cand_N2_256, cand_N0, results/select.json: what the choice alone gives, 8 .. 4,096 random actions per start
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
FIELDS = ('p', 'v', 'pref', 'vref', 'aref', 'jref', 'q', 'ir', 'state', 'obj', 'held', 'contact', 'live')
FAR = HERE.parent / 'ee_trajectory_far'


def finish(name, T, ticks, scene, k, same, cfg, seconds):
    """Judges a record and keeps the small results -> cache/phys_<name>.pt."""
    import judge5
    pad = lambda x: torch.nn.functional.pad(x, (0, 5 - x.shape[-1])) if x.shape[-1] == 4 else x
    R = {q: (pad(v) if q in ('p', 'v', 'pref', 'jref') else v) for q, v in T.items() if q in ('p', 'v', 'pref', 'jref', 'q', 'ir', 'state', 'obj', 'held', 'contact')}
    J = judge5.judge(dict(R, end=ticks), scene, cfg)
    torch.save(dict(name=name, judged=J, same=same, official=None if k is None else (k['true_success'] > 0), speed=R['v'][..., :2].norm(dim=-1), seconds=seconds), HERE / f'cache/phys_{name}.pt')
    said = '' if k is None else f"official success {float((k['true_success'] > 0).float().mean()):.4f}, agrees in {float(((k['true_success'] > 0) == J['success']).float().mean()):.4f}, v_hold official {float(k['v_at_hold'].mean()):.4f}, slowest agrees within 0.01 in {float(((torch.nan_to_num(k['v_min_grasp'], 0.) - J['slowest']).abs() < .01).float().mean()):.4f}, turn within 1 deg in {float(((torch.nan_to_num(k['turn_grasp'], 180.) - J['turn']).abs() < 1.).float().mean()):.4f}"
    print('JUDGED', name, 'success', round(float(J['success'].float().mean()), 4), 'held 1 s after', round(float(J['held_after'].float().mean()), 4), 'v_hold', round(float(J['v_hold'].mean()), 4), 'why not', {judge5.FAIL[i]: int((J['why'] == i).sum()) for i in range(1, 8) if int((J['why'] == i).sum())}, 'no reason but no passage', int(((J['why'] == 0) & ~J['success']).sum()), said, flush=True)
    return J


# ------------------------------------------------------------------ trained policies
def old(n, again=False):
    """again: only the record for judge5.py (cache/phys_<name>.pt); the references have to be those whose whole-body motions were looked for."""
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
        T = {q: torch.stack([f[q].cpu() for _, F_, _ in rec for f in F_], 1) for q in FIELDS}
        T['live'] &= ~torch.stack([d.cpu() for _, _, d in rec], 1).repeat_interleave(len(rec[0][1]), 1)
        ticks = T['live'].sum(1)
        T = {q: v[:, :int(ticks.max()) + 100].clone() for q, v in T.items()}
        k = {q: v for q, v in k.items() if v.dim() <= 2}
        assert torch.equal(k['i_key'].view(K, n), k['i_key'][:n][None].expand(K, n))
        if again:
            o = torch.load(HERE / f'cache/cand_{name}.pt', weights_only=False)
            L = min(o['motion']['pref'].shape[1], T['pref'].shape[1])
            m = (torch.arange(L)[None] < torch.minimum(ticks, o['ticks'])[:, None])[..., None]
            same = ((T['pref'][:, :L] - o['motion']['pref'][:, :L]).abs() * m).amax((1, 2)) < .002
            same &= ticks == o['ticks']
            print('SAME', name, 'references as before', int(same.sum()), 'of', len(same), flush=True)
            finish(name, T, ticks, first, k, same, c, time.time() - t0)
            continue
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
            T = {q: torch.stack([f[q].cpu() for _, F_, _ in rec for f in F_], 1) for q in FIELDS}
            T['live'] &= ~torch.stack([d.cpu() for _, _, d in rec], 1).repeat_interleave(len(rec[0][1]), 1)
            ticks = T['live'].sum(1)
            T = {q: v[:, :min(1900, int(ticks.max()) + 100)].clone() for q, v in T.items()}
            beam = torch.where(T['ir'].any(1), T['ir'].float().argmax(1), ticks - 1)
            z = quick(dict(T, scene=first, beam=beam), n, f1)
            keep.append(dict(T=T, ticks=ticks, k={q: v for q, v in k.items() if v.dim() == 1}, z={q: v.cpu() for q, v in z.items()}, head=T['pref'][torch.arange(len(ticks)), beam.clamp_max(T['pref'].shape[1] - 1), 3], kind=g['g'][:, 0].cpu().round().long(), scene=first))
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
        torch.save(dict(out, motion={q: v for q, v in out['motion'].items() if q in ('p', 'v', 'pref', 'ir', 'state', 'live', 'jref')}), HERE / f'cache/cand_{name}64.pt')
        finish(name + '64', out['motion'], out['ticks'], out['scene'], out['stats'], torch.ones(len(i), dtype=torch.bool), c, time.time() - t0)
        print('CANDIDATES', name + '64', out['summary'], 'chosen: F1', round(float(out['quick']['F1'].mean()), 3), 'success', round(float((out['stats']['true_success'] > 0).float().mean()), 3), flush=True)
        del keep
    FE.leave()


# ------------------------------------------------------------------ random whole motions
def starts(file='starts'):
    import gripper as G
    s = {k: v.to(DEV) for k, v in torch.load(HERE / f'cache/{file}.pt').items()}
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
    if not len(i):
        return dict(out, score=torch.full((n,), 99., device=DEV))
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


def raw(pitch, s, f1, seed=4):
    """RAW random actions per start (always the same numbers) with the quick checks and cost. -> R, X, seconds of the two parts."""
    n, g, rows, acts, sec = len(s['top']), torch.Generator(device=DEV).manual_seed(seed), [], [], [0., 0.]
    for kind, share in ((0, .2), (1, .4), (2, .4)):
        i = torch.arange(n, device=DEV).repeat(int(RAW * share))
        x = 2 * torch.rand(len(i), M.SIZE, generator=g, device=DEV) - 1
        for k in range(0, len(i), CHUNK):
            b = i[k:k + CHUNK]
            q = tile(s, b)
            torch.cuda.synchronize()
            t0 = time.time()
            m = plan(q, kind, x[k:k + CHUNK], pitch)
            torch.cuda.synchronize()
            t1 = time.time()
            r = look(m, q, kind, f1)
            rows.append({**{a: v.cpu() for a, v in r.items()}, 'start': b.cpu(), 'kind': torch.full((len(b),), kind)})
            acts.append(x[k:k + CHUNK].cpu())
            sec[0], sec[1] = sec[0] + t1 - t0, sec[1] + time.time() - t1
    return {a: torch.cat([r[a] for r in rows]) for a in rows[0]}, torch.cat(acts), dict(seconds_plans=round(sec[0], 2), seconds_quick_checks_and_cost=round(sec[1], 2), plans=len(torch.cat(acts)))


def keep(name, lanes, R, X, s, pitch, extra, most=1700):
    """Writes the motions `lanes` [candidate * start] with their paths at 0.01 s."""
    n, L, paths = len(s['top']), 0, {}
    for kind in (0, 1, 2):
        i = (R['kind'][lanes] == kind).nonzero()[:, 0]
        if len(i):
            a = lanes[i]
            q = tile(s, R['start'][a].to(DEV))
            m = plan(q, kind, X[a].to(DEV), pitch)
            te = over(m, q, m.t[:, kind + 2]).clamp_max(most * .01)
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
    scene = {k: v[torch.arange(n, device=DEV).repeat(len(lanes) // n)].cpu() for k, v in s.items() if torch.is_tensor(v) and v.dim() and len(v) == n}
    torch.save(dict(name=name, motion=F, ticks=ticks, t_grasp=tg, scene=scene, quick={a: v[lanes] for a, v in R.items()}, action=X[lanes], starts=n, **extra), HERE / f'cache/cand_{name}.pt')


def make(variant=''):
    from reach5 import F1Pitch
    f1, s = F1Pitch(), starts()
    n = len(s['top'])
    for name, pitch in ((('N1r', False),) if variant else (('N1', False), ('N2', True))):
        R, X, sec = raw(pitch, s, f1)
        out = dict(raw=len(X), seconds=sec, share={a: round(float(R[a].float().mean()), 4) for a in ('ok', 'limits', 'board', 'object', 'drag')}, starts_with_one=round(float(torch.stack([(R['ok'] & (R['start'] == k)).any() for k in range(n)]).float().mean()), 4))
        pick = -torch.ones(n, 32, dtype=torch.long)
        for k in range(n):
            j = (R['ok'] & (R['start'] == k)).nonzero()[:, 0]
            got = j[torch.randperm(len(j), generator=torch.Generator().manual_seed(k))][:32].tolist() if variant else j[differ(R['score'][j], R['heading'][j], R['kind'][j], 32)].tolist()
            pick[k, :len(got)] = torch.tensor(got, dtype=torch.long)
        few = (pick[:, :K] < 0).sum(1)
        out['starts_with_fewer_than_8_filled_by_repeating'] = int((few > 0).sum())
        for k in few.nonzero()[:, 0].tolist():
            pick[k, :K] = torch.where(pick[k, :K] < 0, pick[k, 0], pick[k, :K])
        lanes = pick[:, :K].T.reshape(-1)
        assert bool((lanes >= 0).all()), 'a start without candidates'
        f = HERE / f'cache/cand_{name}.pt'
        assert not f.exists(), f'{f} exists: its whole-body motions belong to it'
        keep(name, lanes, R, X, s, pitch, dict(summary=out, quick32={a: torch.where(pick >= 0, v[pick.clamp_min(0)].float(), torch.nan) for a, v in R.items()}))
        print('MADE', name, json.dumps(out), 'F1', round(float(R['F1'][lanes].mean()), 2), 'slowest', round(float(R['slowest'][lanes].mean()), 3), flush=True)


SIZES_RAW = (8, 64, 256, 4096)


def select():
    """How much of N1, N2 is the choice? Of the first m random actions of every start (random order, the same for N1 and N2) the best by the quick cost, m = 8, 64, 256, all. Quick figures for all m; paths of the ONE best for m = 8, 64, 256
    (cand_<name>_8 ..: 128 motions each; all: the first candidate of N1, N2, already searched). And N0: 8 random actions without any check."""
    from reach5 import F1Pitch
    f1, s = F1Pitch(), starts()
    n, out = len(s['top']), dict(note='choice with what is known before the motion (plan, map, F1): usable online. S1b64, S3a64 choose after their motions have been run in the simulator: not usable online')
    for name, pitch in (('N1', False), ('N2', True)):
        R, X, sec = raw(pitch, s, f1)
        old_ = torch.load(HERE / f'cache/cand_{name}.pt', weights_only=False)
        per = len(X) // n
        order = torch.stack([(R['start'] == k).nonzero()[:, 0][torch.randperm(per, generator=torch.Generator().manual_seed(500 + k))] for k in range(n)])
        z, res = torch.where(R['ok'], R['score'], 99.)[order], {}
        for m in SIZES_RAW:
            m_ = min(m, per)
            b, i = z[:, :m_].min(1)
            a, some = order[torch.arange(n), i], b < 90
            g = lambda q: round(float(R[q][a][some].float().mean()), 3)
            res[m] = dict(starts_with_one=round(float(some.float().mean()), 4), of_those={q: g(q) for q in ('score', 'F1', 'F1_after', 'slowest', 'time', 'jerk')}, F1_below_005=round(float((R['F1'][a][some] < .05).float().mean()), 3), seconds_plans=round(sec['seconds_plans'] * m_ / per, 2), seconds_quick=round(sec['seconds_quick_checks_and_cost'] * m_ / per, 2))
            if m < 4096:
                keep(f'{name}_{m}', a, R, X, s, pitch, dict(some=some))
            else:
                same = (X[a] - old_['action'][:n]).abs().amax(1) < 1e-6
                res[m]['is_the_first_candidate_of_the_set'] = round(float(same.float().mean()), 3)
        out[name] = dict(per_start=res, all=sec)
        if not pitch:
            keep('N0', order[:, :K].T.reshape(-1), R, X, s, pitch, dict(ok=R['ok'][order[:, :K].T.reshape(-1)]))
            out['N0'] = dict(pass_the_checks=round(float(R['ok'][order[:, :K]].float().mean()), 4))
        print('SELECT', name, json.dumps(out[name]), flush=True)
    json.dump(out, open(HERE / 'results/select.json', 'w'), indent=1)


# ------------------------------------------------------------------ PhysX
def phys(names, replay=None):
    """Open loop, 100 Hz, beam (object or table, also between two ticks) and automatic closing as in ee_trajectory_far; one second more than the episode, straight on. replay: references of a policy instead (check of this simulator against the old one)."""
    sys.path.append(str(FAR))
    os.environ['EE_SIM_EVENTS'] = str(HERE / 'results/sim_events.jsonl')
    import gripper as G
    from far_config import LEVELS, make as cfg_of
    from map_provider import OracleMap
    import sim5
    C = [torch.load(HERE / f'cache/cand_{q}.pt', weights_only=False) for q in names or ('N1', 'N2')]
    five = lambda x: torch.nn.functional.pad(x, (0, 5 - x.shape[-1]))
    cat = lambda f: torch.cat([f(c) for c in C]).to(DEV)
    s = {k: cat(lambda c: c['scene'][k]) for k in C[0]['scene'] if all(k in c['scene'] for c in C)}
    N = len(s['top'])
    cfg = cfg_of(**{**LEVELS['L4'], 'num_envs': N, 'seed': SIZES})
    back = sim5.PhysicsBackend5(cfg, DEV, given={k: s[k] for k in ('half', 'thick', 'd', 'h', 'm')})
    ticks, t0 = cat(lambda c: c['ticks']), time.time()
    L = int(ticks.max()) + 100
    k = torch.arange(N, device=DEV)

    for c in C:                                                             # policies: speeds and accelerations of the reference from its places, one-sided at the last tick
        if 'vref' not in c['motion']:
            y = c['motion']['pref'][..., 3]                                 # recorded within +-180 deg: without the jumps of 360 deg, else the drive turns the gripper once around
            y = torch.cat((c['scene']['p0'][:, 3:4], y), 1).double()
            y = y[:, 1:] - 2 * math.pi * torch.round(torch.diff(y, dim=1) / (2 * math.pi)).cumsum(1)
            c['motion']['pref'] = torch.cat((c['motion']['pref'][..., :3], y[..., None].float()), -1)
            for q, w in (('vref', 'pref'), ('aref', 'vref')):
                x, j = c['motion'][w], torch.arange(len(c['ticks']))
                g, e = torch.zeros_like(x), c['ticks'] - 1
                g[:, 1:-1], g[:, 0] = (x[:, 2:] - x[:, :-2]) / .02, (x[:, 1] - x[:, 0]) / .01
                g[j, e] = (x[j, e] - x[j, e - 1]) / .01
                c['motion'][q] = g

    def full(q):
        x = torch.cat([torch.nn.functional.pad(five(c['motion'][q]), (0, 0, 0, max(0, L - c['motion'][q].shape[1])))[:, :L] for c in C]).to(DEV)
        return x
    Pr, V, A, Jr = (full(q) for q in ('pref', 'vref', 'aref', 'jref'))
    e = ticks - 1                                                           # behind the end: straight on with the last level velocity
    late = (torch.arange(L, device=DEV)[None] - e[:, None]).clamp_min(0)[..., None]
    pe, ve = Pr[k, e], V[k, e] * torch.tensor([1., 1., 0., 0., 0.], device=DEV)
    Pr, V, A, Jr = torch.where(late > 0, pe[:, None] + .01 * late * ve[:, None], Pr), torch.where(late > 0, ve[:, None], V), torch.where(late > 0, 0., A), torch.where(late > 0, 0., Jr)
    grip, z = G.GripperControl(cfg, N, DEV), torch.zeros(N, device=DEV)
    m = OracleMap(s['centre'], s['tyaw'], s['half'], s['top'], s['thick'])
    back.reset(torch.ones(N, dtype=torch.bool, device=DEV), five(s['p0']), five(s['v0']), s)
    ir, prev, S = z.bool(), (back.p.clone(), back.q.clone()), []
    with torch.inference_mode():
        for i in range(L):
            back.advance(Pr[:, i], V[:, i], A[:, i], grip.tick(ir, back.q.mean(-1)))
            ir = z.bool()
            for pp, qq in ((back.p, back.q), ((back.p + prev[0]) / 2, (back.q + prev[1]) / 2)):
                a, b = P.ir_segment(pp, qq)
                ir = ir | G.segment_cylinder(a, b, back.obj_p, back.obj_axis, s['d'] / 2, s['h']) | G.segment_board(a, b, m)
            prev = back.p.clone(), back.q.clone()
            S.append([x.cpu() for x in (back.p, back.v, back.q, ir, grip.state.to(torch.uint8), back.obj_p, back.held(), back.contact_max)])
    R = {q: torch.stack([x[i] for x in S], 1) for i, q in enumerate(('p', 'v', 'q', 'ir', 'state', 'obj', 'held', 'contact'))} | dict(pref=Pr.cpu(), jref=Jr.cpu())
    a = 0
    for c in C:
        i = slice(a, a + len(c['ticks']))
        a = i.stop
        name = c['name'] + ('_replay' if 'stats' in c else '')
        J = finish(name, {q: v[i] for q, v in R.items()}, c['ticks'], c['scene'], c.get('stats'), torch.ones(len(c['ticks']), dtype=torch.bool), cfg, time.time() - t0)
        if 'phys' in c:                                                     # the first evaluation, with its own rules
            o = c['phys']['success']
            print('  first evaluation', round(float(o.float().mean()), 4), 'then success and now not', int((o & ~J['success']).sum()), 'the other way', int((~o & J['success']).sum()), flush=True)
    print('PHYSICS', round(time.time() - t0), 's', N, 'motions', flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    n = next((int(x[2:]) for x in sys.argv if x.startswith('n=')), 128)
    w = sys.argv[1]
    if w in ('old', 'record'):
        old(n, w == 'record')
    elif w == 'old64':
        old64(n)
    elif w == 'phys':
        phys(sys.argv[2:])
    elif w == 'select':
        select()
    elif w in ('make', 'random'):
        make('' if w == 'make' else 'random')
    else:
        import evaluate5
        dict(solve=evaluate5.solve, report=evaluate5.report, part=evaluate5.part)[w]([x for x in sys.argv[2:] if '=' not in x])
