"""What can the hand do while the base drives along the edge of a table without stopping? Tables only, no network (rules: knowledge/tasks/ee_forward.md, 1.3).

  python -m ee_whole_body.running poses   -> cache/running_poses.pt   drawn and feasible poses per cell
  python -m ee_whole_body.running march   -> cache/running_march.pt   from feasible poses: base driven on in steps of 2.5 cm, hand held still in the world -> ONE connected stretch of l with start, end, distance, room, speeds of the joints
  python -m ee_whole_body.running prices  -> results/running_prices.json     the simple prices of speed against a linear programme
  python -m ee_whole_body.running report  -> results/running.json, cache/running_table.pt (what ee_geometry_rl/reach.py looks up)
Frame: the edge is the y axis, the board lies at x > 0. Yaw 0 = into the table. Travel +1: base heading +y, -1: -y. l: place of the hand along the travel, before (+) or behind (-) the axle. away: axle to edge.
Poses are drawn at each pitch and height with the base turned up to +-15 deg off the edge. Not found is not 'impossible'; fewer than 30 draws in a cell: `thin`, neither yes nor no."""
import json
import math
import sys
import time

import torch

from . import HERE

DEV, D = 'cuda:0', math.pi / 180
PITCH = (-30, -20, -10, 0, 5, 10, 15, 20, 30)
TOP, ABOVE, DEPTH = (.65, .775, .90), (.053, .12, .20, .35), (-.30, -.15, -.05, .05, .15, .25, .35)
YAW, AWAY = tuple(range(-180, 180, 15)), tuple(round(.25 + .1 * k, 2) for k in range(8))      # away: middle of bins of 10 cm
DRAWS, SEEDS, OFF, STEP, MOST, THIN = 300_000, 2, 15., .025, 40, 30
SHAPE = (len(PITCH), len(TOP), len(ABOVE), len(DEPTH), len(YAW), 2, len(AWAY))
wrap = lambda a: torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def board(top):
    from collision import table
    one = lambda *v: torch.tensor([v], device=DEV)
    T, h = table(one(.6, 0.), torch.zeros(1, device=DEV), one(1.2, 6.), torch.tensor([top], device=DEV), thick=.03, legs=False)      # legs of a long table are far away: only the board
    return T, h


def world(R, W, T, d, h):
    """Base heading h, TCP at (d, 0). -> pose of base_link, base (x, y, heading)."""
    from model import rz, tilt
    return R.place(W, T, torch.stack((d, 0 * d), 1), h + tilt(T[:, :3, :3])[1])


def poses():
    import tables
    import whole as B
    from .parallel import cheap
    R, t0 = tables.Reach(), time.time()
    drawn, good, keep = torch.zeros(SHAPE), torch.zeros(SHAPE), []
    g = torch.Generator(device=DEV).manual_seed(5)
    for a, pit in enumerate(PITCH):
        for b, top in enumerate(TOP):
            box = board(top)
            for c, up in enumerate(ABOVE):
                q, s, W, T = B.pitched(R.r, DRAWS, 'C2', top + up, pit * D, pit * D, seed=100 * a + 10 * b + c)
                if not len(q):
                    continue
                from model import tilt
                n, yr = len(q), tilt(T[:, :3, :3])[1]
                own = torch.cat([R.own(q[k:k + 20000], s[k:k + 20000], W[k:k + 20000]) for k in range(0, n, 20000)]) > R.S.margin
                for side in (0, 1):
                    h = (90. if side == 0 else -90.) * D + OFF * D * (2 * torch.rand(n, generator=g, device=DEV) - 1)
                    yaw = (torch.round(wrap(h + yr) / (15 * D)).long() + 12) % 24
                    for e, dep in enumerate(DEPTH):
                        M, base = world(R, W, T, torch.full((n,), dep, device=DEV), h)
                        w = torch.floor((-base[:, 0] - AWAY[0] + .05) / .1).long()
                        ok = (w >= 0) & (w < len(AWAY))
                        cell = yaw * len(AWAY) + w
                        m = lambda u: torch.bincount(cell[u], minlength=24 * len(AWAY)).view(24, -1).float().cpu()
                        drawn[a, b, c, e, :, side] = m(ok)
                        i = (ok & own).nonzero()[:, 0]
                        i = i[cheap(R.S, M[i], q[i], s[i], box) >= R.S.margin] if len(i) else i
                        if not len(i):
                            continue
                        i = i[R.S.box_distance(M[i], q[i], s[i], (box[0].expand(len(i), -1, -1, -1), box[1].expand(len(i), -1, -1))) >= R.S.margin]
                        u = torch.zeros(n, dtype=torch.bool, device=DEV)
                        u[i] = True
                        good[a, b, c, e, :, side] = m(u)
                        i = i[torch.randperm(len(i), generator=g, device=DEV)]     # the first SEEDS of every cell
                        o = cell[i].argsort(stable=True)
                        z = cell[i][o]
                        rank = torch.arange(len(z), device=DEV) - torch.searchsorted(z, z)
                        i = i[o][rank < SEEDS]
                        k = torch.tensor([a, b, c, e], device=DEV).expand(len(i), 4)
                        keep.append(torch.cat((k, yaw[i, None], torch.full_like(k[:, :1], side), w[i, None], q[i], s[i], base[i]), 1).float().cpu())
        print('POSES pitch', pit, 'cells with a pose', round(float((good[a].sum(-1) > 0).float().mean()), 3), 'thin', round(float((drawn[a].sum(-1) < THIN).float().mean()), 3), 'seeds', sum(map(len, keep)), round(time.time() - t0), 's', flush=True)
    torch.save(dict(drawn=drawn, good=good, seeds=torch.cat(keep)), HERE / 'cache/running_poses.pt')


def follow_on(R, q, s, base, G, dy, box, steps=4):
    """Base moved to `base` + its own way dy, hand kept at G [n, 4, 4]: joints from the neighbour (q, s) on. -> q, s, base, ok"""
    from model import log3
    r = R.r
    b = base.clone()
    b[:, 0], b[:, 1] = b[:, 0] + dy * torch.cos(b[:, 2]), b[:, 1] + dy * torch.sin(b[:, 2])
    w = torch.tensor([1., 1, 1, 1, 1, .15, .15], device=DEV)
    x, u = q, s

    def err():
        H = r.stand(b, u) @ r.arm(x)
        return torch.cat((G[:, :3, 3] - H[:, :3, 3], .3 * log3(G[:, :3, :3] @ H[:, :3, :3].transpose(1, 2))), 1)
    for _ in range(steps):
        _, Ja, Js = r.jacobian(b, u, x)
        J = torch.cat((Ja, Js), 2)
        J = torch.cat((J[:, :3], .3 * J[:, 3:]), 1) * w
        d = (J.transpose(1, 2) @ torch.linalg.solve(J @ J.transpose(1, 2) + 1e-5 * torch.eye(6, device=DEV), err()[..., None]))[..., 0] * w
        x, u = x + d[:, :5].clamp(-.4, .4), (u + d[:, 5:]).clamp(0, .252)
    e = err()
    ok = (e[:, :3].norm(dim=1) < .003) & (e[:, 3:].norm(dim=1) < .3 * D) & r.valid(x) & ((x - q).abs().amax(1) < .35)
    W = r.stand(b, u)
    # the way between: joints on the straight line, hand still within 5 mm, everything free
    H = r.stand((base + b) / 2, (s + u) / 2) @ r.arm((q + x) / 2)
    ok &= (H[:, :3, 3] - G[:, :3, 3]).norm(dim=1) < .005
    room = torch.full_like(dy, -1.)
    i = ok.nonzero()[:, 0]
    if len(i):
        room[i] = R.S.box_distance(W[i], x[i], u[i], (box[0][i], box[1][i]))
        i = i[room[i] >= R.S.margin]
        if len(i):
            room[i] = torch.minimum(room[i], R.own(x[i], u[i], W[i]))
    return x, u, b, ok & (room >= R.S.margin), room


def shares(r, q0, s0, q1, s1):
    """Largest share of the speed limits if the base drives 1 m/s over STEP."""
    v = r.set['speed_limits']
    d = (q1 - q0).abs() / STEP
    e = (q1 - q0) / STEP
    m = torch.stack((d[:, 0] / v['Shoulder_Revolve'], d[:, 1] / v['Shoulder_Bend'], (e[:, 2] + e[:, 3]).abs() / v['Elbow_Motor'], (e[:, 2] - e[:, 3]).abs() / v['Elbow_Motor'], d[:, 4] / v['Wrist_Twist']), 1)
    return torch.cat((m, (s1 - s0).abs() / STEP / v['Slide']), 1).amax(1)


def costs_of_speed(r, base, s, q, side):
    """Share of the speed limits for 1 m/s along the travel, 1 m/s into the table, 1 m/s up, 1 rad/s yaw, 1 rad/s pitch of the hand relative to the base [n, 5]: least-norm solution in units of the limits (roll and all others kept)."""
    v = r.set['speed_limits']
    _, Ja, Js = r.jacobian(base, s, q)
    lim = torch.tensor([v['Shoulder_Revolve'], v['Shoulder_Bend'], v['Elbow_Motor'] / 2, v['Elbow_Motor'] / 2, v['Wrist_Twist'], v['Slide'], v['Slide']], device=DEV)      # bend and twist share two motors: half each is always allowed
    J = torch.cat((Ja, Js), 2) * lim
    H = r.stand(base, s) @ r.arm(q)
    y = torch.atan2(H[:, 1, 0], H[:, 0, 0])
    z = torch.zeros_like(y)
    e = torch.where(side == 0, 1., -1.)
    B = torch.stack((torch.stack((z, e, z, z, z, z), 1), torch.stack((z + 1, z, z, z, z, z), 1), torch.stack((z, z, z + 1, z, z, z), 1), torch.stack((z, z, z, z, z, z + 1), 1), torch.stack((z, z, z, -torch.sin(y), torch.cos(y), z), 1)), 2)
    X = J.transpose(1, 2) @ torch.linalg.solve(J @ J.transpose(1, 2) + 1e-6 * torch.eye(6, device=DEV), B)
    return X.abs().amax(1)


def march():
    import tables
    R, t0 = tables.Reach(), time.time()
    P = torch.load(HERE / 'cache/running_poses.pt', weights_only=False)['seeds'].to(DEV)
    boxes = [board(t) for t in TOP]
    Tb, hb = torch.cat([b[0] for b in boxes]), torch.cat([b[1] for b in boxes])
    out = []
    for k in range(0, len(P), 40_000):
        p = P[k:k + 40_000]
        n, i, q0, s0, b0 = len(p), p[:, :7].long(), p[:, 7:12], p[:, 12:14], p[:, 14:17]
        G, box = R.r.stand(b0, s0) @ R.r.arm(q0), (Tb[i[:, 1]], hb[i[:, 1]])
        e = torch.where(i[:, 5] == 0, 1., -1.)
        l0 = -b0[:, 1] * e                                                   # hand at y = 0
        ends, room, rate = [], torch.full((n,), 9., device=DEV), torch.zeros(n, device=DEV)
        for way in (1., -1.):
            q, s, b, live, gone = q0.clone(), s0.clone(), b0.clone(), torch.ones(n, dtype=torch.bool, device=DEV), torch.zeros(n, device=DEV)
            for _ in range(MOST):
                j = live.nonzero()[:, 0]
                if not len(j):
                    break
                x, u, c, ok, r_ = follow_on(R, q[j], s[j], b[j], G[j], torch.full((len(j),), way * STEP, device=DEV), (box[0][j], box[1][j]))
                h, m = j[ok], ok
                rate[h] = torch.maximum(rate[h], shares(R.r, q[h], s[h], x[m], u[m]))
                room[h] = torch.minimum(room[h], r_[m])
                q[h], s[h], b[h] = x[m], u[m], c[m]
                gone[h] += STEP * torch.cos(b0[h, 2] - math.pi / 2 * e[h])       # progress along the edge
                live[j[~ok]] = False
            ends.append(gone)
        # base on by `gone` -> the hand falls back: l goes down
        out.append(torch.cat((p[:, :7], (l0 - ends[0])[:, None], (l0 + ends[1])[:, None], l0[:, None], -b0[:, :1], (b0[:, 2] - math.pi / 2 * e)[:, None], room[:, None], rate[:, None], costs_of_speed(R.r, b0, s0, q0, i[:, 5])), 1).cpu())
        print('MARCH', k + n, 'of', len(P), 'length, 50 / 90 / 100 %', [round(float(v), 3) for v in (out[-1][:, 8] - out[-1][:, 7]).quantile(torch.tensor([.5, .9, 1.]))], round(time.time() - t0), 's', flush=True)
    torch.save(dict(seeds=torch.cat(out), columns=['pitch', 'top', 'above', 'depth', 'yaw', 'side', 'away', 'l_from', 'l_to', 'l_start', 'distance', 'off_parallel', 'room', 'share_per_m_s', 'v_along', 'v_in', 'v_up', 'yaw_rate', 'pitch_rate']), HERE / 'cache/running_march.pt')


def _least(job):
    """Least possible largest share of the joint speeds for a relative motion of the hand (linear programme)."""
    import numpy as np
    from scipy.optimize import linprog
    A, b, L = job
    E = np.zeros((7, 7))
    E[0, 0] = E[1, 1] = E[4, 4] = E[5, 5] = E[6, 6] = 1
    E[2, 2] = E[2, 3] = E[3, 2] = 1
    E[3, 3] = -1
    r = linprog(np.r_[np.zeros(7), 1.], A_ub=np.r_[np.c_[E, -L], np.c_[-E, -L]], b_ub=np.zeros(14), A_eq=np.c_[A, np.zeros(6)], b_eq=b, bounds=[(None, None)] * 7 + [(0, None)], method='highs')
    return r.fun if r.status == 0 else float('nan')


def prices(n=1500):
    """The simple sum price x speed against the linear programme, for drawn poses and drawn motions of the hand (up to 1 m/s level, 0.3 m/s up, 2 rad/s yaw, 1 rad/s pitch) -> results/running_prices.json"""
    from multiprocessing import get_context

    from model import Robot
    r, g = Robot(DEV, torch.float64), torch.Generator().manual_seed(2)
    p = torch.load(HERE / 'cache/running_poses.pt', weights_only=False)['seeds']
    p = p[torch.randperm(len(p), generator=g)[:n]].double().to(DEV)
    q, s, b, side = p[:, 7:12], p[:, 12:14], p[:, 14:17], p[:, 5].long()
    u = ((2 * torch.rand(n, 5, generator=g, dtype=torch.float64) - 1) * torch.tensor([1., 1., .3, 2., 1.])).to(DEV)
    a = (costs_of_speed(r, b, s, q, side) * u.abs()).sum(1)
    _, Ja, Js = r.jacobian(b, s, q)
    H = r.stand(b, s) @ r.arm(q)
    y, e = torch.atan2(H[:, 1, 0], H[:, 0, 0]), torch.where(side == 0, 1., -1.)
    B = torch.stack((u[:, 1], e * u[:, 0], u[:, 2], -torch.sin(y) * u[:, 4], torch.cos(y) * u[:, 4], u[:, 3]), 1)
    v = r.set['speed_limits']
    import numpy as np
    L = np.array([v['Shoulder_Revolve'], v['Shoulder_Bend'], v['Elbow_Motor'], v['Elbow_Motor'], v['Wrist_Twist'], v['Slide'], v['Slide']])
    J = torch.cat((Ja, Js), 2).cpu().numpy()
    with get_context('spawn').Pool(6) as P:
        l = torch.tensor(P.map(_least, [(J[i], B[i].cpu().numpy(), L) for i in range(n)], chunksize=50))
    a = a.cpu()
    m = torch.isfinite(l)
    a, l = a[m], l[m]
    rk = lambda z: z.argsort().argsort().double()
    out = dict(note=prices.__doc__, compared=int(m.sum()), rank_correlation=round(float(torch.corrcoef(torch.stack((rk(a), rk(l))))[0, 1]), 3), ratio_10_50_90=[round(float(z), 2) for z in (a / l).quantile(torch.tensor([.1, .5, .9], dtype=torch.float64))], possible_by_the_programme=round(float((l <= 1).double().mean()), 3), possible_by_the_sum=round(float((a <= 1).double().mean()), 3), sum_says_yes_programme_no=int(((a <= 1) & (l > 1)).sum()), sum_says_no_programme_yes=int(((a > 1) & (l <= 1)).sum()))
    json.dump(out, open(HERE / 'results/running_prices.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'report':
        from .running_report import report
        report()
    else:
        globals()[sys.argv[1]]()
