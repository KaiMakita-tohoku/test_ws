"""The motions to follow: whole-body motions the kinematic search has found (src/ee_motion/cache), as functions of time.

  python -m ee_whole_body.plans choose    -> results/chosen.json (64, rules: knowledge/tasks/ee_whole_body.md, 2), cache/chosen.pt
  python -m ee_whole_body.plans load      -> results/load.json: what the search did not look at: does the robot tip over at the accelerations of these motions? (point where the ground carries, against the supports)"""
import json
import math
import sys

import torch

from . import GEO, HERE, OLD

DEV, H = 'cuda:0', .1                                                        # s between the knots of the search
SIDES = ('front', 'side', 'behind')


def at(x, last, t):
    """Catmull-Rom of path.Path.check: x [N, K, 10], last knot [N], times t [N, ..] s -> places, speeds, accelerations (jump at the knots)."""
    N, sh = len(x), t.shape
    t = t.reshape(N, -1)
    k = (t / H).floor().long()
    k = torch.minimum(k.clamp_min(0), last[:, None] - 1)
    u = (t / H - k).clamp(0, 1)[..., None]
    g = lambda i: x.gather(1, i.clamp(0, x.shape[1] - 1)[..., None].expand(-1, -1, x.shape[2]))
    a, b, c, d = g(k - 1), g(k), g(k + 1), g(k + 2)
    c2 = torch.where((k + 2 <= last[:, None])[..., None], d, 2 * c - b)
    a2 = torch.where((k >= 1)[..., None], a, 2 * b - c)
    m0, m1 = (c - a2) / 2, (c2 - b) / 2
    if x.shape[2] == 20:                                                     # with slopes (`smooth`): acceleration continuous
        m0, m1, b, c = b[..., 10:], c[..., 10:], b[..., :10], c[..., :10]
    p = (2 * u ** 3 - 3 * u ** 2 + 1) * b + (u ** 3 - 2 * u ** 2 + u) * m0 + (-2 * u ** 3 + 3 * u ** 2) * c + (u ** 3 - u ** 2) * m1
    v = ((6 * u ** 2 - 6 * u) * b + (3 * u ** 2 - 4 * u + 1) * m0 + (-6 * u ** 2 + 6 * u) * c + (3 * u ** 2 - 2 * u) * m1) / H
    w = ((12 * u - 6) * b + (6 * u - 4) * m0 + (-12 * u + 6) * c + (6 * u - 2) * m1) / H ** 2
    return tuple(z.view(*sh, 10) for z in (p, v, w))


def smooth(x, last):
    """[N, K, 10] -> [N, K, 20] with the slopes (per knot step) of the natural cubic spline through the same knots."""
    out = torch.zeros_like(x)
    for i, n in enumerate(last.tolist()):
        y = x[i, :n + 1].double()
        A = torch.diag(torch.full((n + 1,), 4., dtype=y.dtype, device=y.device)) + torch.diag(torch.ones(n, dtype=y.dtype, device=y.device), 1) + torch.diag(torch.ones(n, dtype=y.dtype, device=y.device), -1)
        A[0, 0] = A[-1, -1] = 2.
        b = torch.cat((3 * (y[1:2] - y[:1]), 3 * (y[2:] - y[:-2]), 3 * (y[-1:] - y[-2:-1])))
        out[i, :n + 1] = torch.linalg.solve(A, b).to(x)
    return torch.cat((x, out), 2)


def pool():
    """All motions with: strict grasp, no stop, whole body found, base never below 0.1 m/s around the grasp, not across the board. -> rows (set, lane, start, side, speed at the hold)."""
    X, C = torch.load(OLD / 'cache/signal_truth.pt', map_location='cpu', weights_only=False), torch.load(GEO / 'cache/stored.pt', map_location='cpu', weights_only=False)
    m = X['good'] & (X['roll'] >= .1) & ~C['crossing']
    rows = [(X['set'][i], int(C['row'][i]), int(X['start'][i]), int(X['side'][i])) for i in m.nonzero()[:, 0].tolist()]
    from ee_geometry_rl import evaluate as E
    for q in ('G_g1_25', 'G_g2_25'):
        b, _, _, _, sd = E.measured(q)
        rows += [(q, i, i, int(sd[i])) for i in ((b['good_and_base_rolls'] > 0) & (b['across'] == 0)).nonzero()[:, 0].tolist()]
    return rows


def choose(front=18, side=24, behind=22):
    """One motion per start. Behind: every start that g2 solves (around, no stop, whole body, base rolls) with the motion of g2, the rest and all other sides drawn (seed 0) among the motions of the start, not the best ones."""
    rows, g = pool(), torch.Generator().manual_seed(0)
    by = {}
    for r in rows:
        by.setdefault((r[3], r[2]), []).append(r)
    out = []
    for sd, n in enumerate((front, side, behind)):
        starts = sorted(s for k, s in by if k == sd)
        g2 = [s for s in starts if sd == 2 and any(r[0] == 'G_g2_25' for r in by[2, s])]
        rest = [s for s in starts if s not in g2]
        pick = g2 + [rest[i] for i in torch.randperm(len(rest), generator=g).tolist()]
        for s in pick[:n]:
            l = by[sd, s]
            l2 = [r for r in l if r[0] == 'G_g2_25'] if s in g2 else l
            out.append(l2[int(torch.randint(len(l2), (1,), generator=g))])
    out.sort(key=lambda r: (r[3], r[2]))
    parts = []
    for q, i, s, sd in out:
        c, j, w = (torch.load(OLD / f'cache/{f}_{q}.pt', map_location='cpu', weights_only=False) for f in ('cand', 'phys', 'whole'))
        k, a = i // 128, i % 128
        x, live = w['parts'][k][0][a], w['parts'][k][1][a]
        n = int(live.sum())
        parts.append(dict(x=x[:n], ticks=int(c['ticks'][i]), pref=torch.nn.functional.pad(c['motion']['pref'][i], (0, 5 - c['motion']['pref'].shape[-1]))[:int(c['ticks'][i])], scene={h: v[i] for h, v in c['scene'].items() if torch.is_tensor(v) and v.dim()}, beam=int(j['judged']['beam'][i]), hold=int(j['judged']['hold'][i]), held=int(w['held'][i]), v_hold=float(j['judged']['v_hold'][i])))
    N, K = len(parts), max(len(p['x']) for p in parts)
    X = torch.stack([torch.cat((p['x'], p['x'][-1:].expand(K - len(p['x']), -1))) for p in parts])
    T = max(p['ticks'] for p in parts)
    P = torch.stack([torch.cat((p['pref'], p['pref'][-1:].expand(T - p['ticks'], -1))) for p in parts])
    d = dict(rows=out, x=X.float(), last=torch.tensor([len(p['x']) - 1 for p in parts]), ticks=torch.tensor([p['ticks'] for p in parts]), pref=P, scene={h: torch.stack([p['scene'][h] for p in parts]) for h in parts[0]['scene']}, beam=torch.tensor([p['beam'] for p in parts]), hold=torch.tensor([p['hold'] for p in parts]), side=torch.tensor([r[3] for r in out]), v_hold=torch.tensor([p['v_hold'] for p in parts]))
    (HERE / 'cache').mkdir(exist_ok=True)
    torch.save(d, HERE / 'cache/chosen.pt')
    json.dump(dict(rule=choose.__doc__, pool=len(rows), starts_in_the_pool=[sum(k == j for k, _ in by) for j in range(3)], motions=[dict(set=r[0], lane=r[1], start=r[2], side=SIDES[r[3]], hold_m_s=round(parts[i]['v_hold'], 2), seconds=round(parts[i]['ticks'] / 100, 2)) for i, r in enumerate(out)]), open(HERE / 'results/chosen.json', 'w'), indent=1)
    print('CHOSEN', N, 'of', len(rows), 'motions;', [int((d['side'] == j).sum()) for j in range(3)], 'g2 from behind', sum(r[0] == 'G_g2_25' and r[3] == 2 for r in out), 'sets', len({r[0] for r in out}))


def carried(r, x, last, t):
    """Point of the ground that carries the robot [N, S, 2] (frame of the base: x forwards, y left) for the motion of all its links (point masses, no turning of the links), and margin to the edges of the triangle wheel - wheel - caster (< 0: tips). Finite differences over 0.04 s of the centre of mass."""
    N, S = t.shape
    e = .04
    com, B = [], None
    for d in (-e, 0., e):
        p, _, _ = at(x, last, (t + d).clamp_min(0))
        y = p.reshape(-1, 10)
        W = r.stand(y[:, :3], y[:, 3:5].clamp(0, .252))
        c = r.centre_of_mass(y[:, 5:], y[:, 3:5].clamp(0, .252))
        com.append((W[:, :3, :3] @ c[..., None])[..., 0] + W[:, :3, 3])
        if d == 0:
            B, Y = W, y
    a = (com[0] - 2 * com[1] + com[2]) / e ** 2
    g = 9.81
    z = com[1][:, :2] - com[1][:, 2:3] * a[:, :2] / (g + a[:, 2:3])
    c, s = torch.cos(Y[:, 2]), torch.sin(Y[:, 2])
    f = lambda q: torch.stack((c * (q[:, 0] - Y[:, 0]) + s * (q[:, 1] - Y[:, 1]), -s * (q[:, 0] - Y[:, 0]) + c * (q[:, 1] - Y[:, 1])), 1)
    p = f(z)
    cw = (B[:, :3, :3] @ r.caster.to(B)[:, None])[..., 0] + B[:, :3, 3]
    k, h = f(cw[:, :2]), float(r.axle0[0, 1])
    A, C = torch.tensor([0., h], device=p.device), torch.tensor([0., -h], device=p.device)

    def edge(u, v, w):                                                       # distance to the line u - v, positive on the side of w
        n = torch.stack((-(v - u)[..., 1], (v - u)[..., 0]), -1)
        n = n / n.norm(dim=-1, keepdim=True)
        return ((p - u) * n).sum(-1) * torch.sign(((w - u) * n).sum(-1))
    m = torch.stack((edge(A.expand_as(p), C.expand_as(p), k), edge(A.expand_as(p), k, C.expand_as(p)), edge(C.expand_as(p), k, A.expand_as(p))), 1)
    return p.view(N, S, 2), m.amin(1).view(N, S), m.view(N, S, 3), a.view(N, S, 3)


def load():
    from model import Robot
    r = Robot(DEV)
    d = torch.load(HERE / 'cache/chosen.pt', map_location=DEV, weights_only=False)
    T = d['last'].float() * H
    t = (torch.arange(5, 1600, 2, device=DEV) * .01)[None].expand(len(T), -1)
    on = t < T[:, None] - .05
    t = torch.minimum(t, T[:, None] - .05)
    _, m, e, a = carried(r, d['x'], d['last'], t)
    p, v, w = at(d['x'], d['last'], t)
    fw = v[..., 0] * torch.cos(p[..., 2]) + v[..., 1] * torch.sin(p[..., 2])
    lat = (fw * v[..., 2]).abs()
    m2 = torch.where(on, m, 9.)
    share = ((m < 0) & on).float().sum(1) / on.sum(1)
    # smoothed over 0.1 s: a kink of the search at one knot is not a fall
    ms = torch.where(on, torch.nn.functional.avg_pool1d(m[:, None], 5, 1, 2)[:, 0], 9.)
    q = lambda z: [round(float(x), 3) for x in z.float().quantile(torch.tensor([0., .25, .5, .75, 1.], device=z.device))]
    out = dict(note=load.__doc__ or carried.__doc__, motions=len(T), least_margin_m=q(m2.amin(1)), least_margin_mean_of_01_s=q(ms.amin(1)), motions_that_leave_the_supports=int((m2.amin(1) < 0).sum()), motions_that_leave_them_over_01_s=int((ms.amin(1) < 0).sum()), share_of_the_time_outside=q(share), largest_sideways_acceleration=q(torch.where(on, lat, 0.).amax(1)), largest_base_speed=q(torch.where(on, fw.abs(), 0.).amax(1)), largest_turning=q(torch.where(on, v[..., 2].abs(), 0.).amax(1)),
               by_side={s: dict(motions=int((d['side'] == i).sum()), leave_over_01_s=int((ms.amin(1) < 0)[d['side'] == i].sum())) for i, s in enumerate(SIDES)})
    # the turns of check.py: where should the robot tip?
    y = torch.tensor([[0., 0., 0., .1442, .1442, 0., .3, -1.2, 0., 0.]], device=DEV)
    c = r.centre_of_mass(y[:, 5:], y[:, 3:5])
    W = r.stand(y[:, :3], y[:, 3:5])
    c = (W[:, :3, :3] @ c[..., None])[..., 0] + W[:, :3, 3]
    k = (W[:, :3, :3] @ r.caster.to(W)[:, None])[..., 0] + W[:, :3, 3]
    half = float(r.axle0[0, 1]) * (1 - float(c[0, 0]) / float(k[0, 0]))
    out['turns_of_check_py'] = dict(centre_of_mass=[round(float(z), 3) for z in c[0]], caster_x=round(float(k[0, 0]), 3), half_width_there=round(half, 3), tips_above_v_times_w_m_s2=round(9.81 * half * math.cos(math.atan2(float(r.axle0[0, 1]), abs(float(k[0, 0])))) / float(c[0, 2]) / math.cos(math.atan2(float(r.axle0[0, 1]), abs(float(k[0, 0])))), 2))
    json.dump(out, open(HERE / 'results/load.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


def grip():
    """How much friction do the two driven wheels need for these motions? The caster slides freely, so every horizontal force on the robot comes from the two wheels. Load of each wheel from the point where the ground carries the robot; the force and the moment about the axle shared by the wheels (sideways: by load, which is the best case).
    -> results/grip.json: needed friction (0.1 s mean), against 0.8; and when, in the run C, the base first leaves its place by 5 cm"""
    from model import Robot
    r = Robot(DEV)
    d = torch.load(HERE / 'cache/chosen.pt', map_location=DEV, weights_only=False)
    T = d['last'].float() * H
    t = (torch.arange(5, int(float(T.max()) * 100) + 2, 2, device=DEV) * .01)[None].expand(len(T), -1)
    on = t < T[:, None] - .05
    t = torch.minimum(t, T[:, None] - .05)
    z, m, _, a = carried(r, d['x'], d['last'], t)
    p, v, w = at(d['x'], d['last'], t)
    e = .04
    _, v1, _ = at(d['x'], d['last'], (t - e).clamp_min(0))
    _, v2, _ = at(d['x'], d['last'], t + e)
    N, S = t.shape
    y = p.reshape(-1, 10)
    s = y[:, 3:5].clamp(0, .252)
    W = r.stand(0 * y[:, :3], s)
    L = r.link_poses(y[:, 5:], s)
    if not hasattr(r, 'inertial'):
        r.centre_of_mass(y[:1, 5:], s[:1])
    ms = torch.tensor([q[0] for q in r.inertial.values()], device=DEV)
    c = torch.stack([(W[:, :3, :3] @ (L[l][:, :3, :3] @ q[1] + L[l][:, :3, 3])[..., None])[..., 0] + W[:, :3, 3] for l, q in r.inertial.items()], 1)
    M, com = float(ms.sum()), (c * ms[None, :, None]).sum(1) / ms.sum()
    Iz = (ms[None] * (c[..., :2] - com[:, None, :2]).square().sum(-1)).sum(1).view(N, S)
    com = com.view(N, S, 3)
    cw = ((W[:, :3, :3] @ r.caster.to(W)[:, None])[..., 0] + W[:, :3, 3])[:, 0].view(N, S)
    h = float(r.axle0[0, 1])
    F = M * (9.81 + a[..., 2])
    front = (F * (z[..., 0] - cw) / (-cw)).clamp_min(1.)                      # carried by the axle, the rest by the caster
    share = ((h + z[..., 1] / ((z[..., 0] - cw) / (-cw)).clamp_min(.05)) / (2 * h)).clamp(0, 1)       # of the left wheel
    co, si = torch.cos(p[..., 2]), torch.sin(p[..., 2])
    ax, ay = co * a[..., 0] + si * a[..., 1], -si * a[..., 0] + co * a[..., 1]
    dw = (v2[..., 2] - v1[..., 2]) / (2 * e)
    couple = (Iz * dw + M * (com[..., 0] * ay - com[..., 1] * ax)) / (2 * h)   # moment about the middle of the axle, made by the difference of the wheels
    fl, fr = M * ax / 2 - couple, M * ax / 2 + couple
    nl, nr = front * share, front * (1 - share)
    sl, sr = M * ay * share, M * ay * (1 - share)
    mean = lambda q: torch.nn.functional.avg_pool1d(torch.where(on, q, 0.)[:, None], 5, 1, 2)[:, 0]
    need = torch.maximum((mean(fl) ** 2 + mean(sl) ** 2).sqrt() / mean(nl).clamp_min(5.), (mean(fr) ** 2 + mean(sr) ** 2).sqrt() / mean(nr).clamp_min(5.)) * on
    big = need.amax(1)
    first = lambda q, lim: torch.where((q > lim).any(1), (q > lim).float().argmax(1) * .02 + .05, 99.)
    q5 = lambda x: [round(float(b), 3) for b in x.float().quantile(torch.tensor([0., .25, .5, .75, 1.], device=x.device))]
    out = dict(note=grip.__doc__, available=.8, largest_needed_friction=q5(big), motions_that_need_more_than=dict((str(k), int((big > k).sum())) for k in (.4, .6, .8, 1., 1.5)), share_of_the_time_above_08=q5((need > .8).float().sum(1) / on.sum(1)), by_side={k: int(((big > .8) & (d['side'] == j)).sum()) for j, k in enumerate(SIDES)}, load_of_the_axle_least_N=q5(torch.where(on, front, 999.).amin(1)))
    f = HERE / 'cache/track_soft.pt'
    if f.exists():
        X = torch.load(f, map_location=DEV, weights_only=False)
        eb = (X['base'][..., :2] - X['ref'][..., :2]).norm(dim=-1)
        off = torch.where((eb > .05).any(1), (eb > .05).float().argmax(1) * .01, 99.)
        n8 = first(need, .8)
        never = off > T
        out['run C'] = dict(base_never_off_by_5_cm=int(never.sum()), of_these_need_over_08=int((big > .8)[never].sum()), off=int((~never).sum()), of_these_need_over_08_before_or_within_03_s=int((n8 <= off + .3)[~never].sum()), median_time_from_need_to_off_s=round(float((off - n8)[(~never) & (n8 < 90)].median()), 2), largest_need_of_those_never_off=q5(big[never]), of_those_off=q5(big[~never]))
        torch.save(dict(need=big.cpu(), first=n8.cpu(), off=off.cpu()), HERE / 'cache/grip.pt')
    json.dump(out, open(HERE / 'results/grip.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


def slower():
    """The same paths, the whole motion s times slower: how many of the 64 then ask for no more than the ground gives (friction 0.8 at each wheel) and stay on their supports (both 0.1 s mean)? -> results/slower.json"""
    global H
    import contextlib
    import io
    out, was, f = {}, H, HERE / 'results/grip.json'
    keep, k2 = f.read_text(), (HERE / 'cache/grip.pt').read_bytes()
    for s in (1., 1.25, 1.5, 2., 2.5):
        H = was * s
        with contextlib.redirect_stdout(io.StringIO()):
            grip()
        a = json.load(open(f))
        need = torch.load(HERE / 'cache/grip.pt', weights_only=False)['need']
        from model import Robot
        d = torch.load(HERE / 'cache/chosen.pt', map_location=DEV, weights_only=False)
        T = d['last'].float() * H
        t = (torch.arange(5, int(1600 * s), 2, device=DEV) * .01)[None].expand(len(T), -1)
        on = t < T[:, None] - .05
        _, m, _, _ = carried(Robot(DEV), d['x'], d['last'], torch.minimum(t, T[:, None] - .05))
        tip = (torch.where(on, torch.nn.functional.avg_pool1d(m[:, None], 5, 1, 2)[:, 0], 9.).amin(1) < 0).cpu()
        ok = (need <= .8) & ~tip
        out[f'{s} times slower'] = dict(friction_enough=int((need <= .8).sum()), stays_on_its_supports=int((~tip).sum()), both=int(ok.sum()), both_by_side={q: int((ok & (d['side'].cpu() == j)).sum()) for j, q in enumerate(SIDES)}, needed_friction_median=round(float(need.median()), 2))
        print(s, out[f'{s} times slower'], flush=True)
    H = was
    f.write_text(keep), (HERE / 'cache/grip.pt').write_bytes(k2)
    json.dump(dict(note=slower.__doc__, motions=64, **out), open(HERE / 'results/slower.json', 'w'), indent=1)


if __name__ == '__main__':
    globals()[sys.argv[1]]()
