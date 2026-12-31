"""The field in fine angles (rules: knowledge/tasks/ee_grasp_field.md, 9). Every trial has its own object, table, yaw and small error; angles are not cells but places of a smooth map.

  python -m ee_grasp_field.fine first            -> cache/fine_first.pt    2 deg lattice twice + random angles
  python -m ee_grasp_field.fine second           -> cache/fine_second.pt   0.5 deg places where the border lies or the estimate is uncertain
  python -m ee_grasp_field.fine fit              -> cache/fine_map.pt      1 deg map, bandwidths by cross-validation
  python -m ee_grasp_field.fine check            -> cache/fine_check.pt    angles, speeds, diameters that were never used, 64 trials each
  python -m ee_grasp_field.fine report           -> results/fine.json, figures/fine_*.png"""
import json
import math
import sys
import time

import torch

from . import HERE
from . import field as F
from . import sim as S
import gripper as G

DEV, D = S.DEV, math.pi / 180
GRIP, LANES = 'v040', 7840
DIAM, SPEED = F.DIAMETERS, F.SPEED
P0, P1, A0, A1 = -15., 30., -60., 60.


def aim_rate():
    """c [mm] of the aim c sin|al| for each diameter, from the trials of field.aim (linear between the tested distances)."""
    f = HERE / 'cache/fine_aim.json'
    if not f.exists():
        out, x = {}, torch.tensor(F.AIM)
        for d in DIAM:
            z, r = F.rate(f'aim_{GRIP}_{d}')
            m = r.mean(1).view(3, len(F.SLANT), 2, len(F.AIM)).mean((0, 2))
            best = []
            for c in range(0, 61):
                v = 0.
                for k, a in enumerate(F.SLANT):
                    s = min(c * math.sin(abs(a) * D), 40.)
                    i = min(int((x <= s).sum()) - 1, len(x) - 2)
                    u = float((s - x[i]) / (x[i + 1] - x[i]))
                    v += float(m[k, i] * (1 - u) + m[k, i + 1] * u) / len(F.SLANT)
                best.append(v)
            t = torch.tensor(best)
            near = (t >= t.max() - .01).nonzero()[:, 0].float()              # middle of the flat top
            out[str(d)] = [float(near.mean()), round(float(t.max()), 3)]
        json.dump(out, open(f, 'w'))
    return {int(k): v for k, v in json.load(open(f)).items()}


def aim_of(d, al):
    """mm to the left of the way; between and beyond the three diameters linear."""
    c = aim_rate()
    x, y = torch.tensor([float(k) for k in c], device=d.device), torch.tensor([v[0] for v in c.values()], device=d.device)
    i = (torch.searchsorted(x, d.contiguous()) - 1).clamp(0, len(x) - 2)
    return (y[i] + (y[i + 1] - y[i]) * (d - x[i]) / (x[i + 1] - x[i])) * torch.sin(al * D)


def trials(X, seed, name, log=True):
    """X [n, 4]: diameter, pitch, al, speed. One situation each. Sorted by speed and run in batches of one simulator; sizes of the objects belong to the lanes, so every lane keeps its diameter."""
    n, t0 = len(X), time.time()
    order = torch.argsort(X[:, 0] * 100 + X[:, 3], stable=True)
    k = math.ceil(n / LANES)
    # lanes by diameter: each lane gets up to k trials of its own diameter
    share = {float(d): int(math.ceil(int((X[:, 0] == d).sum()) / k)) for d in X[:, 0].unique()}
    N = sum(share.values())
    cfg = S.config(GRIP, N)
    s, q0 = S.situations(N, cfg, seed)
    s['d'] = torch.cat([torch.full((m,), d / 1000) for d, m in share.items()])
    b = S.backend(GRIP, cfg, {a: s[a] for a in ('half', 'thick', 'd', 'h', 'm')}, mu=q0['mu'])
    table = torch.full((k, N), -1, dtype=torch.long)
    at = 0
    for d, m in share.items():
        i = (X[:, 0] == d).nonzero()[:, 0]
        i = i[torch.argsort(X[i, 3], stable=True)]
        i = torch.cat((i, torch.full((k * m - len(i),), -1)))
        table[:, at:at + m] = i.view(k, m)
        at += m
    keep = ('success', 'why', 't_ir', 't_both', 't_hold', 'table', 'pushed')
    out = {a: torch.full((n,), torch.nan) for a in (*keep, 'h', 'm', 'mu', 'side')}
    for j in range(k):
        s2, q = S.situations(N, cfg, seed * 1000 + j + 1)                     # new places, yaws, errors; sizes stay
        for a in ('half', 'thick', 'd', 'h', 'm'):
            s2[a] = s[a]
        s2['obj'][:, 2] = s2['top'] + s2['h'] / 2
        # the place on the table was drawn for another board size: draw it again for this one
        s3 = situations_on(s2, seed * 1000 + j + 1)
        i = table[j]
        x = X[i.clamp_min(0)].to(DEV)
        z = {a: v.to(DEV) for a, v in s3.items()}
        room = (G.opening(G.TRAVEL) / 2 - z['d'] / 2).clamp_min(0)
        c = dict(th=x[:, 1] * D, al=x[:, 2] * D, v=x[:, 3], yaw=q['yaw'].to(DEV), up=q['up'].to(DEV), side=aim_of(1000 * z['d'], x[:, 2]) / 1000 + .25 * room * q['side_'].to(DEV))
        with torch.inference_mode():
            o, _ = S.passes(b, cfg, z, c)
        w = i >= 0
        for a in keep:
            out[a][i[w]] = o[a].float()[w]
        for a, v in (('h', s['h']), ('m', s['m']), ('mu', q0['mu']), ('side', c['side'].cpu())):
            out[a][i[w]] = v[w]
        if log:
            print('BATCH', j + 1, 'of', k, 'lanes', N, 'success', round(float(o['success'][w].mean()), 3), round(time.time() - t0), 's', flush=True)
        torch.save(dict(out, X=X, done=j + 1), HERE / f'cache/{name}.pt')
    assert bool(torch.isfinite(out['success']).all())
    print('DONE', name, n, 'trials', round(time.time() - t0), 's', flush=True)
    S.leave()


def situations_on(s, seed):
    """Object 3 .. 20 cm behind a random edge of the given boards."""
    n, g = len(s['d']), torch.Generator().manual_seed(seed + 500_000)
    u = lambda a, b, *k: a + (b - a) * torch.rand(n, *k, generator=g)
    i, ax, sg = torch.arange(n), (u(0., 1.) < .5).long(), torch.where(u(0., 1.) < .5, -1., 1.)
    dep = torch.maximum(u(.03, .20), s['d'] / 2 + .005)
    l = (s['half'] - .08).clamp_min(.03) * u(-1., 1., 2)
    l[i, ax] = sg * (s['half'][i, ax] - dep)
    c, z = torch.cos(s['tyaw']), torch.sin(s['tyaw'])
    s = dict(s)
    s['obj'] = torch.cat((s['centre'] + torch.stack((c * l[:, 0] - z * l[:, 1], z * l[:, 0] + c * l[:, 1]), 1), (s['top'] + s['h'] / 2)[:, None]), 1)
    s.pop('edge', None)
    return s


def first():
    g = torch.Generator().manual_seed(80)
    pit, al = torch.arange(P0, P1 + .1, 2.), torch.arange(A0, A1 + .1, 2.)
    pit = torch.cat((pit, torch.tensor([P1]))) if pit[-1] < P1 else pit
    X = []
    for d in DIAM:
        for v in SPEED:
            p, a = (x.flatten() for x in torch.meshgrid(pit, al, indexing='ij'))
            p, a = p.repeat(2), a.repeat(2)
            r = torch.rand(1000, 2, generator=g)
            X.append(torch.stack((torch.full((len(p) + 1000,), float(d)), torch.cat((p, P0 + (P1 - P0) * r[:, 0])), torch.cat((a, A0 + (A1 - A0) * r[:, 1])), torch.full((len(p) + 1000,), v)), 1))
    X = torch.cat(X)
    trials(X[torch.randperm(len(X), generator=g)], 81, 'fine_first')


# ------------------------------------------------------------------ estimate
def local(x, y, q, h, chunk=2000):
    """Local linear estimate at q [m, 2] from binary y at x [n, 2] (pitch, al); h [m, 2] or [2] bandwidths. -> p, standard error"""
    h = h.expand(len(q), 2) if h.dim() == 1 else h
    P, E = [], []
    for k in range(0, len(q), chunk):
        a, b = q[k:k + chunk], h[k:k + chunk]
        u = (x[None] - a[:, None]) / b[:, None]
        w = torch.exp(-.5 * u.square().sum(-1))
        Z = torch.cat((torch.ones_like(u[..., :1]), u), -1)
        A = torch.einsum('mn,mni,mnj->mij', w, Z, Z) + 1e-3 * torch.eye(3, device=x.device)
        L = torch.linalg.solve(A, torch.eye(3, device=x.device).expand(len(a), 3, 3))[:, 0]     # row that gives the value
        l = (L[:, None] * Z).sum(-1) * w
        p = (l * y[None]).sum(1).clamp(0, 1)
        P.append(p), E.append(((l.square() * (p[:, None] * (1 - p[:, None]) + 2e-3)).sum(1)).sqrt())
    return torch.cat(P), torch.cat(E)


HP, HA = (1.5, 2.5, 4., 6., 8.), (2., 3., 4.5, 7., 10.)


def bandwidths(x, y, folds=5):
    """Two pairs: wide for flat places, narrow for steep ones, and the slope at which they change; all by the log loss of trials left out."""
    g = torch.Generator().manual_seed(1)
    f = torch.randint(folds, (len(y),), generator=g).to(x.device)
    loss = lambda p, t: -(t * p.clamp(.01, .99).log() + (1 - t) * (1 - p.clamp(.01, .99)).log())
    pred = {}
    for a in HP:
        for b in HA:
            p = torch.zeros_like(y)
            for k in range(folds):
                m = f == k
                p[m] = local(x[~m], y[~m], x[m], torch.tensor([a, b], device=x.device))[0]
            pred[a, b] = p
    one = min(pred, key=lambda k: float(loss(pred[k], y).mean()))
    s = slope(x, y, x, one)
    best = (float(loss(pred[one], y).mean()), one, one, 9.)
    for n in pred:
        if n[0] <= one[0] and n[1] <= one[1]:
            for w in pred:
                if w[0] >= one[0] and w[1] >= one[1]:
                    for t in (.01, .02, .04):
                        l = float(loss(torch.where(s > t, pred[n], pred[w]), y).mean())
                        if l < best[0] - 1e-4:
                            best = (l, n, w, t)
    return dict(narrow=best[1], wide=best[2], slope=best[3], loss=best[0], loss_one_pair=float(loss(pred[one], y).mean()), one=one)


def slope(x, y, q, h):
    """Change of the estimate per degree at q."""
    h = torch.tensor(h, device=x.device)
    e = torch.tensor([[1., 0.], [0., 1.]], device=x.device)
    return torch.stack([(local(x, y, q + e[k], h)[0] - local(x, y, q - e[k], h)[0]).abs() / 2 for k in (0, 1)]).amax(0)


def estimate(x, y, q, b):
    s = slope(x, y, q, b['one'])
    h = torch.where((s > b['slope'])[:, None], torch.tensor(b['narrow'], device=x.device), torch.tensor(b['wide'], device=x.device))
    return (*local(x, y, q, h), s)


def data(*names):
    Z = [torch.load(HERE / f'cache/{n}.pt', weights_only=False) for n in names]
    return {k: torch.cat([z[k] for z in Z]) for k in Z[0] if torch.is_tensor(Z[0][k])}


def second():
    """Points on a 0.5 deg lattice, drawn with a weight: may 90 % lie there, is it steep, how uncertain is it?"""
    z, g, X = data('fine_first'), torch.Generator().manual_seed(82), []
    q = torch.stack(torch.meshgrid(torch.arange(P0, P1 + .1, .5), torch.arange(A0, A1 + .1, .5), indexing='ij'), -1).view(-1, 2)
    W = {}
    for d in DIAM:
        for v in SPEED:
            m = (z['X'][:, 0] == d) & (z['X'][:, 3] == v)
            x, y = z['X'][m][:, 1:3].to(DEV), z['success'][m].to(DEV)
            p, e, s = estimate(x, y, q.to(DEV), bandwidths(x, y))
            straddles = (p - 1.96 * e < .9) & (p + 1.96 * e > .9)
            W[d, v] = ((straddles | (s > .05)).float() * (e / .05).clamp(.3, 3.)).cpu()
    tot, n = sum(float(w.sum()) for w in W.values()), 40_000
    for (d, v), w in W.items():
        m = int(round(n * float(w.sum()) / tot))
        i = torch.multinomial(w, m, replacement=True, generator=g)
        X.append(torch.cat((torch.full((m, 1), float(d)), q[i], torch.full((m, 1), v)), 1))
        print('SECOND', d, v, 'trials', m, 'places in question', round(float((w > 0).float().mean()), 2), flush=True)
    X = torch.cat(X)
    trials(X[torch.randperm(len(X), generator=g)], 83, 'fine_second')


GP, GA = torch.arange(P0, P1 + .1, 1.), torch.arange(A0, A1 + .1, 1.)


def fit(names=('fine_first', 'fine_second'), save=True):
    z = data(*names)
    q = torch.stack(torch.meshgrid(GP, GA, indexing='ij'), -1).view(-1, 2).to(DEV)
    sh = (len(DIAM), len(SPEED), len(GP), len(GA))
    M, E, B = torch.zeros(sh), torch.zeros(sh), {}
    for i, d in enumerate(DIAM):
        for j, v in enumerate(SPEED):
            m = (z['X'][:, 0] == d) & (z['X'][:, 3] == v)
            x, y = z['X'][m][:, 1:3].to(DEV), z['success'][m].to(DEV)
            b = B[f'{d} mm, {v} m/s'] = bandwidths(x, y)
            p, e, _ = estimate(x, y, q, b)
            M[i, j], E[i, j] = p.view(sh[2:]).cpu(), e.view(sh[2:]).cpu()
    r = dict(p=M, error=E, bandwidths=B, axes=dict(diameter=DIAM, speed=SPEED, pitch=GP.tolist(), al=GA.tolist()), trials=len(z['success']), aim=aim_rate())
    if save:
        torch.save(r, HERE / 'cache/fine_map.pt')
    return r


def check():
    from .lookup import Fine
    f, g, X = Fine(), torch.Generator().manual_seed(84), []
    for part, (ds, vs) in enumerate(((DIAM, SPEED), ((30, 35, 40, 45, 50), (.6, .85, 1.1)))):
        n = 40_000
        r = torch.rand(n, 4, generator=g)
        d, v = torch.tensor(ds, dtype=torch.float32)[(r[:, 0] * len(ds)).long()], torch.tensor(vs)[(r[:, 1] * len(vs)).long()]
        if part:                                                             # never both from the table
            new = torch.tensor([35., 45.])[(r[:, 0] * 2).long()]
            half = torch.arange(n) % 2 == 0
            d = torch.where(half, new, d)
            v = torch.where(half & (r[:, 1] > .5), torch.tensor(SPEED)[(r[:, 1] * len(SPEED)).long()], v)
        p, a = P0 + (P1 - P0) * r[:, 2], A0 + (A1 - A0) * r[:, 3]
        off = ((p - P0) % 2 - 1).abs().sub(1).abs().gt(.2) & ((a - A0) % 2 - 1).abs().sub(1).abs().gt(.2)      # away from the lattice
        q = f(d, p, a, v)
        edge = (q > .3) & (q < .97) & off
        i = torch.cat((edge.nonzero()[:70, 0], off.nonzero()[-30:, 0]))
        X.append(torch.stack((d, p, a, v), 1)[i])
    X = torch.cat(X)
    trials(X.repeat_interleave(64, 0), 85, 'fine_check')


if __name__ == '__main__':
    if sys.argv[1] == 'report':
        from .fine_report import report
        report()
    elif sys.argv[1] == 'fit':
        r = fit()
        print('MAP from', r['trials'], json.dumps(r['bandwidths'], indent=0))
    else:
        globals()[sys.argv[1]]()
