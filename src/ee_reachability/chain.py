"""F2: can the places of the base of neighbouring moments be joined? python chain.py    -> cache/chain.pt (features and scores of every solved motion)

Every 0.2 s while the TCP is within 1.1 m of the table: the shared poses (fast.py) are the states; cost of a state = how far it reaches into the table; cost of a step = sideways slip of the wheels, speed and turning beyond the limits,
joint speed beyond the limits. Two sums over ALL chains, exact by dynamic programming: cost = the cheapest chain; left = log of (sum over chains of exp(-cost) with the table / the same without the table): how much of the freedom to
join the moments the table leaves, 0 = all. The samples are coarse (the base moves in steps of its own spacing), so a motion is graded, not accepted.
Not contained: accelerations, motion between the moments, what happens far from the table."""
import time

import torch

from fast import DEV, Fast, into_table
from model import HERE

NAMES = dict(D3G='paths', D4='paths', E3='paths', R3='paths', B3='paths', Q='nine', G2='nine', R2='nine', R4='nine')
STEP, NEAR_TABLE = 2, 1.1


def load(name):
    return torch.load(HERE / f'cache/{NAMES[name]}_{name}.pt', weights_only=False, map_location='cpu')


def queries(D, lanes=None):
    """Moments of the motions that count: index of motion, index of moment (0.2 s), TCP in the frame of the table, ..."""
    G, live, t = D['goal'][:, ::STEP].to(DEV), D['live'][:, ::STEP].to(DEV), {k: v.to(DEV) for k, v in D['table'].items()}
    N, K = live.shape
    i = torch.arange(N, device=DEV).repeat_interleave(K)
    tab = {k: v[i] for k, v in t.items()}
    l, y = into_table(G[..., :2].reshape(-1, 2), G[..., 3].reshape(-1), tab)
    out = (l.abs() - tab['size'] / 2).clamp_min(0).norm(dim=-1).view(N, K)
    on = live & (out < NEAR_TABLE)
    # from the first to the last near moment without gaps
    T = torch.arange(K, device=DEV)[None]
    a, b = torch.where(on, T, K).amin(1, keepdim=True), torch.where(on, T, -1).amax(1, keepdim=True)
    on = live & (T >= a) & (T <= b)
    return G, on, l.view(N, K, 2), y.view(N, K), t


def step_cost(b0, b1, q0, q1, r, dt=.1 * STEP, w=(.10, .3, .5)):
    """b [.., S, 3] places of the base (x, y, heading), q [S, 5] -> [.., S, S]."""
    d = b1[:, None, :, :2] - b0[:, :, None, :2]
    dh = b1[:, None, :, 2] - b0[:, :, None, 2]
    dh = torch.atan2(torch.sin(dh), torch.cos(dh))
    h = b0[:, :, None, 2] + dh / 2
    f, l = torch.cos(h) * d[..., 0] + torch.sin(h) * d[..., 1], -torch.sin(h) * d[..., 0] + torch.cos(h) * d[..., 1]
    c = (l / w[0]).square() + ((f.abs() - r[1] * dt).clamp_min(0) / w[0]).square() + ((dh.abs() - r[2] * dt).clamp_min(0) / w[1]).square()
    j = (q1[:, None] - q0[:, :, None]).abs()
    j = torch.stack((j[..., 0], j[..., 1], j[..., 2], j[..., 3], j[..., 4]), -1)
    return c + (((j - r[0] * dt).clamp_min(0) / w[2]).square()).sum(-1) + .02 * j.square().sum(-1)


def chain(F, D, batch=12, w=(.10, .3, .5), hit=.01, cap=9.):
    """-> dict per motion: cost of the cheapest chain, share of free poses per moment, best clearance per moment, cost of the parts (prefix up to every moment)."""
    G, on, l, y, t = queries(D)
    N, K = on.shape
    s = F.R.r.set
    lim = (torch.tensor([25., 25., 20., 20., 12.5], device=DEV), s['base']['v_max'], s['base']['omega_max'])
    share, best = torch.full((N, K), 1., device=DEV), torch.full((N, K), .5, device=DEV)
    pre, alone = torch.zeros(N, K, device=DEV), torch.zeros(N, K, device=DEV)
    tot = torch.zeros(N, device=DEV)
    left = torch.zeros(N, K, device=DEV)
    order = on.sum(1).argsort()
    for a in range(0, N, batch):
        ix = order[a:a + batch]
        m, k = on[ix].nonzero(as_tuple=True)
        i = ix[m]
        if not len(i):
            continue
        b, d = F.ask(l[i, k], y[i, k], G[i, k, 2], t['size'][i], t['top'][i], t['thick'][i])
        share[i, k], best[i, k] = (d > F.margin).float().mean(1), d.amax(1)
        node = ((F.margin - d).clamp_min(0) / hit).clamp_max(cap)
        alone[i, k] = node.amin(1)
        # base and joints of every state at every moment, world frame turned to the table
        lib = [F.poses(int(z)) for z in b.unique()]
        pos = {int(z): n for n, z in enumerate(b.unique())}
        S = min(len(x[2]) for x in lib)
        B, Q = torch.stack([x[1][:S] for x in lib]), torch.stack([x[2][:S] for x in lib])
        h = torch.tensor([pos[int(z)] for z in b], device=DEV)
        c, sn = torch.cos(y[i, k])[:, None], torch.sin(y[i, k])[:, None]
        bb = B[h]
        base = torch.stack((c * bb[..., 0] - sn * bb[..., 1] + l[i, k, 0, None], sn * bb[..., 0] + c * bb[..., 1] + l[i, k, 1, None], bb[..., 2] + y[i, k, None]), -1)
        row = torch.full((len(ix), K), -1, dtype=torch.long, device=DEV)
        row[m, k] = torch.arange(len(m), device=DEV)
        V, A, Z = (torch.zeros(len(ix), S, device=DEV) for _ in range(3))      # cheapest; log of sums with and without the table
        for z in range(K):
            on1 = row[:, z] >= 0
            if not on1.any():
                continue
            g = on1.nonzero()[:, 0]
            r1 = row[g, z]
            if z and (row[g, z - 1] >= 0).any():
                p = (row[g, z - 1] >= 0).nonzero()[:, 0]
                r0 = row[g[p], z - 1]
                E = step_cost(base[r0], base[r1[p]], Q[h[r0]], Q[h[r1[p]]], lim, w=w)
                V[g[p]] = (V[g[p]][:, :, None] + E).amin(1)
                A[g[p]] = torch.logsumexp(A[g[p]][:, :, None] - E, 1)
                Z[g[p]] = torch.logsumexp(Z[g[p]][:, :, None] - E, 1)
            V[g] = V[g] + node[r1, :S]
            A[g] = A[g] - 3 * node[r1, :S]
            left[ix[g], z] = torch.logsumexp(A[g], 1) - torch.logsumexp(Z[g], 1)
            pre[ix[g], z] = V[g].amin(1)
            tot[ix[g]] = V[g].amin(1)
    return dict(cost=tot, left=left, last=torch.where(on, torch.arange(K, device=DEV)[None], 0).amax(1), share=share, best=best, alone=alone, prefix=pre, on=on, l=l, yaw=y, z=G[..., 2])


def main():
    import sys
    F, out = Fast(n=1024, cube=.035), {}
    f = HERE / 'cache/chain.pt'
    out = torch.load(f, weights_only=False) if f.exists() else {}
    for name in [a for a in sys.argv[1:]] or NAMES:
        t0, D = time.time(), load(name)
        c = chain(F, D)
        ok = D['C2']['ok'].to(DEV)
        auc = lambda x: float((x[ok][:, None] < x[~ok][None]).float().mean() + .5 * (x[ok][:, None] == x[~ok][None]).float().mean())
        on = c['on']
        end = c['left'][torch.arange(len(ok)), c['last']]
        print('CHAIN', name, len(ok), 'moments', int(on.sum()), 'AUC chain', round(auc(c['cost']), 3), 'left', round(auc(-end), 3), 'smallest share', round(auc(-torch.where(on, c['share'], 1.).amin(1)), 3), 'mean of log share', round(auc(-(torch.where(on, (c['share'] + 1e-3).log(), 0.)).sum(1)), 3), 'static cost', round(auc(c['alone'].sum(1)), 3), 'depth', round(auc(D['stats']['depth_max'].to(DEV)), 3), round(time.time() - t0), 's', flush=True)
        out[name] = {k: v.cpu() for k, v in c.items()}
        torch.save(out, f)


if __name__ == '__main__':
    main()
