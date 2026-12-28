"""python evaluator.py    F0 (depth), F1 (static), F2 (with joining over time) against the solved motions -> results/evaluator.json, cache/evaluator.pt (figure: figures.py flowing)

Label: one continuous whole-body motion was found (C2). Not found is a label of the search, not proof that there is none.
F0  largest depth of the EE (as in the rewards so far)
F1  smallest share of whole-body poses that fit, over the moments (every 0.2 s): `sampled` straight from 1,024 poses, `light` from a small network that learnt the shares at random places (maps.py) - it never saw a motion or a label
F2  what the table leaves of the ways to join the moments: `sampled` = chain.py, `light` = small network over time on the outputs of F1 light and the motion of the EE, trained on the labels
Every start (lane) is the same for all policies, so the folds are made of starts. Thresholds come from the training folds."""
import json
import math
import time

import torch
from torch import nn

from chain import NAMES, load, queries
from fast import DEV, canon
from model import HERE


class Light(nn.Module):
    """TCP at a table -> log share, largest clearance."""

    def __init__(self, m=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, m), nn.SiLU(), nn.Linear(m, m), nn.SiLU(), nn.Linear(m, m), nn.SiLU(), nn.Linear(m, 2))

    @staticmethod
    def features(l, yaw, z, size, top):
        a, s, y, w, c = canon(l, yaw, size)
        return torch.stack((a / .3, (c - a) / .6, (w / 2 - s) / .5, (w / 2 + s) / .5, torch.cos(y), torch.sin(y), torch.cos(2 * y), torch.sin(2 * y), (z - top - .1) / .1, (top - .775) / .07, a / .3 * torch.cos(y), a / .3 * torch.sin(y), (w / 2 - s).clamp(-.3, .4) * torch.sin(y) / .3, (w / 2 + s).clamp(-.3, .4) * torch.sin(y) / .3, w - 1, c - 1), 1)

    def forward(self, *q):
        return self.net(self.features(*q))


LOG = lambda s: torch.log(s + 2e-3)


def fit_light(steps=6000):
    d = torch.load(HERE / 'cache/maps.pt', weights_only=False)
    q, o = {k: v.to(DEV) for k, v in d['query'].items()}, {k: v.to(DEV) for k, v in d['C2'].items()}
    Q = (q['l'], q['yaw'], q['z'], q['size'], q['top'])
    X, Y = Light.features(*Q), torch.stack((LOG(o['share']), o['clear'].clamp(-.1, .2) / .05), 1)
    n = len(X) * 9 // 10
    torch.manual_seed(0)
    net = Light().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(n, (2048,), device=DEV)
        loss = nn.functional.smooth_l1_loss(net.net(X[i]), Y[i])
        opt.zero_grad(), loss.backward(), opt.step(), sch.step()
    with torch.no_grad():
        p = net.net(X[n:])
    e = (p - Y[n:])
    none = o['share'][n:] == 0
    info = dict(places=n, left_out=len(X) - n, correlation_log_share=round(float(torch.corrcoef(torch.stack((p[:, 0], Y[n:, 0])))[0, 1]), 3), mean_error_log_share=round(float(e[:, 0].abs().mean()), 3), auc_nothing_fits=round(auc(-p[:, 0], none), 3))
    return net.eval(), info


def auc(score, y):
    a, b = score[y], score[~y]
    if not len(a) or not len(b):
        return float('nan')
    r = torch.cat((a, b)).double().argsort().argsort().double()
    u = torch.cat((a, b)).unique(return_inverse=True)[1]
    r = torch.zeros(int(u.max()) + 1, device=a.device, dtype=torch.double).index_add_(0, u, r) / torch.bincount(u)      # ties
    r = r[u]
    return float((r[:len(a)].sum() - len(a) * (len(a) - 1) / 2) / (len(a) * len(b)))


class OverTime(nn.Module):
    def __init__(self, c, m=24):
        super().__init__()
        self.a = nn.Sequential(nn.Conv1d(c, m, 5, padding=2), nn.SiLU(), nn.Dropout(.2), nn.Conv1d(m, m, 5, padding=2), nn.SiLU())
        self.b = nn.Linear(2 * m + 1, 1)

    def forward(self, x, on, base):
        h = self.a(x.transpose(1, 2)) * on[:, None]
        mean = h.sum(2) / on.sum(1).clamp_min(1)[:, None]
        return self.b(torch.cat((h.masked_fill(~on[:, None], -9.).amax(2), mean, base[:, None]), 1))[:, 0]


def train_time(X, on, base, y, tr, epochs=60, seeds=3):
    ps = []
    for sd in range(seeds):
        torch.manual_seed(sd)
        net = OverTime(X.shape[2]).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=3e-2)
        ix = tr.nonzero()[:, 0]
        for _ in range(epochs):
            for i in ix[torch.randperm(len(ix), device=DEV)].split(128):
                loss = nn.functional.binary_cross_entropy_with_logits(net(X[i], on[i].float() > 0, base[i]), y[i].float())
                opt.zero_grad(), loss.backward(), opt.step()
        net.eval()
        with torch.no_grad():
            ps.append(net(X, on, base))
    return torch.stack(ps).mean(0), net


def cut(s, y):
    """Threshold with the best balanced accuracy."""
    c = s.unique()
    c = c[torch.linspace(0, len(c) - 1, min(400, len(c)), device=c.device).long()]
    t = s[None] >= c[:, None]
    return float(c[((t & y).sum(1) / y.sum() + (~t & ~y).sum(1) / (~y).sum()).argmax()])


def numbers(s, y, t):
    p = s >= t
    f = lambda a, b: round(float(a.sum() / b.sum().clamp_min(1)), 3)
    return dict(auc=round(auc(s, y), 3), precision=f(p & y, p), recall=f(p & y, y), said_possible_but_not_found=f(p & ~y, p), not_found_recognised=f(~p & ~y, ~y), accuracy=round(float((p == y).float().mean()), 3))


def main():
    out = {}
    t0 = time.time()
    net, out['F1_light'] = fit_light()
    print('LIGHT', out['F1_light'], round(time.time() - t0), 's', flush=True)
    ch = torch.load(HERE / 'cache/chain.pt', weights_only=False)
    A = {k: [] for k in ('y', 'lane', 'policy', 'side', 'top', 'area', 'F0', 'F1_sampled', 'F1_light', 'F2_sampled', 'X', 'on')}
    for p, name in enumerate(NAMES):
        D, c = load(name), {k: v.to(DEV) for k, v in ch[name].items()}
        G, on, l, yaw, t = queries(D)
        N, K = on.shape
        rep = lambda v: v[:, None].expand(N, K, *v.shape[1:]).reshape(N * K, *v.shape[1:])
        with torch.no_grad():
            Q = l.reshape(-1, 2), yaw.reshape(-1), G[..., 2].reshape(-1), rep(t['size']), rep(t['top'])
            h, f = net(*Q).view(N, K, 2), Light.features(*Q).view(N, K, -1)
        a = canon(*Q[:2], Q[3])[2].view(N, K) - yaw                         # turn of the table frame, for the velocity
        v = torch.zeros(N, K, 2, device=DEV)
        v[:, 1:] = (l[:, 1:] - l[:, :-1]) / .2
        v = torch.stack((torch.cos(a) * v[..., 0] - torch.sin(a) * v[..., 1], torch.sin(a) * v[..., 0] + torch.cos(a) * v[..., 1]), -1)
        dy = torch.zeros(N, K, device=DEV)
        dy[:, 1:] = torch.atan2(torch.sin(yaw[:, 1:] - yaw[:, :-1]), torch.cos(yaw[:, 1:] - yaw[:, :-1])) / .2
        X = torch.cat((h, f[..., :10], v, dy[..., None]), -1) * on[..., None]
        X = torch.nn.functional.pad(X, (0, 0, 0, 160 - K))
        s = D['stats']
        end = c['left'][torch.arange(N, device=DEV), c['last']]
        for k, v in dict(y=D['C2']['ok'], lane=torch.as_tensor(D['lanes']), policy=torch.full((N,), p), side=s['i_side'].abs() * 180 / math.pi, top=t['top'], area=t['size'].prod(1), F0=-s['depth_max'], F1_sampled=LOG(torch.where(c['on'], c['share'], 1.).amin(1)), F1_light=torch.where(on, h[..., 0], 9.).amin(1), F2_sampled=end, X=X, on=torch.nn.functional.pad(on, (0, 160 - K))).items():
            A[k].append(v.to(DEV))
    A = {k: torch.cat(v) for k, v in A.items()}
    y, n = A['y'], len(A['y'])
    print('motions', n, 'found', round(float(y.float().mean()), 3))
    F1 = A['F1_light']
    base = (F1 - F1.mean()) / F1.std()
    names = ('F0', 'F1_sampled', 'F1_light', 'F2_sampled', 'F2_light')

    def judge(tr, te, light=True):
        """Thresholds (and the network over time) from tr -> scores and yes / no on te."""
        s = {k: A[k] for k in names[:4]}
        if light:
            s['F2_light'], _ = train_time(A['X'], A['on'], base, y, tr)
        return {k: (v[te], v[te] >= cut(v[tr], y[tr])) for k, v in s.items()}
    fold = A['lane'] % 8
    S, P = {k: torch.zeros(n, device=DEV) for k in names}, {k: torch.zeros(n, dtype=torch.bool, device=DEV) for k in names}
    for k in range(8):
        te = fold == k
        for q, (s, p) in judge(~te, te).items():
            S[q][te], P[q][te] = s, p
    f = lambda a, b: round(float(a.sum() / b.sum().clamp_min(1)), 3)

    def row(q, m):
        s, p, z = S[q][m], P[q][m], y[m]
        a = (torch.stack([torch.tensor(auc(S[q][m & (fold == k)], y[m & (fold == k)])) for k in range(8)]))
        return dict(auc=round(auc(s, z), 3), auc_over_folds=[round(float(a.nanmean()), 3), round(float(a[~a.isnan()].std()), 3)], precision=f(p & z, p), recall=f(p & z, z), said_possible_but_not_found=f(p & ~z, p), not_found_recognised=f(~p & ~z, ~z), accuracy=round(float((p == z).float().mean()), 3))
    B3 = A['policy'] == list(NAMES).index('B3')
    every = torch.ones(n, dtype=torch.bool, device=DEV)
    out['cross_validation_by_start'] = {w: {q: row(q, m) for q in names} for w, m in dict(all=every, learned_policies=~B3, B3=B3).items()}
    # differences in AUC, bootstrap over starts
    g = torch.Generator().manual_seed(0)
    lanes = A['lane'].cpu()
    where = {int(a): (lanes == a).nonzero()[:, 0] for a in lanes.unique()}
    keys, d = list(where), {('F1_sampled', 'F0'): [], ('F1_light', 'F0'): [], ('F2_sampled', 'F1_sampled'): [], ('F2_light', 'F1_light'): []}
    for _ in range(300):
        i = torch.cat([where[keys[int(j)]] for j in torch.randint(len(keys), (len(keys),), generator=g)]).to(DEV)
        for a, b in d:
            d[a, b].append(auc(S[a][i], y[i]) - auc(S[b][i], y[i]))
    out['auc_differences_95'] = {f'{a} - {b}': [round(float(torch.tensor(v).quantile(q)), 3) for q in (.025, .5, .975)] for (a, b), v in d.items()}
    # other tables, other starts, other policies than in the training
    big, high, back = A['area'] > A['area'].median(), A['top'] > .80, A['side'] > 120
    out['trained_elsewhere'] = {}
    for w, te in dict(larger_tables=big, smaller_tables=~big, higher_tables=high, starts_behind=back, B3_unseen=B3, R3_R4_unseen=(A['policy'] == list(NAMES).index('R3')) | (A['policy'] == list(NAMES).index('R4'))).items():
        tr = ~te if 'unseen' not in w else ~te & (A['lane'] % 2 == 0)
        tt = te if 'unseen' not in w else te & (A['lane'] % 2 == 1)         # other starts too
        r = judge(tr, tt)
        out['trained_elsewhere'][w] = dict(n=int(tt.sum()), found=round(float(y[tt].float().mean()), 3), **{q: dict(auc=round(auc(s, y[tt]), 3), said_possible_but_not_found=f(p & ~y[tt], p), recall=f(p & y[tt], y[tt])) for q, (s, p) in r.items()})
    # time
    q = [v[:4096].to(DEV) for v in (torch.randn(4096, 2), torch.randn(4096), torch.rand(4096) + .7, torch.rand(4096, 2) + .5, torch.rand(4096) * .2 + .65)]
    with torch.no_grad():
        for _ in range(20):
            net(*q)
        torch.cuda.synchronize(); t1 = time.time()
        for _ in range(200):
            net(*q)
        torch.cuda.synchronize()
    out['time'] = dict(F1_light_microseconds_per_place=round((time.time() - t1) / 200 / 4096 * 1e6, 4), F1_light_ms_per_batch_of_4096=round((time.time() - t1) / 200 * 1000, 3))
    out['settings'] = dict(motions=n, starts=len(keys), folds=8, found=round(float(y.float().mean()), 3))
    torch.save(dict(light=net.state_dict(), scores={k: v.cpu() for k, v in S.items()}, y=y.cpu(), policy=A['policy'].cpu(), lane=A['lane'].cpu()), HERE / 'cache/evaluator.pt')
    json.dump(out, open(HERE / 'results/evaluator.json', 'w'), indent=1)
    for k, v in out.items():
        print(k)
        for a, b in (v.items() if isinstance(v, dict) else []):
            if isinstance(b, dict):
                print(' ', a)
                for c, e in b.items():
                    print('    ', c, e)
            else:
                print(' ', a, b)
    print(round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
