"""A light continuous function P(grasp | point): logistic sum of straight-line pieces over physical lengths and times (space.features) and of some pairs of them. Convex fit, no network; about 600 table look-ups per point."""
import itertools

import torch

from .space import FEATURES, Space, features

ONE, TWO = 14, 7
_BIG = ('tip', 'at_beam', 'after', 'deep', 'beam_up', 'low', 'grab', 'forward', 'across', 'pitch', 'v', 'vz', 'd', 'slim', 'side_', 'clear')
PAIRS = tuple(itertools.combinations(_BIG, 2)) + (('mu_f', 'v'), ('mu_f', 'pitch'), ('mu_t', 'grab'), ('mu_t', 'v'), ('mu_t', 'pitch'), ('m', 'v'), ('close', 'v'), ('close', 'd'), ('delay', 'v'), ('h', 'pitch'), ('h', 'vz'), ('torque', 'v'), ('mu_f', 'deep'), ('mu_t', 'slim'))      # chosen on trials held out of the learning set of the pilot: 32 pairs 0.276, all of the main ones 0.227 (log loss)
DEV = 'cuda:0'


class Model:
    def __init__(self, conf, device=DEV):
        self.conf, self.sp, self.dev = conf, Space(conf), device
        self.pairs = [(FEATURES.index(a), FEATURES.index(b)) for a, b in PAIRS]

    def knots(self, F):
        q = lambda n: torch.stack([torch.quantile(F[:200_000, k].float(), torch.linspace(.002, .998, n, device=F.device)) for k in range(F.shape[1])])
        fix = lambda t: t + 1e-6 * torch.arange(t.shape[1], device=t.device)[None] * (1 + t.abs().amax(1, keepdim=True))
        self.k1, self.k2 = fix(q(ONE)), fix(q(TWO))

    @staticmethod
    def pieces(x, k):
        """x [n, f], k [f, K] -> lower knot [n, f], weight of the upper one."""
        i = (torch.searchsorted(k, x.T.contiguous(), right=True).T - 1).clamp(0, k.shape[1] - 2)
        a, b = k.gather(1, i.T).T, k.gather(1, i.T + 1).T
        return i, ((x - a) / (b - a)).clamp(0, 1)

    def terms(self, F):
        """Indices and weights of all look-ups [n, T]."""
        i, u = self.pieces(F, self.k1)
        f, o = F.shape[1], torch.arange(F.shape[1], device=F.device)[None] * ONE
        I, W = [o + i, o + i + 1], [1 - u, u]
        i, u = self.pieces(F, self.k2)
        base = f * ONE
        a, b = (torch.tensor([p[k] for p in self.pairs], device=F.device) for k in (0, 1))
        o = base + torch.arange(len(self.pairs), device=F.device)[None] * TWO * TWO
        for s in (0, 1):
            for t in (0, 1):
                I.append(o + (i[:, a] + s) * TWO + i[:, b] + t), W.append((u[:, a] if s else 1 - u[:, a]) * (u[:, b] if t else 1 - u[:, b]))
        return torch.cat(I, 1), torch.cat(W, 1)

    def fit(self, X, y, l2=2., steps=120, chunk=200_000):
        X, y = X.to(self.dev), y.to(self.dev).float()
        F = torch.cat([features(X[k:k + 50_000], self.sp) for k in range(0, len(X), 50_000)])
        self.knots(F[torch.randperm(len(F), device=F.device, generator=torch.Generator(device=F.device).manual_seed(0))])
        I, W = zip(*[(i.to(torch.int16), w.half()) for i, w in (self.terms(F[k:k + chunk]) for k in range(0, len(F), chunk))])      # 4 bytes for a look-up: 3 million trials are 7 GB
        del F
        n = len(FEATURES) * ONE + len(self.pairs) * TWO * TWO
        c = torch.zeros(n + 1, device=self.dev, requires_grad=True)
        opt = torch.optim.LBFGS([c], lr=1, max_iter=steps, history_size=20, line_search_fn='strong_wolfe')

        def loss():
            opt.zero_grad()
            tot = 0.
            for k in range(0, len(y), chunk):
                z = (c[I[k // chunk].long()] * W[k // chunk]).sum(1) + c[-1]
                l = torch.nn.functional.binary_cross_entropy_with_logits(z, y[k:k + chunk], reduction='sum') / len(y)
                l.backward()
                tot += float(l)
            r = l2 * c[:-1].square().sum() / len(y)
            r.backward()
            return torch.tensor(tot + float(r))
        opt.step(loss)
        self.c = c.detach()
        return self

    def __call__(self, X, chunk=50_000):
        """X [n, variables] as in the configuration -> success rate [n]"""
        out = []
        for k in range(0, len(X), chunk):                                    # small parts: `dip` walks along the whole way of every point
            I, W = self.terms(features(X[k:k + chunk].to(self.dev), self.sp))
            out.append(torch.sigmoid((self.c[I] * W).sum(1) + self.c[-1]))
        return torch.cat(out)

    def save(self, f):
        torch.save(dict(conf=self.conf, pairs=self.pairs, k1=self.k1.cpu(), k2=self.k2.cpu(), c=self.c.cpu()), f)

    @classmethod
    def read(cls, f, device=DEV):
        z = torch.load(f, map_location=device, weights_only=False)
        m = cls(z['conf'], device)
        m.k1, m.k2, m.c, m.pairs = z['k1'], z['k2'], z['c'], z['pairs']
        return m


def write_json(m, f):
    """All digits: knots may lie 1e-6 apart."""
    import json
    r = lambda t: [float(f'{float(v):.9g}') for v in t.flatten()]
    json.dump(dict(note='grasp function, read with explore.model.read_json; knots [features, n], coefficients', conf=m.conf, pairs=m.pairs, k1=r(m.k1), k2=r(m.k2), c=r(m.c)), open(f, 'w'))


def read_json(f, device='cpu'):
    """The function as kept in git (results/explore_pilot/function.json)."""
    import json
    z = json.load(open(f))
    m, n = Model(z['conf'], device), len(FEATURES)
    t = lambda k: torch.tensor(z[k], device=device)
    m.k1, m.k2, m.c, m.pairs = t('k1').view(n, -1), t('k2').view(n, -1), t('c'), [tuple(p) for p in z['pairs']]
    return m


def neighbours(U, V, k, chunk=2000, scale=None):
    """Distances and numbers of the k nearest rows of V for every row of U (unit space)."""
    U, V = (U * scale, V * scale) if scale is not None else (U, V)
    D_, I = zip(*[torch.cdist(U[a:a + chunk], V).topk(k, 1, largest=False) for a in range(0, len(U), chunk)])
    return torch.cat(D_), torch.cat(I)


def scores(p, y):
    """How good are the rates p for the outcomes y?"""
    p, y = p.float().cpu().clamp(1e-3, 1 - 1e-3), y.float().cpu()
    o = p.argsort()
    r = torch.empty(len(p))
    r[o] = torch.arange(1, len(p) + 1, dtype=torch.float32)
    a, b = float(y.sum()), float((1 - y).sum())
    auc = (float(r[y > 0].double().sum()) - a * (a + 1) / 2) / max(a * b, 1)
    bins = []
    for lo, hi in ((0, .02), (.02, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .8), (.8, .9), (.9, .95), (.95, 1.01)):
        w = (p >= lo) & (p < hi)
        if int(w.sum()) >= 20:
            bins.append([round(float(p[w].mean()), 3), round(float(y[w].mean()), 3), int(w.sum())])
    ece = sum(abs(q[0] - q[1]) * q[2] for q in bins) / max(sum(q[2] for q in bins), 1)
    w = p >= .9
    return dict(trials=len(y), success=round(float(y.mean()), 4), log_loss=round(float(-(y * p.log() + (1 - y) * (1 - p).log()).mean()), 4), log_loss_of_the_mean=round(float(-(y.mean() * y.mean().clamp_min(1e-6).log() + (1 - y.mean()) * (1 - y.mean()).clamp_min(1e-6).log())), 4), brier=round(float((p - y).square().mean()), 4), auc=round(auc, 4), calibration_error=round(ece, 4), said_and_found=bins,
                where_it_says_90=dict(trials=int(w.sum()), grasped=round(float(y[w].mean()), 4) if bool(w.any()) else None), share_of_the_grasps_found_there=round(float(y[w].sum() / y.sum().clamp_min(1)), 4))
