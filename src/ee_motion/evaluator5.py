"""Evaluator of a planned motion of the TCP: what will happen if it is run? Inputs are the plan and the scene, nothing measured while running (rules: knowledge/tasks/ee_learning_design.md, 9).

  python evaluator5.py data    -> data/motions_v2.pt (float32, from the recordings, not in git), results/evaluator_data.json
  python evaluator5.py fit     -> cache/evaluator_E1.pt, cache/evaluator_E2.pt (5 nets each: folds by start), results/evaluator_cv.json
  python evaluator5.py curve   -> results/evaluator_curve.json: less data

Outputs: probabilities of success, strict success, whole-body motion exists, no stop (TCP >= 0.2 m/s around the grasp, no turning back), contact by part, and of all together (good; good_base: base >= 0.1 m/s too), each with a head of its own;
speeds: at the hold, slowest around the grasp, slowest of the base in the grasp (of the whole-body motion that was found)."""
import hashlib
import json
import math
import sys
import time

import torch
from torch import nn

from pose import HERE

DEV, D, S, DT = 'cuda:0', math.pi / 180, 360, .05
RHO = .03
BIN = ('success', 'strict', 'whole', 'flow', 'good', 'good_base', 'contact_base', 'contact_upper_arm', 'contact_elbow', 'contact_forearm', 'contact_gripper')
REG = ('v_hold', 'slowest', 'base_slowest')
OUT = BIN + REG
SCENE = ('centre', 'tyaw', 'half', 'top', 'obj', 'd', 'h', 'region', 'v_max')
five = lambda x: nn.functional.pad(x, (0, 5 - x.shape[-1]))
OLD = HERE.parent / 'ee_reachability/cache'


# ------------------------------------------------------------------ inputs
def describe(p, n, s, f1):
    """p [B, S, 5] poses every 0.05 s, n [B] number of them that count, s: scene [B]. -> x [B, F] (kind of numbers of rank5.features), q [B, C, S] along the time, mask [B, S], step of the planned grasp."""
    B, L = p.shape[:2]
    k, t = torch.arange(B, device=p.device), torch.arange(L, device=p.device)[None]
    on = t < n[:, None]
    p = torch.where(on[..., None], p, p[k, n - 1][:, None])
    g = torch.where(on, (p[..., :2] - s['obj'][:, None, :2]).norm(dim=-1), 99.).argmin(1)           # planned grasp: the plan is nearest to the object; not the beam, not the hold
    co, si = torch.cos(s['tyaw'])[:, None], torch.sin(s['tyaw'])[:, None]
    loc = lambda q: torch.stack((co * (q[..., 0] - s['centre'][:, None, 0]) + si * (q[..., 1] - s['centre'][:, None, 1]), -si * (q[..., 0] - s['centre'][:, None, 0]) + co * (q[..., 1] - s['centre'][:, None, 1])), -1)
    l, o, ex = loc(p), loc(s['obj'][:, None, :2])[:, 0], loc(s['region'][:, None])[:, 0]
    y = p[..., 3] - s['tyaw'][:, None]
    f = f1(l.reshape(-1, 2), y.reshape(-1), p[..., 2].reshape(-1), (2 * s['half']).repeat_interleave(L, 0), s['top'].repeat_interleave(L), p[..., 4].reshape(-1)).view(B, L)
    f = torch.where(on, f, 1.)
    lack = ((.1 - f) / .1).clamp_min(0).square()
    gap = s['half'] - o.abs()                                               # frame of the nearest edge of the object, x outwards
    a = torch.where(gap.argmin(1) == 0, torch.where(o[:, 0] > 0, 0., math.pi), torch.where(o[:, 1] > 0, math.pi / 2, -math.pi / 2))
    ca, sa = torch.cos(a)[:, None], torch.sin(a)[:, None]
    turn = lambda q: torch.stack((ca * q[..., 0] + sa * q[..., 1], -sa * q[..., 0] + ca * q[..., 1]), -1)
    r = turn(l - o[:, None])
    d = lambda x: torch.cat((torch.zeros_like(x[:, :1]), (x[:, 1:] - x[:, :-1]) / DT), 1)
    v = d(p)
    v[:, 0] = v[:, 1]
    vv = turn(loc(p + v) - l)                                               # level velocity in the same frame
    acc = d(torch.cat((vv, v[..., 2:3]), -1)) * on[..., None]
    acc[:, 1] = 0.
    sp = vv.norm(dim=-1)
    ya = y - a[:, None]
    fw, sd = vv[..., 0] * torch.cos(ya) + vv[..., 1] * torch.sin(ya), -vv[..., 0] * torch.sin(ya) + vv[..., 1] * torch.cos(ya)      # along the gripper, across
    m = on.float()
    tr = (t - g[:, None]) * DT
    out = (l.abs() - s['half'][:, None])
    swap = (gap.argmin(1) == 1)[:, None]
    out = torch.where(swap[..., None], out.flip(-1), out)                   # outside of the board: across its near edge, along it
    q = torch.stack((r[..., 0] / 2, r[..., 1] / 2, (r[..., 0] / .3).tanh(), (r[..., 1] / .3).tanh(), (p[..., 2] - s['top'][:, None]) / .3, torch.cos(ya), torch.sin(ya), p[..., 4] / (30 * D), vv[..., 0], vv[..., 1], fw, sd, v[..., 2] * 2, v[..., 3], v[..., 4] * 2,
                     acc[..., 0] / 3, acc[..., 1] / 3, acc[..., 2] / 2, f, lack, (out[..., 0] / .3).tanh(), (out[..., 1] / .3).tanh(), (tr / 4).clamp(-2, 2), torch.exp(-(tr / .5).square()), m), 1).clamp(-6, 6) * m[:, None]
    sec = [(tr < -.3), (tr >= -.3) & (tr <= .6), (tr > .6)]
    at = lambda z, dt: z[k, (g + round(dt / DT)).clamp_min(0).minimum(n - 1)]
    x = [10 * DT * (lack * m).sum(1), *[(lack * m * w).sum(1) for w in sec], *[torch.where(w & on, f, 1.).amin(1) for w in sec], torch.where(on, f, torch.nan).nanquantile(.1, 1), (f * m).sum(1) / n]
    x += [at(sp, w) for w in (-1, -.5, -.25, 0, .25, .5, 1.)] + [(sp * m).amax(1), (v[..., 3].abs() * m).amax(1), (v[..., 4].abs() * m).amax(1), n * DT, torch.where((tr > -.5) & (tr < .85) & on, sp, 9.).amin(1)]
    x += [acc.norm(dim=-1).amax(1), (acc.square().sum(-1)).sum(1) / n]
    for w in (-1., -.5, 0., .5, 1., 1.5):
        x += [at(r, w)[:, 0], at(r, w)[:, 1], at(torch.cos(ya), w), at(torch.sin(ya), w), at(p[..., 2], w) - s['top'], at(p[..., 4], w)]
    e = turn((ex - o)[:, None])[:, 0]
    x += [s['top'], s['half'][:, 0], s['half'][:, 1], gap.amin(1), s['d'], s['h'], s['v_max'], e[:, 0], e[:, 1], at(fw, 0), at(sd, 0)]
    return torch.stack([z.float() for z in x], 1), q, on, g


# ------------------------------------------------------------------ data
H_ = lambda tag, a: int(hashlib.md5(f'{tag}{int(a)}'.encode()).hexdigest()[:6], 16)      # parts of the starts, always the same


def rows(name, pref, ticks, s, group, lab, plan):
    """plan: made as a whole before it was run (N ..). Motions of policies end when they fail: cut ones get no labels."""
    n, k = len(ticks), torch.arange(S) * 5 + 4
    p = five(pref.float())[:, k[k < pref.shape[1]]]
    p = nn.functional.pad(p, (0, 0, 0, S - p.shape[1]))
    m = ((ticks - 5) // 5 + 1).clamp(2, S)
    far = (p[torch.arange(n), m - 1, :2] - s['region'][:n]).norm(dim=-1)
    cut = torch.zeros(n, dtype=torch.bool) if plan else far > .6
    Y = torch.stack([lab.get(q, torch.full((n,), torch.nan)).float() for q in OUT], 1)
    Y[cut] = torch.nan
    ok, fl, wh = lab['success'] > 0, lab['flow'] > 0, lab.get('whole', torch.full((n,), torch.nan))
    return dict(p=p, n=m, Y=Y, sure=~(ok & fl), group=group, plan=torch.full((n,), plan), name=[name] * n, cut=cut, **{q: s[q][:n].float() for q in SCENE}), dict(motions=n, cut=int(cut.sum()), cut_that_succeeded=int((cut & ok).sum()), whole_known=int((~wh.isnan()).sum()))


def data(more=(), file='motions_v2', report='evaluator_data'):
    """more: later sets of candidates (stage 1: T_N1 ..)."""
    import evaluate5 as E
    from analysis5 import GROUPS, NAMES
    out, man = [], {}
    for q in ('S1b', 'S3a', 'N1', 'N2', 'N1_8', 'N1_64', 'N1_256', 'N1r', 'N0', *more):
        c = torch.load(HERE / f'cache/cand_{q}.pt', weights_only=False)
        j = torch.load(HERE / f'cache/phys_{q}.pt', weights_only=False)['judged']
        n = len(c['ticks'])
        nan = lambda x, m: torch.where(m, x.float(), torch.nan)
        held = j['success'] | (j['v_hold'] > 0)
        lab = dict(success=j['success'], strict=j['held_after'], flow=(j['slowest'] >= .2) & (j['turn'] <= 90), v_hold=nan(j['v_hold'], j['v_hold'] > 0), slowest=nan(j['slowest'], held))
        if (HERE / f'cache/whole_{q}.pt').exists():
            fig = E.figures(q)[0]
            K = fig['ee'].numel()
            full = lambda x: torch.cat((x.reshape(-1).float(), torch.full((n - K,), torch.nan)))
            lab |= dict(whole=full(fig['whole']), good=full(fig['whole_flows_0.2']), good_base=full(fig['whole_base_0.2'].float() * 0 + ((fig['whole_flows_0.2'] > 0) & (fig['base_slowest'] >= .1)).float()), base_slowest=full(torch.where(fig['whole'] > 0, fig['base_slowest'], torch.nan)))
            for g, parts in GROUPS.items():
                lab[f'contact_{g}'] = full(torch.stack([fig[f'contact_{p}'] for p in parts]).amax(0))
        r, i = rows('candidates_' + q, c['motion']['pref'], c['ticks'], c['scene'], (2_000_000 if q[0] == 'T' else 1_000_000) + torch.arange(n) % c['starts'], lab, q[0] in 'NT')
        out.append(r), man.update({'candidates_' + q: i})
    for f in sorted([*OLD.glob('ahead_[VL]_*.pt'), *OLD.glob('paths15_S*.pt'), OLD / 'paths15_R3.pt']):
        name = f.stem.split('_', 1)[1]
        g = OLD / f'motion_{name}.pt'
        if 'film' in name or not g.exists():
            continue
        W, mo = torch.load(f, weights_only=False, map_location='cpu'), torch.load(g, weights_only=False, map_location='cpu')
        i, C, k = torch.as_tensor(W['lanes']), W['C2'], mo['stats']
        if len(i) < 100:
            continue
        ir, st, n = mo['motion']['ir'][i], mo['motion']['state'][i], mo['ticks'][i]
        b = torch.where(ir.any(1), ir.float().argmax(1), n - 1)[:, None]                             # only for the label of the base, as whole.measures
        h = torch.where((st == 2).any(1), (st == 2).float().argmax(1), n - 1)[:, None]
        y, F = C['fine'], C['fine'].shape[1]
        t = torch.arange(F)[None] * 2
        w = ((torch.arange(F)[None] <= (W['live'].sum(1) - 1)[:, None] * 5) & (t >= b - 30) & (t <= h + 30))[:, 1:]
        a = (y[:, 1:, 2] + y[:, :-1, 2]) / 2
        v = (torch.cos(a) * (y[:, 1:, 0] - y[:, :-1, 0]) + torch.sin(a) * (y[:, 1:, 1] - y[:, :-1, 1])) / .02
        base = torch.where((torch.where(w, v, 9.).amin(1) > 0) | (torch.where(w, v, -9.).amax(1) < 0), torch.where(w, v.abs(), 9.).amin(1), 0.)
        ok, held = k['true_success'][i] > 0, k['v_at_hold'][i] > 0
        flow = (torch.nan_to_num(k['v_min_grasp'][i], 0.) >= .2) & (torch.nan_to_num(k['turn_grasp'][i], 180.) <= 90)
        good = ok & flow & C['ok']
        lab = dict(success=ok, flow=flow, whole=C['ok'], good=good, good_base=good & (base >= .1), v_hold=torch.where(held, k['v_at_hold'][i], torch.nan), slowest=torch.where(held, k['v_min_grasp'][i], torch.nan), base_slowest=torch.where(C['ok'], base, torch.nan))
        for gr, parts in GROUPS.items():
            lab[f'contact_{gr}'] = (C['table'][:, [NAMES.index(p) for p in parts]] < 0).any(1)
        r, m = rows(name, mo['motion']['pref'][i], n, {q: v_[i] for q, v_ in mo['scene'].items()}, (0 if f.stem.startswith('paths15') else 100_000) + i, lab, False)
        out.append(r), man.update({name: m})
        del mo, W
    cat = {k: [x for o in out for x in o[k]] if k == 'name' else torch.cat([o[k] for o in out]) for k in out[0]}
    hsh = torch.tensor([int(hashlib.md5(str(int(g)).encode()).hexdigest()[:6], 16) / 16 ** 6 for g in cat['group']])      # the split of dataset5
    cat['split'] = torch.where(hsh < .7, 0, torch.where(hsh < .85, 1, 2))
    torch.save(cat, HERE / f'data/{file}.pt')
    known = {q: int((~cat['Y'][:, i].isnan()).sum()) for i, q in enumerate(OUT)}
    man = dict(motions=len(cat['n']), starts=int(cat['group'].unique().numel()), split=torch.bincount(cat['split']).tolist(), labels_known=known, share_or_mean={q: round(float(cat['Y'][:, i].nanmean()), 4) for i, q in enumerate(OUT)}, sets=man, about=__doc__)
    json.dump(man, open(HERE / f'results/{report}.json', 'w'), indent=1)
    print(json.dumps(man, indent=1))


# ------------------------------------------------------------------ nets
class E1(nn.Module):
    def __init__(self, F, C):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(F, 64), nn.SiLU(), nn.Dropout(.3), nn.Linear(64, 64), nn.SiLU(), nn.Dropout(.3), nn.Linear(64, len(OUT)))
        self.register_buffer('m', torch.zeros(F)), self.register_buffer('s', torch.ones(F))

    def norm(self, x):
        return ((x - self.m) / self.s).clamp(-4, 4)

    def forward(self, x, q, on, g):
        return self.net(self.norm(x))


class E2(E1):
    """Three strided convolutions along the time (0.4 s a step), mean, largest and the place of the grasp, beside the numbers of E1."""

    def __init__(self, F, C, w=48):
        super().__init__(F, C)
        c = lambda a, b, s: nn.Sequential(nn.Conv1d(a, b, 5, s, 2), nn.GroupNorm(6, b), nn.SiLU())
        self.conv = nn.Sequential(c(C, w, 2), c(w, w, 2), nn.Dropout1d(.2), c(w, w, 2), c(w, w, 1))
        self.x = nn.Sequential(nn.Linear(F, 48), nn.SiLU(), nn.Dropout(.3))
        self.net = nn.Sequential(nn.Linear(3 * w + 48, 96), nn.SiLU(), nn.Dropout(.3), nn.Linear(96, len(OUT)))

    def forward(self, x, q, on, g):
        z, m = self.conv(q), on[:, ::8].float()[:, None]
        k = torch.arange(len(x), device=x.device)
        return self.net(torch.cat(((z * m).sum(-1) / m.sum(-1).clamp_min(1), (z * m - 9 * (1 - m)).amax(-1), z[k, :, g // 8], self.x(self.norm(x))), 1))


NETS = dict(E1=E1, E2=E2)


def loss_of(o, Y, sure, w):
    """Missing labels do not count. `Not found` by the whole-body search is a noisy negative: P(found) = (1 - RHO) P(exists)."""
    L, n = 0., len(BIN)
    p, y = torch.sigmoid(o[:, :n].float()), Y[:, :n]
    noisy = torch.zeros_like(y, dtype=torch.bool)
    noisy[:, BIN.index('whole')] = True
    for q in ('good', 'good_base'):
        noisy[:, BIN.index(q)] = ~sure
    p = torch.where(noisy, (1 - RHO) * p, p).clamp(1e-5, 1 - 1e-5)
    k = ~y.isnan()
    b = nn.functional.binary_cross_entropy(p, torch.where(k, y, 0.), reduction='none') * k * w[:, None]
    c = torch.tensor([1., .5, 1., 1., 2., 1., *[.2] * 5], device=o.device)
    L = ((b.sum(0) / (k * w[:, None]).sum(0).clamp_min(1.)) * c).sum()
    y, k = Y[:, n:], ~Y[:, n:].isnan()
    r = nn.functional.smooth_l1_loss(o[:, n:] , torch.where(k, y, 0.) / .2, reduction='none') * k * w[:, None]
    return L + .3 * (r.sum(0) / (k * w[:, None]).sum(0).clamp_min(1.)).sum()


def train(kind, X, Q, on, g, Y, sure, w, tr, steps, seed, marks=()):
    torch.manual_seed(seed)
    net = NETS[kind](X.shape[1], Q.shape[1]).to(DEV)
    net.m.copy_(X[tr].mean(0)), net.s.copy_(X[tr].std(0).clamp_min(1e-4))
    opt = torch.optim.AdamW(net.parameters(), 1.5e-3, weight_decay=1e-1)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, steps, pct_start=.1)
    pr = w[tr] / w[tr].sum()
    gen = torch.Generator(device=DEV).manual_seed(seed)
    for _ in range(steps):
        i = tr[torch.multinomial(pr, 512, True, generator=gen)]             # the sets are drawn by weight, the loss is not weighted again
        x = X[i] + .1 * net.s * torch.randn_like(X[i])
        l = loss_of(net(x, Q[i] + .03 * torch.randn_like(Q[i]), on[i], g[i]), Y[i], sure[i], torch.ones(len(i), device=DEV))
        opt.zero_grad(), l.backward(), nn.utils.clip_grad_norm_(net.parameters(), 2.), opt.step(), sch.step()
    return net.eval()


def forward(net, X, Q, on, g, part=8192):
    with torch.no_grad():
        o = torch.cat([net(*(z[a:a + part] for z in (X, Q, on, g))) for a in range(0, len(X), part)]).float()
    return torch.cat((o[:, :len(BIN)], o[:, len(BIN):] * .2), 1)            # logits, m/s


def tensors(c, f1, part=2048):
    out = []
    for a in range(0, len(c['n']), part):
        i = slice(a, a + part)
        out.append(describe(c['p'][i].to(DEV), c['n'][i].to(DEV), {q: c[q][i].to(DEV) for q in SCENE}, f1))
    return [torch.cat(z) for z in zip(*out)]


def scores(o):
    """Logits -> the two ways to rank."""
    p = torch.sigmoid(o[:, :len(BIN)])
    at = lambda q: p[:, BIN.index(q)]
    return dict(joint=at('good'), product=at('success') * at('whole') * at('flow'), joint_base=at('good_base'))


def auc(s, y):
    y = y > 0
    r = torch.argsort(torch.argsort(s.double())).double()
    a, b = int(y.sum()), int((~y).sum())
    return float((r[y].sum() - a * (a - 1) / 2) / max(a * b, 1))


def logloss(p, y):
    p = p.clamp(1e-4, 1 - 1e-4)
    return float(-(y * p.log() + (1 - y) * (1 - p).log()).mean())


def ece(p, y, bins=10):
    """Expected error of the calibration, bins with equally many motions; table (mean probability, share that came true, number)."""
    t = [(float(p[i].mean()), float(y[i].mean()), len(i)) for i in p.argsort().chunk(bins)]
    return round(sum(abs(a - b) * n for a, b, n in t) / len(p), 4), [[round(a, 3), round(b, 3), n] for a, b, n in t]


def platt(l, y):
    """Logits -> a l + b fitted to y."""
    w = torch.tensor([1., 0.], requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=100)

    def f():
        opt.zero_grad()
        q = nn.functional.binary_cross_entropy_with_logits(w[0] * l + w[1], y)
        q.backward()
        return q
    opt.step(f)
    return [float(x) for x in w.detach()]


ci = lambda v: [round(float(v.float().mean()), 4), round(float(1.96 * v.float().std() / len(v) ** .5), 4)]


def fit():
    from reach5 import F1Pitch
    c, f1, t0 = torch.load(HERE / 'data/motions_v2.pt', weights_only=False), F1Pitch(), time.time()
    X, Q, on, g = tensors(c, f1)
    print('inputs', tuple(X.shape), tuple(Q.shape), round(time.time() - t0, 1), 's', flush=True)
    assert bool(torch.isfinite(X).all() & torch.isfinite(Q).all())
    Y, sure, name = c['Y'].to(DEV), c['sure'].to(DEV), c['name']
    is_n = c['plan']
    use = c['split'] != 2
    fold = torch.tensor([int(hashlib.md5(f'fold{int(a)}'.encode()).hexdigest()[:6], 16) % 5 for a in c['group']])
    w = torch.where(is_n, 1. / is_n[use].sum(), 1. / (~is_n)[use].sum()).to(DEV)                     # half of a batch from planned motions, half from the policies
    out = dict(note='OOF: every start judged by the net that has not seen it; test starts of dataset v1 in no net and not used for the choice', parameters={}, seconds={}, steps={}, oof={}, test_split={})
    pred, nets_ = {}, {}
    for kind in NETS:
        best = None
        for steps in (100, 250, 500, 800):
            t1, o, nets = time.time(), torch.full((len(X), len(OUT)), torch.nan, device=DEV), []
            for k in range(5):
                tr = (use & (fold != k)).nonzero()[:, 0].to(DEV)
                net = train(kind, X, Q, on, g, Y, sure, w, tr, steps, k)
                nets.append(net)
                h = (use & (fold == k)).nonzero()[:, 0].to(DEV)
                o[h] = forward(net, X[h], Q[h], on[h], g[h])
            m = (use & is_n).to(DEV) & ~Y[:, BIN.index('good')].isnan()
            ll = logloss((1 - RHO) * torch.sigmoid(o[m, BIN.index('good')]), Y[m, BIN.index('good')])
            print(kind, steps, 'steps', round(time.time() - t1), 's  log loss of `good` on held-out starts, planned motions', round(ll, 4), flush=True)
            out['steps'][f'{kind} {steps}'] = [round(ll, 4), round(time.time() - t1, 1)]
            if best is None or ll < best[0]:
                best = ll, steps, o, nets
        out['parameters'][kind] = sum(p.numel() for p in best[3][0].parameters())
        out['seconds'][kind], out['steps'][kind] = round(time.time() - t0), best[1]
        te = (c['split'] == 2).nonzero()[:, 0].to(DEV)
        o = best[2].clone()
        o[te] = torch.stack([forward(n, X[te], Q[te], on[te], g[te]) for n in best[3]]).mean(0)
        pred[kind], nets_[kind] = o.cpu(), best[3]
    Yc, res = c['Y'], {}
    quick = {q: torch.load(HERE / f'cache/cand_{q}.pt', weights_only=False)['quick']['score'].float() for q in ('N1', 'N2')}
    idx = {q: torch.tensor([i for i, a in enumerate(name) if a == 'candidates_' + q]) for q in ('N1', 'N2')}
    for part in ('oof', 'test_split'):
        for kind in ('E0', *NETS):
            r = {}
            for q in ('N1', 'N2'):
                i = idx[q].view(8, 128)
                st = (c['split'][i[0]] != 2) if part == 'oof' else (c['split'][i[0]] == 2)
                i = i[:, st]
                G, Gb = Yc[i, OUT.index('good')], Yc[i, OUT.index('good_base')]
                sc = dict(quick=-quick[q].view(8, 128)[:, st]) if kind == 'E0' else {a: v.view(i.shape) for a, v in scores(pred[kind][i.reshape(-1)]).items()}
                r[q] = dict(starts=int(st.sum()), oracle=ci(G.amax(0)), chance=ci(G.mean(0)), top1={a: ci(G.gather(0, v.argmax(0)[None])[0]) for a, v in sc.items()}, top1_base={a: ci(Gb.gather(0, v.argmax(0)[None])[0]) for a, v in sc.items()}, oracle_base=ci(Gb.amax(0)), auc_good={a: round(auc(v.reshape(-1), G.reshape(-1)), 4) for a, v in sc.items()})
                if kind != 'E0':
                    z = pred[kind][i.reshape(-1)]
                    r[q]['auc'] = {a: round(auc(z[:, b], Yc[i.reshape(-1), b]), 4) for b, a in enumerate(BIN) if Yc[i.reshape(-1), b].sum() > 5}
                    r[q]['log_loss'] = {a: round(logloss(sc[a].reshape(-1), G.reshape(-1)), 4) for a in ('joint', 'product')}
                    r[q]['mean_error'] = {a: round(float((z[:, len(BIN) + b] - Yc[i.reshape(-1), len(BIN) + b]).abs().nanmean()), 4) for b, a in enumerate(REG)}
            out[part][kind] = r
    # the choice, by the rule fixed before
    cand = {(k, a): (sum(out['oof'][k][q]['top1'][a][0] for q in ('N1', 'N2')) / 2, sum(out['oof'][k][q]['log_loss'][a] for q in ('N1', 'N2')) / 2) for k in NETS for a in ('joint', 'product')}
    top = max(v[0] for v in cand.values())
    pick = min((k for k, v in cand.items() if v[0] >= top - .02), key=lambda k: cand[k][1])
    out['choice'] = dict(rule='largest Top-1 on held-out starts (mean of N1, N2); within 2 points the smaller log loss', table={f'{k} {a}': [round(x, 4) for x in v] for (k, a), v in cand.items()}, chosen=list(pick))
    for kind in NETS:                                                       # calibration of the probabilities on the held-out starts, planned motions
        m = use & is_n
        cal = {}
        for q in ('success', 'strict', 'whole', 'flow', 'good', 'good_base'):
            b = BIN.index(q)
            z = m & ~Yc[:, b].isnan()
            cal[q] = platt(pred[kind][z, b], Yc[z, b])
        one = c['name']
        z = m & torch.tensor([a in ('candidates_N1', 'candidates_N2') for a in one])
        b = BIN.index('good')
        e0 = ece(torch.sigmoid(pred[kind][z, b]), Yc[z, b])
        e1 = ece(torch.sigmoid(cal['good'][0] * pred[kind][z, b] + cal['good'][1]), Yc[z, b])
        out.setdefault('calibration', {})[kind] = dict(before=e0, after=e1, platt=cal)
        torch.save(dict(kind=kind, F=X.shape[1], C=Q.shape[1], nets=[n.state_dict() for n in nets_[kind]], platt=cal, choice=list(pick), outputs=OUT), HERE / f'cache/evaluator_{kind}.pt')
    out['seconds_all'] = round(time.time() - t0)
    json.dump(out, open(HERE / 'results/evaluator_cv.json', 'w'), indent=1)
    print(json.dumps(out, indent=None))


class Evaluator:
    """Mean logits of the five nets; probabilities after the calibration."""

    def __init__(self, kind):
        d = torch.load(HERE / f'cache/evaluator_{kind}.pt', map_location=DEV, weights_only=False)
        self.cal, self.choice, self.nets = d['platt'], d['choice'], []
        for s in d['nets']:
            n = NETS[kind](d['F'], d['C']).to(DEV).eval()
            n.load_state_dict(s)
            self.nets.append(n)

    def __call__(self, *inputs):
        z = torch.stack([forward(n, *inputs) for n in self.nets])
        o = z.mean(0)
        a = {q: torch.sigmoid(self.cal[q][0] * o[:, i] + self.cal[q][1]) if q in self.cal else torch.sigmoid(o[:, i]) for i, q in enumerate(BIN)} | {q: o[:, len(BIN) + i] for i, q in enumerate(REG)}
        return dict(a, spread=torch.sigmoid(z[..., BIN.index('good')]).std(0), rank={k: v for k, v in scores(o).items()})


def curve():
    """What would help: more starts, more motions, or the motions of the policies? E1, two seeds, held-out starts -> results/evaluator_curve.json."""
    from reach5 import F1Pitch
    c=torch.load(HERE / 'data/motions_v2.pt',weights_only=False); X,Q,on,g=tensors(c,F1Pitch()); Y,sure=c['Y'].to(DEV),c['sure'].to(DEV)
    isn,use=c['plan'],c['split']!=2; H=lambda t,a:int(hashlib.md5(f'{t}{int(a)}'.encode()).hexdigest()[:6],16)
    fold=torch.tensor([H('fold',a)%5 for a in c['group']]); keep=torch.tensor([H('part',a)%100 for a in c['group']])
    b=BIN.index('good'); ev=(use&isn).to(DEV)&~Y[:,b].isnan(); out={}
    idx={q:torch.tensor([i for i,a in enumerate(c['name']) if a=='candidates_'+q]).view(8,128) for q in ('N1','N2')}
    even = torch.cat([torch.arange(v['motions']) // 128 % 2 == 0 for v in json.load(open(HERE / 'results/evaluator_data.json'))['sets'].values()])      # every second candidate of the same starts
    def run(tag,sel,kind='E1',steps=500,wn=.5):
        m=use&sel; w=torch.where(isn,wn/max(int((m&isn).sum()),1),(1-wn)/max(int((m&~isn).sum()),1)).to(DEV)
        r=[]
        for seed in range(2):
            o=torch.full((len(X),len(OUT)),torch.nan,device=DEV)
            for k in range(5):
                tr=(m&(fold!=k)).nonzero()[:,0].to(DEV); h=(use&(fold==k)).nonzero()[:,0].to(DEV)
                o[h]=forward(train(kind,X,Q,on,g,Y,sure,w,tr,steps,10*seed+k),X[h],Q[h],on[h],g[h])
            p=torch.sigmoid(o[:,b]).cpu(); t=[]
            for q in idx:
                i=idx[q]; i=i[:,use[i[0]]]; G=c['Y'][i,b]; t.append(float(G.gather(0,p[i].argmax(0)[None]).mean()))
            r.append((logloss(p[ev.cpu()],c['Y'][ev.cpu(),b]),auc(p[ev.cpu()],c['Y'][ev.cpu(),b]),sum(t)/2))
        v=[round(sum(z)/len(r),4) for z in zip(*r)]; out[tag]=dict(starts_with_planned_motions=int(c['group'][m&isn].unique().numel()*.8),motions=int(m.sum()*.8),log_loss=v[0],auc=v[1],top1=v[2]); print('CURVE',tag,out[tag],flush=True)
    for f in (25,50,75,100): run(f'E1, {f} % of the starts with planned motions, all motions of the policies',(~isn)|(keep<f))
    run('E1, planned motions only',isn,wn=1.); run('E1, half of the motions per start',even|~isn); run('E1, no pitched motions',torch.tensor(['N2' not in a for a in c['name']]))
    json.dump(out,open(HERE / 'results/evaluator_curve.json','w'),indent=1)


if __name__ == '__main__':
    dict(data=data, fit=fit, curve=curve)[sys.argv[1]]()
