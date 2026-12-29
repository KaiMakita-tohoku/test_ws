"""Stage 1b, last improvement of the evaluator (rules: knowledge/tasks/ee_learning_design.md, 13). Stored motions only: no physics, no whole-body search.

  python improve5.py data      -> data/motions_v3.pt (v2 and the motions of stage 1), data/times_v3.pt: contact by part and broken conditions every 0.4 s around the planned grasp, from the stored whole-body solutions; numbers of chain5.py
  python improve5.py compare   -> results/improve.json: E1 | + labels in time | + transitions | + both, the same for E2, five seeds, starts not seen by the net

The labels in time of a motion for which nothing was found come from the best ATTEMPT: where it broke, not where every motion must break. They count half and are only learned beside the rest, never used for a choice."""
import json
import sys
import time

import torch
from torch import nn

import evaluator5 as V
from evaluator5 import BIN, DEV, H_, OUT
from pose import HERE, matrix

OLD, D = V.OLD, V.D
EXTRA = ('T_N1', 'T_E0', 'T_E1', 'T_E2')
BINS, WHAT = 20, ('upper_arm', 'elbow', 'forearm', 'gripper', 'base', 'slip', 'speed_or_acceleration', 'gripper_pose')      # 0.4 s each, -4 .. 4 s from the planned grasp
CHAIN = dict(margin=.03, joint=.6, slip=0.)                                  # chosen once with chain5.look, on the old starts
SETS, SEEDS, STEPS = ('N1', 'N2', 'T_N1'), 5, (250, 500, 800)


def times(y, dist, live, pref, g, r, lim, pitched):
    """y [N, F, 10] whole-body motion and dist [N, F, 10 parts] at 0.02 s, live [N, K] knots, pref [N, T, 5] plan at 0.01 s, g [N] planned grasp [s] -> [N, BINS, WHAT]."""
    from analysis5 import GROUPS, NAMES
    from pose import angles, from_g
    N, F = y.shape[:2]
    y, dist = y.to(DEV), dist.to(DEV)
    on = torch.arange(F, device=DEV)[None] <= (live.to(DEV).sum(1) - 1)[:, None] * 5
    hit = [(dist[..., [NAMES.index(p) for p in v]] < 0).any(-1) for v in GROUPS.values()]
    d = torch.zeros_like(y)
    d[:, 1:] = (y[:, 1:] - y[:, :-1]) / .02
    h = y[..., 2].clone()
    h[:, 1:] = (y[:, 1:, 2] + y[:, :-1, 2]) / 2
    v, l = torch.cos(h) * d[..., 0] + torch.sin(h) * d[..., 1], torch.cos(h) * d[..., 1] - torch.sin(h) * d[..., 0]
    m = torch.stack((d[..., 5], d[..., 6], d[..., 7] + d[..., 8], d[..., 7] - d[..., 8], d[..., 9]), -1)
    sp = torch.stack((v.abs() / lim.vb, d[..., 2].abs() / lim.wb, d[..., 3:5].abs().amax(-1) / lim.vs, (m.abs() / lim.vq).amax(-1)), -1).amax(-1)
    x = y[:, ::5]                                                           # accelerations from the knots (0.1 s), as path.check
    j, tk = (x[:, 1:] - x[:, :-1]) / .1, (x[:, 1:, 2] + x[:, :-1, 2]) / 2
    vk = torch.cos(tk) * j[..., 0] + torch.sin(tk) * j[..., 1]
    mk = torch.stack((j[..., 5], j[..., 6], j[..., 7] + j[..., 8], j[..., 7] - j[..., 8], j[..., 9]), -1)
    e = lambda q: (q[:, 1:] - q[:, :-1]).abs() / .1
    ak = torch.stack((e(vk) / lim.ab, e(j[..., 2]) / lim.aw, e(j[..., 3:5]).amax(-1) / lim.as_, e(mk).amax(-1) / lim.aq), -1).amax(-1) * live.to(DEV)[:, 2:x.shape[1]]
    ac = torch.zeros(N, F, device=DEV)
    ac[:, 5:5 * (x.shape[1] - 1):5] = ak
    T = []
    for a in y.reshape(-1, 10).split(60_000):
        T.append(r.stand(a[:, :3], a[:, 3:5].clamp(0, .252)) @ r.arm(a[:, 5:]))
    T = torch.cat(T).view(N, F, 4, 4)
    q = pref.to(DEV)[:, (torch.arange(F, device=DEV) * 2).clamp_max(pref.shape[1] - 1)]
    _, p, ro = angles(from_g(T[..., :3, :3].reshape(-1, 3, 3)))
    off = torch.maximum((p.view(N, F) - q[..., 4]).abs(), ro.view(N, F).abs()) > 6 * D
    bad = off | ((T[..., :3, 3] - q[..., :3]).norm(dim=-1) > .01)
    X = torch.stack((*hit, l.abs() > .05, (sp > 1.02) | (ac > 1.10), bad), -1) & on[..., None]
    b = (((torch.arange(F, device=DEV)[None] * .02 - g.to(DEV)[:, None]) + 4.) / .4).floor().long()
    out = torch.full((N, BINS, len(WHAT)), torch.nan, device=DEV)
    for k in range(BINS):
        i = (b == k) & on
        some = i.any(1)
        out[some, k] = (X & i[..., None]).any(1)[some].float()
    return out.cpu()


def data():
    import evaluate5 as E
    import whole as B
    from chain5 import Chain
    from reach5 import F1Pitch
    from whole import P_
    V.data(EXTRA, 'motions_v3', 'improve_data')
    c, f1, t0 = torch.load(HERE / 'data/motions_v3.pt', weights_only=False), F1Pitch(), time.time()
    N = len(c['n'])
    s = {k: c[k].to(DEV) for k in V.SCENE}
    G, num, ser = [], [], []
    ch = Chain(**CHAIN)
    for i in torch.arange(N).split(1024):
        a = V.describe(c['p'][i].to(DEV), c['n'][i].to(DEV), {k: v[i.to(DEV)] for k, v in s.items()}, f1)
        o = ch(c['p'][i].to(DEV), c['n'][i].to(DEV), a[3], {k: v[i.to(DEV)] for k, v in s.items()})
        G.append(a[3].cpu()), num.append(o[0].cpu()), ser.append(nn.functional.pad(o[1], (0, V.S // 8 - o[1].shape[-1])).cpu())
    G = torch.cat(G)
    print('transitions of', N, 'motions', round(time.time() - t0), 's', flush=True)
    t = torch.full((N, BINS, len(WHAT)), torch.nan)
    sec, P = (G * .05 + .05), P_.Path(B.tables.Reach())
    first = {}
    for k, a in enumerate(c['name']):
        first.setdefault(a, k)
    for name, k0 in first.items():
        if name.startswith('candidates_'):
            q = name[11:]
            if not (HERE / f'cache/whole_{q}.pt').exists():
                continue
            W, (cc, pref, held, beam) = torch.load(HERE / f'cache/whole_{q}.pt', weights_only=False), E.load(q)
            level, a = not q.startswith('N2'), 0
            P5 = P if level else B.Path5(B.tables.Reach())
            for x, live in W['parts']:
                i = slice(a, a + len(x))
                M = B.Given(q, pref[i], cc['ticks'][i], held[i], beam[i], {k: v[i] for k, v in cc['scene'].items()}, tol=(5 * D, 5 * D))
                if level:
                    M.goal, M.fine = M.goal[..., :4], M.fine[..., :4]
                with torch.no_grad():
                    _, y, e = P5.check(x.to(DEV)[:, :M.live.shape[1]], M.live, M.fine, M.boxes(), torch.full((len(x),), .1, device=DEV))
                r = slice(k0 + a, k0 + a + len(x))
                t[r] = times(y, e['dist'], M.live, pref[i], sec[r], P.r, P, not level)
                a += len(x)
                torch.cuda.empty_cache()
        else:
            f = next(z for z in (OLD / f'ahead_{name}.pt', OLD / f'paths15_{name}.pt') if z.exists())
            W, mo = torch.load(f, weights_only=False, map_location='cpu'), torch.load(OLD / f'motion_{name}.pt', weights_only=False, map_location='cpu')
            i, C = torch.as_tensor(W['lanes']), W['C2']
            pref = V.five(mo['motion']['pref'][i])
            for a in torch.arange(len(i)).split(128):
                t[k0 + a] = times(C['fine'][a], C['dist'][a], W['live'][a], pref[a], sec[k0 + a], P.r, P, False)
            del mo, W
    t[c['cut']] = torch.nan
    wh = c['Y'][:, BIN.index('whole')]
    known = ~t.isnan().all(-1).all(-1)
    print('labels in time for', int(known.sum()), 'motions; share of the motions with the label somewhere, found:', {q: round(float((t[known & (wh > 0)][..., k].nan_to_num(0).amax(1) > 0).float().mean()), 3) for k, q in enumerate(WHAT)}, 'not found:', {q: round(float((t[known & (wh == 0)][..., k].nan_to_num(0).amax(1) > 0).float().mean()), 3) for k, q in enumerate(WHAT)}, round(time.time() - t0), 's')
    torch.save(dict(times=t, chain=torch.cat(num), series=torch.cat(ser), what=WHAT), HERE / 'data/times_v3.pt')


# ------------------------------------------------------------------ comparison
class WithTimes(nn.Module):
    """A net of evaluator5 with a second head on its last layer: labels in time. The head is not used for a choice."""

    def __init__(self, kind, F, C):
        super().__init__()
        self.net = V.NETS[kind](F, C)
        self.kind = kind
        last = self.net.net[-1]
        self.more, self.keep = nn.Linear(last.in_features, BINS * len(WHAT)), None
        last.register_forward_pre_hook(lambda _, a: setattr(self, 'keep', a[0]))

    def forward(self, x, q, on, g):
        o = self.net(x, q, on, g)
        self.times = self.more(self.keep).view(-1, BINS, len(WHAT))
        return o


class Data:
    def __init__(self):
        from reach5 import F1Pitch
        c, t = torch.load(HERE / 'data/motions_v3.pt', weights_only=False), torch.load(HERE / 'data/times_v3.pt', weights_only=False)
        self.c, f1 = c, F1Pitch()
        self.X, self.Q, self.on, self.g = V.tensors(c, f1)
        self.chain, self.T = t['chain'].to(DEV), t['times'].to(DEV)
        self.Q2 = torch.cat((self.Q, t['series'].to(DEV).repeat_interleave(8, -1)[..., :self.Q.shape[-1]] * self.on[:, None]), 1).clamp(-6, 6)
        self.X2 = torch.cat((self.X, self.chain), 1)
        self.Y, self.sure, self.plan = c['Y'].to(DEV), c['sure'].to(DEV), c['plan'].to(DEV)
        self.use = (c['split'] != 2) | (c['group'] >= 2_000_000)
        self.fold = torch.tensor([H_('fold', a) % 5 for a in c['group']])
        self.wt = torch.where(self.Y[:, BIN.index('whole')] > 0, 1., .5)
        self.idx = {}
        for q in SETS:
            i = torch.tensor([k for k, a in enumerate(c['name']) if a == 'candidates_' + q]).view(8, 128)
            self.idx[q] = i[:, self.use[i[0]]]

    def fit(self, kind, labels, trans, tr, steps, seed):
        torch.manual_seed(seed)
        X, Q = (self.X2, self.Q2) if trans else (self.X, self.Q)
        net = WithTimes(kind, X.shape[1], Q.shape[1]).to(DEV)
        net.net.m.copy_(X[tr].mean(0)), net.net.s.copy_(X[tr].std(0).clamp_min(1e-4))
        opt = torch.optim.AdamW(net.parameters(), 1.5e-3, weight_decay=1e-1)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, steps, pct_start=.1)
        p = self.plan[tr]
        w = torch.where(p, .5 / p.sum(), .5 / (~p).sum())
        gen = torch.Generator(device=DEV).manual_seed(seed)
        one = torch.ones(512, device=DEV)
        for _ in range(steps):
            i = tr[torch.multinomial(w, 512, True, generator=gen)]
            o = net(X[i] + .1 * net.net.s * torch.randn_like(X[i]), Q[i] + .03 * torch.randn_like(Q[i]) if kind == 'E2' else None, self.on[i], self.g[i])
            l = V.loss_of(o, self.Y[i], self.sure[i], one)
            if labels:
                y = self.T[i]
                k = ~y.isnan() * self.wt[i][:, None, None]
                b = nn.functional.binary_cross_entropy_with_logits(net.times, y.nan_to_num(0), reduction='none') * k
                l = l + .3 * (b.sum((0, 1)) / k.sum((0, 1)).clamp_min(1)).sum()
            opt.zero_grad(), l.backward(), nn.utils.clip_grad_norm_(net.parameters(), 2.), opt.step(), sch.step()
        return net.eval()

    def oof(self, kind, labels, trans, steps, seed):
        X, Q = (self.X2, self.Q2) if trans else (self.X, self.Q)
        o = torch.full((len(X), len(OUT)), torch.nan, device=DEV)
        for k in range(5):
            net = self.fit(kind, labels, trans, (self.use & (self.fold != k)).nonzero()[:, 0].to(DEV), steps, 100 * seed + k)
            h = (self.use & (self.fold == k)).nonzero()[:, 0].to(DEV)
            o[h] = V.forward(net, X[h], Q[h], self.on[h], self.g[h])
        return o.cpu()


def within_start(s, y):
    """Share of the pairs (good, bad) in the right order, per start [n], nan without a pair."""
    a = (y[:, None] > .5) & (y[None] < .5)
    d = s[:, None] - s[None]
    n = a.sum((0, 1))
    return torch.where(n > 0, (((d > 0) + .5 * (d == 0)) * a).sum((0, 1)) / n.clamp_min(1), torch.nan)


def compare():
    D_, t0 = Data(), time.time()
    Y, b = D_.c['Y'], BIN.index('good')
    ev = D_.use & D_.c['plan'] & ~Y[:, b].isnan()
    start = torch.cat([D_.c['group'][i[0]] for i in D_.idx.values()])       # N1 and N2 share their starts: one unit
    unit, inv = start.unique(return_inverse=True)
    per = lambda v: torch.zeros(len(unit)).index_add_(0, inv, v.nan_to_num(0)) / torch.zeros(len(unit)).index_add_(0, inv, (~v.isnan()).float()).clamp_min(1)
    out, S = dict(note=__doc__, starts=len(unit), motions=int(D_.use.sum()), chain=CHAIN, variants={}), {}
    for kind in ('E1', 'E2'):
        for name, lab, tra in (('', 0, 0), (' + labels in time', 1, 0), (' + transitions', 0, 1), (' + both', 1, 1)):
            ll = {}
            for steps in STEPS:
                o = D_.oof(kind, lab, tra, steps, 0)
                ll[steps] = V.logloss(torch.sigmoid(o[ev, b]), Y[ev, b])
            steps = min(ll, key=ll.get)
            O = torch.stack([D_.oof(kind, lab, tra, steps, 1 + k) for k in range(SEEDS)])
            r = dict(steps=steps, log_loss_by_steps={k: round(v, 4) for k, v in ll.items()}, sets={})
            top, base, wo = [], [], []
            for q, i in D_.idx.items():
                z, G = torch.sigmoid(O[:, i]), Y[i, b]
                f = lambda h, z=z: torch.stack([Y[i, BIN.index(h)].gather(0, x[..., b].argmax(0)[None])[0] for x in z]).mean(0)
                w = torch.stack([within_start(x[..., BIN.index('whole')], Y[i, BIN.index('whole')]) for x in z]).mean(0)
                top.append(f('good')), base.append(f('good_base')), wo.append(w)
                r['sets'][q] = dict(starts=i.shape[1], oracle=round(float(G.amax(0).mean()), 4), top1=V.ci(top[-1]), within_start_whole=round(float(w.nanmean()), 4), auc={h: round(sum(V.auc(x[..., BIN.index(h)].reshape(-1), Y[i, BIN.index(h)].reshape(-1)) for x in z) / SEEDS, 4) for h in ('success', 'whole', 'flow', 'good', 'good_base')}, log_loss=round(sum(V.logloss(x[..., b], G) for x in z) / SEEDS, 4))
            S[kind + name] = dict(top1=per(torch.cat(top)), base=per(torch.cat(base)), whole=torch.cat(wo))
            m = S[kind + name]
            r |= dict(top1=V.ci(m['top1']), top1_with_base=V.ci(m['base']), top1_by_seed=[round(float(torch.cat([Y[i, b].gather(0, O[k][i][..., b].argmax(0)[None])[0] for i in D_.idx.values()]).mean()), 4) for k in range(SEEDS)])
            for ref in {'E1', kind}:
                d = m['top1'] - S[ref]['top1']
                w = per(m['whole'] - S[ref]['whole'])
                se = float(d.std() / len(d) ** .5)
                r[f'against_{ref}'] = dict(top1=V.ci(d), top1_corrected_for_six=[round(float(d.mean()) - 2.64 * se, 4), round(float(d.mean()) + 2.64 * se, 4)], within_start_whole=V.ci(w), with_base=V.ci(m['base'] - S[ref]['base']))
            out['variants'][kind + name] = r
            print('IMPROVE', kind + name, json.dumps(r), round(time.time() - t0), 's', flush=True)
            if kind + name == 'E1':
                o_ref = O
            out.setdefault('kept', {})
    out.pop('kept')
    ok = {k: r['against_E1']['top1_corrected_for_six'][0] > 0 and r['against_E1']['within_start_whole'][0] > 0 for k, r in out['variants'].items() if k != 'E1'}
    out['clear_improvement'] = ok
    out['seconds'] = round(time.time() - t0)
    json.dump(out, open(HERE / 'results/improve.json', 'w'), indent=1)
    print('CLEAR', ok, out['seconds'], 's')


if __name__ == '__main__':
    dict(data=data, compare=compare)[sys.argv[1]]()
