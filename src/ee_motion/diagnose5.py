"""Why does the evaluator choose a wrong motion although a good one is there? Stored data only, nothing is simulated or searched; the evaluator of stage 1 and its criteria stay as they are.
All figures are for starts that the net has not seen (folds by start as in evaluator5.fit), three seeds.

  python diagnose5.py mix      share of the motions of the policies in a batch                                  -> results/diagnose_mix.json
  python diagnose5.py rank     losses that learn the order within a start                                       -> results/diagnose_rank.json
  python diagnose5.py cause    which prediction, which kind of failure, which inputs lie behind a wrong choice   -> results/diagnose_cause.json   (`cause` also for the 128 new starts once they are judged)
  python diagnose5.py new      the comparisons of mix and rank once more on the new starts, after their judgement -> results/diagnose_new.json"""
import json
import sys

import torch
from torch import nn

import evaluator5 as V
from evaluator5 import BIN, DEV, H_ as H, OUT
from pose import HERE

SEEDS, SETS = 3, ('N1', 'N2')
B = {q: BIN.index(q) for q in BIN}
FEATURES = ['F1 cost', 'F1 cost approach', 'F1 cost grasp', 'F1 cost leave', 'F1 least approach', 'F1 least grasp', 'F1 least leave', 'F1 10 % quantile', 'F1 mean', *[f'speed {w} s' for w in (-1, -.5, -.25, 0, .25, .5, 1)], 'largest speed', 'largest yaw rate', 'largest pitch rate', 'time', 'slowest planned',
            'largest acceleration', 'mean squared acceleration', *[f'{q} {w} s' for w in (-1, -.5, 0, .5, 1, 1.5) for q in ('out of the edge', 'along the edge', 'cos yaw to the edge', 'sin yaw to the edge', 'height', 'pitch')],
            'table top', 'table half x', 'table half y', 'depth of the object', 'object d', 'object h', 'speed limit', 'exit out', 'exit along', 'speed along the gripper', 'speed across the gripper']


class Data:
    def __init__(self):
        from reach5 import F1Pitch
        c = torch.load(HERE / 'data/motions_v2.pt', weights_only=False)
        self.c, (self.X, self.Q, self.on, self.g) = c, V.tensors(c, F1Pitch())
        self.Y, self.sure, self.plan, self.use = c['Y'].to(DEV), c['sure'].to(DEV), c['plan'], c['split'] != 2
        self.fold = torch.tensor([H('fold', a) % 5 for a in c['group']])
        self.idx = {}
        for q in SETS:
            i = torch.tensor([i for i, a in enumerate(c['name']) if a == 'candidates_' + q]).view(8, 128)
            self.idx[q] = i[:, self.use[i[0]]]

    def oof(self, fit):
        """fit(rows to learn from, seed) -> net. Logits of the held-out starts, mean over nothing: [seeds, N, OUT]."""
        o = torch.full((SEEDS, len(self.X), len(OUT)), torch.nan, device=DEV)
        for s in range(SEEDS):
            for k in range(5):
                net = fit((self.use & (self.fold != k)).nonzero()[:, 0].to(DEV), 10 * s + k)
                h = (self.use & (self.fold == k)).nonzero()[:, 0].to(DEV)
                o[s, h] = V.forward(net, self.X[h], self.Q[h], self.on[h], self.g[h])
        return o.cpu()

    def weights(self, tr, share):
        """Share of the policies in a batch."""
        p = self.plan.to(DEV)[tr]
        return torch.where(p, (1 - share) / p.sum().clamp_min(1), share / (~p).sum().clamp_min(1))


def within(s, y):
    """Share of the pairs (good, bad) of one start in the right order: s, y [K, n]."""
    a = (y[:, None] > .5) & (y[None] < .5)
    d = s[:, None] - s[None]
    return float((((d > 0) + .5 * (d == 0)) * a).sum() / a.sum().clamp_min(1))


def table(D, o):
    """Per seed, then the mean; top1 per start (mean over the seeds and the two sets) for paired differences."""
    r, st = {}, []
    Y = D.c['Y']
    for q, i in D.idx.items():
        G, z = Y[i, B['good']], torch.sigmoid(o[:, i])
        t = torch.stack([G.gather(0, z[s, ..., B['good']].argmax(0)[None])[0] for s in range(SEEDS)])
        st.append(t.mean(0))
        r[q] = dict(top1=round(float(t.mean()), 4), top1_by_seed=[round(float(x), 3) for x in t.mean(1)], oracle=round(float(G.amax(0).mean()), 4), within_start=round(sum(within(z[s, ..., B['good']], G) for s in range(SEEDS)) / SEEDS, 4), log_loss=round(sum(V.logloss(z[s, ..., B['good']], G) for s in range(SEEDS)) / SEEDS, 4),
                    auc={h: round(sum(V.auc(z[s, ..., B[h]].reshape(-1), Y[i, B[h]].reshape(-1)) for s in range(SEEDS)) / SEEDS, 4) for h in ('success', 'whole', 'flow', 'good')},
                    auc_within={h: round(sum(within(z[s, ..., B[h]], Y[i, B[h]]) for s in range(SEEDS)) / SEEDS, 4) for h in ('success', 'whole', 'flow')})
    r['mean_top1'] = round(float(torch.stack(st).mean()), 4)
    return r, torch.stack(st).mean(0)


def plain(D, share, steps=500, kind='E1'):
    def fit(tr, seed):
        w = torch.zeros(len(D.X), device=DEV)
        w[tr] = D.weights(tr, share)
        return V.train(kind, D.X, D.Q, D.on, D.g, D.Y, D.sure, w, tr[w[tr] > 0], steps, seed)
    return fit


def mix():
    D, out, S = Data(), dict(note=__doc__), {}
    for kind, steps in (('E1', 500), ('E2', 250)):
        for a in (0., .25, .5, .75, 1.):
            r, S[kind, a] = table(D, D.oof(plain(D, a, steps, kind)))
            out[f'{kind}, policies {a}'] = r | dict(top1_against_no_policies=V.ci(S[kind, a] - S[kind, 0.]))
            print('MIX', kind, a, json.dumps(out[f'{kind}, policies {a}']), flush=True)
    # how different are the two kinds of motions? (share of the planned motions outside of the middle 98 % of the policies, per input)
    p = D.plan & D.use
    lo, hi = D.X[(~D.plan & D.use).to(DEV)].quantile(torch.tensor([.01, .99], device=DEV), 0)
    f = ((D.X[p.to(DEV)] < lo) | (D.X[p.to(DEV)] > hi)).float().mean(0)
    out['planned_motions_outside_of_the_policies'] = {FEATURES[i]: round(float(f[i]), 3) for i in f.argsort(descending=True)[:12].tolist()}
    print(out['planned_motions_outside_of_the_policies'])
    json.dump(out, open(HERE / 'results/diagnose_mix.json', 'w'), indent=1)


def ranked(D, how, weight, share=.5, steps=500, starts=24):
    """E1 as before plus an order within a start, for the output `good` and planned motions only."""
    group, good = D.c['group'].to(DEV), D.Y[:, B['good']]
    names = torch.tensor([a[:13] == 'candidates_N2' for a in D.c['name']], device=DEV)
    key = group * 2 + names                                                 # one list: the motions of one start, level and pitched apart

    def fit(tr, seed):
        torch.manual_seed(seed)
        w = D.weights(tr, share)
        gen = torch.Generator(device=DEV).manual_seed(seed)
        m = tr[D.plan.to(DEV)[tr] & ~good[tr].isnan()]
        lists = [m[key[m] == k] for k in key[m].unique()]
        lists = [i for i in lists if 0 < float(good[i].mean()) < 1]          # only lists with both
        net = V.NETS['E1'](D.X.shape[1], D.Q.shape[1]).to(DEV)
        net.m.copy_(D.X[tr].mean(0)), net.s.copy_(D.X[tr].std(0).clamp_min(1e-4))
        opt = torch.optim.AdamW(net.parameters(), 1.5e-3, weight_decay=1e-1)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, steps, pct_start=.1)
        noise = lambda i: D.X[i] + .1 * net.s * torch.randn_like(D.X[i])
        L = max(len(i) for i in lists)
        pad = torch.stack([nn.functional.pad(i, (0, L - len(i)), value=-1) for i in lists])
        for _ in range(steps):
            i = tr[torch.multinomial(w, 512, True, generator=gen)]
            l = V.loss_of(net(noise(i), D.Q[i], D.on[i], D.g[i]), D.Y[i], D.sure[i], torch.ones(len(i), device=DEV))
            j = pad[torch.randint(len(pad), (starts,), generator=gen, device=DEV)]
            real = j >= 0
            k = j.clamp_min(0)
            z = net(noise(k.reshape(-1)), None, None, None)[:, B['good']].view(j.shape)
            y = good[k] * real
            if how == 'pair':                                               # every good one above every bad one
                a = (y[:, :, None] > .5) & (y[:, None] < .5) & real[:, :, None] & real[:, None]
                r = ((nn.functional.softplus(-(z[:, :, None] - z[:, None])) * a).sum((1, 2)) / a.sum((1, 2))).mean()
            else:                                                           # probability that the softmax of the list falls on a good one
                q = z.masked_fill(~real, -1e4)
                r = (torch.logsumexp(q, 1) - torch.logsumexp(q.masked_fill(y < .5, -1e4), 1)).mean()
            l = l + weight * r
            opt.zero_grad(), l.backward(), nn.utils.clip_grad_norm_(net.parameters(), 2.), opt.step(), sch.step()
        return net.eval()
    return fit


def rank():
    D, out, S, O = Data(), dict(note=__doc__), {}, {}
    todo = {'E1': plain(D, .5), 'E2': plain(D, .5, 250, 'E2'), **{f'E1 + {h} x {w}': ranked(D, h, w) for h in ('pair', 'list') for w in (1., 4.)}}
    for k, f in todo.items():
        O[k] = D.oof(f)
        out[k], S[k] = table(D, O[k])
        out[k]['top1_against_E1'] = V.ci(S[k] - S['E1'])
        print('ORDER', k, json.dumps(out[k]), flush=True)
    out['mean of E1 and E2'], S['m'] = table(D, (O['E1'] + O['E2']) / 2)
    out['mean of E1 and E2']['top1_against_E1'] = V.ci(S['m'] - S['E1'])
    print('ORDER mean', json.dumps(out['mean of E1 and E2']), flush=True)
    json.dump(out, open(HERE / 'results/diagnose_rank.json', 'w'), indent=1)


def explain(z, Y, X, W, name):
    """z logits [K, n, OUT], Y labels [K, n, OUT], X inputs [K, n, F], W: measures and conditions of the whole-body search [K * n]."""
    K, n = z.shape[:2]
    p, y = torch.sigmoid(z), Y
    G, T3 = y[..., B['good']], ('success', 'whole', 'flow')
    top = lambda s: float(G.gather(0, s.argmax(0)[None]).mean())
    P = {q: p[..., B[q]].clamp(1e-3, 1) for q in T3}
    prod = lambda true=(): torch.stack([(y[..., B[q]] * .998 + .001 if q in true else P[q]) for q in T3]).prod(0)
    o = dict(motions=K * n, starts=n, oracle=round(float(G.amax(0).mean()), 4), chance=round(float(G.mean()), 4), top1_direct=round(top(p[..., B['good']]), 4), top1_product=round(top(prod()), 4),
             top1_product_with_one_truth={q: round(top(prod((q,))), 4) for q in T3}, top1_product_with_two_truths={f'all but {q}': round(top(prod(tuple(a for a in T3 if a != q))), 4) for q in T3})
    i = p[..., B['good']].argmax(0)[None]
    at = lambda v: v.gather(0, i)[0]
    miss = (G.amax(0) > 0) & (at(G) == 0)
    bad = {q: at(y[..., B[q]])[miss] == 0 for q in T3}
    o['wrong_choices_although_a_good_one_is_there'] = int(miss.sum())
    o['broken_in_them'] = {q: int(v.sum()) for q, v in bad.items()}
    o['only_this_broken'] = {q: int((v & ~torch.stack([bad[a] for a in T3 if a != q]).any(0)).sum()) for q, v in bad.items()}
    o['all_bad_candidates_only_this_broken'] = {q: round(float(((y[..., B[q]] == 0) & (torch.stack([y[..., B[a]] for a in T3 if a != q]) > 0).all(0))[G == 0].float().mean()), 3) for q in T3}
    # pairs of one start
    s = p[..., B['good']]
    a = (G[:, None] > .5) & (G[None] < .5)
    rev = a & (s[:, None] <= s[None])
    o['pairs'], o['pairs_reversed'] = int(a.sum()), round(float(rev.sum() / a.sum()), 4)
    kind = {q: (y[..., B[q]] == 0) & (torch.stack([y[..., B[r]] for r in T3 if r != q]) > 0).all(0) for q in T3}
    kind['more than one'] = (G == 0) & ~torch.stack(list(kind.values())).any(0)
    o['reversed_by_what_the_bad_one_broke'] = {q: dict(pairs=int((a & v[None]).sum()), reversed=round(float((rev & v[None]).sum() / (a & v[None]).sum().clamp_min(1)), 3), share_of_all_reversed=round(float((rev & v[None]).sum() / rev.sum()), 3)) for q, v in kind.items()}
    # near the limit?
    c, k, sl = W['measures']['clearance'].view(K, n), W['kinds'].float().view(K, n, -1), y[..., OUT.index('slowest')]
    only = kind['whole']
    near = only & (c > -.01)
    f = lambda v: round(float((rev & v[None]).sum() / (a & v[None]).sum().clamp_min(1)), 3)
    o['whole_body_failures'] = dict(single_condition_broken=round(float(((1 - k).sum(-1) == 1)[only].float().mean()), 3), touch_less_than_1_cm_or_not=round(float(near.sum() / only.sum()), 3), reversed_when_less_than_1_cm=f(near), reversed_when_more=f(only & (c <= -.01)), clearance_quantiles_m=[round(float(x), 3) for x in c[only].quantile(torch.tensor([.1, .5, .9]))])
    names = ('position', 'yaw', 'tilt', 'slip', 'speed', 'acceleration', 'table', 'itself', 'balance', 'limits')
    free = X[..., 0] < .05                                                  # F1 finds hardly anything along the whole plan
    share = lambda m: dict(motions=int(m.sum()), reversed=f(m), share_of_the_reversed_whole_body_pairs=round(float((rev & m[None]).sum() / (rev & only[None]).sum().clamp_min(1)), 3))
    o['whole_body_failures'] |= dict(F1_sees_nothing=share(only & free), F1_sees_something=share(only & ~free), by_condition={q: share(only & (k[..., b] == 0)) for b, q in enumerate(names) if ((k[..., b] == 0) & only).sum() > 9}, no_contact_at_all=share(only & (k[..., 6] == 1)))
    good_free = float(free[G > .5].float().mean())
    o['whole_body_failures']['F1_sees_nothing_among_the_good'] = round(good_free, 3)
    o['stopping_failures_slowest_between_015_and_02'] = round(float(((sl > .15) & (sl < .2))[kind['flow']].float().mean()), 3) if kind['flow'].any() else None
    ps, best = y[..., OUT.index('v_hold')], {}
    # inputs in which reversed pairs differ from pairs in the right order: bad minus good, in units of the spread within a start
    sd = (X - X.mean(0)).std((0, 1)).clamp_min(1e-4)
    d = (X[None] - X[:, None]) / sd                                          # [good, bad, n, F]: bad minus good
    r, w = d[rev].mean(0), d[a & ~rev].mean(0)
    j = (r - w).abs().argsort(descending=True)[:12].tolist()
    o['inputs_bad_minus_good'] = {FEATURES[b]: dict(reversed=round(float(r[b]), 2), right=round(float(w[b]), 2), all_pairs=round(float(d[a].mean(0)[b]), 2)) for b in j}
    # does the net know how hard a start is, but not which motion?
    o['auc_all'] = {q: round(V.auc(p[..., B[q]].reshape(-1), y[..., B[q]].reshape(-1)), 4) for q in (*T3, 'good')}
    o['auc_within_a_start'] = {q: round(within(p[..., B[q]], y[..., B[q]]), 4) for q in (*T3, 'good')}
    o['correlation_of_the_errors'] = {f'{q} {r_}': round(float(torch.corrcoef(torch.stack([(p[..., B[x]] - y[..., B[x]]).reshape(-1) for x in (q, r_)]))[0, 1]), 3) for q, r_ in (('success', 'whole'), ('success', 'flow'), ('whole', 'flow'))}
    print('CAUSE', name, json.dumps(o), flush=True)
    return o


def cause():
    import evaluate5 as E
    from reach5 import F1Pitch
    D, out = Data(), dict(note=__doc__)
    o = D.oof(plain(D, .5)).mean(0)
    for q, i in D.idx.items():
        W = E.figures(q)[2]
        lane = i - int(torch.tensor([k for k, a in enumerate(D.c['name']) if a == 'candidates_' + q][0]))
        W = dict(measures={'clearance': W['measures']['clearance'][lane.reshape(-1)]}, kinds=W['kinds'][lane.reshape(-1)])
        out[q] = explain(o[i], D.c['Y'][i], D.X.cpu()[i], W, q)
    if (HERE / 'cache/whole_T_N1.pt').exists() and (HERE / 'results/stage1.json').exists():
        import stage1 as T
        O, c = T.outcome('T_N1', torch.ones(128, dtype=torch.bool))
        some, F1 = c['some'], F1Pitch()
        z = T.planned(c, F1)
        l = torch.stack([V.forward(n, *z) for n in V.Evaluator('E1').nets]).mean(0).cpu()
        Y = torch.full((8, 128, len(OUT)), torch.nan)
        for q in ('success', 'strict', 'whole', 'flow', 'good', 'good_base', 'v_hold', 'slowest', 'base_slowest'):
            Y[..., OUT.index(q)] = O[q]
        W, lane = E.figures('T_N1')[2], torch.arange(1024).view(8, 128)[:, some].reshape(-1)
        out['new starts'] = explain(l.view(8, 128, -1)[:, some], Y[:, some], z[0].cpu().view(8, 128, -1)[:, some], dict(measures={'clearance': W['measures']['clearance'][lane]}, kinds=W['kinds'][lane]), 'new starts')
    json.dump(out, open(HERE / 'results/diagnose_cause.json', 'w'), indent=1)


def new():
    """The same comparisons on the 128 new starts, AFTER the judgement of stage 1: a check whether the findings on the old starts come again, no new choice. Mean logits of the five nets of the folds, three seeds."""
    import stage1 as T
    from reach5 import F1Pitch
    D, F1 = Data(), F1Pitch()
    O, c = T.outcome('T_N1', torch.ones(128, dtype=torch.bool))
    z, some = T.planned(c, F1), c['some']
    G = O['good'][:, some]
    zs, out, S, L = z, dict(note=new.__doc__, starts=int(some.sum()), oracle=V.ci(G.amax(0))), {}, {}

    def flow_from_plans(share=.5):                                          # as E1, but the answer about not stopping is learned from planned motions only
        Y = D.Y.clone()
        Y[~D.plan.to(DEV), B['flow']] = torch.nan

        def fit(tr, seed):
            w = torch.zeros(len(D.X), device=DEV)
            w[tr] = D.weights(tr, share)
            return V.train('E1', D.X, D.Q, D.on, D.g, Y, D.sure, w, tr, 500, seed)
        return fit
    todo = {**{f'{k}, policies {a}': plain(D, a, s, k) for k, s in (('E1', 500), ('E2', 250)) for a in (0., .5, .75)}, 'E1, not stopping from planned motions only': flow_from_plans(), 'E1 + pair x 1': ranked(D, 'pair', 1.), 'E1 + list x 1': ranked(D, 'list', 1.)}

    def show(k, l):
        p = torch.sigmoid(l)
        f = lambda s: G.gather(0, s.argmax(0)[None])[0]
        a = {n: torch.stack([f(v) for v in s]).mean(0) for n, s in dict(direct=p[..., B['good']], product=p[..., B['success']] * p[..., B['whole']] * p[..., B['flow']]).items()}
        S[k] = a['direct']
        out[k] = dict(top1={n: V.ci(v) for n, v in a.items()}, against_E1=V.ci(a['direct'] - S['E1, policies 0.5']) if 'E1, policies 0.5' in S else None, within_start=round(sum(within(x, G) for x in p[..., B['good']]) / SEEDS, 4),
                      auc={h: round(sum(V.auc(x.reshape(-1), O[h][:, some].reshape(-1)) for x in p[..., B[h]]) / SEEDS, 4) for h in ('success', 'whole', 'flow', 'good')})
        print('NEW', k, json.dumps(out[k]), flush=True)
    for k in sorted(todo, key=lambda k: k != 'E1, policies 0.5'):
        l = []
        for s in range(SEEDS):
            l.append(torch.stack([V.forward(todo[k]((D.use & (D.fold != q)).nonzero()[:, 0].to(DEV), 10 * s + q), *z) for q in range(5)]).mean(0))
        L[k] = torch.stack(l).cpu().view(SEEDS, 8, 128, -1)[:, :, some]
        show(k, L[k])
    show('mean of E1 and E2', (L['E1, policies 0.5'] + L['E2, policies 0.5']) / 2)
    json.dump(out, open(HERE / 'results/diagnose_new.json', 'w'), indent=1)


if __name__ == '__main__':
    dict(mix=mix, rank=rank, cause=cause, new=new)[sys.argv[1]]()
