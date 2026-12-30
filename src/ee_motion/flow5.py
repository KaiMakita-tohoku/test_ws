"""Before a flow is trained (rules and limits: knowledge/tasks/ee_learning_design.md, 25). No physics.

  python flow5.py      -> results/actor/flow/check.json; exit code 3: do not train
  python flow5.py after -> after_check.json: looked at because the check of the shapes failed; changes no verdict
  python flow5.py apart -> after the training: apart.json and cand_{F49_apart,K49_narrow,K49_narrowE1,K49_narrowsplit}.pt (then candidates.py phys / solve). Is it the relation between the numbers of a motion, or only that they vary less? No training
  python flow5.py times -> latency.json: one start, nothing else on the GPU
  python flow5.py reaches -> reaches.json: does the whole body reach the learning? Saved motions only
  python flow5.py summary -> summary.json, figures/actor_flow.png"""
import copy
import json
import math
import sys

import torch

import actor5 as A
import evaluator5 as V
import main5 as M5
import split5 as S
from pose import HERE

DEV, OUT = A.DEV, HERE / 'results/actor/flow'
load = lambda u: torch.load(HERE / f'cache/split_batch_{u}.pt', map_location=DEV, weights_only=False)
seed = lambda i: torch.Generator(device=DEV).manual_seed(i)
three = lambda v: [[round(y, 4) for y in V.ci(v[:, h])] for h in range(3)]


def bent(F, by=.05):
    """A flow whose layers do something."""
    a = A.SplitActor(F, head='flow').to(DEV)
    with torch.no_grad():
        for i, p in enumerate(a.head.flow):
            p.add_(by * torch.randn(p.shape, device=DEV, generator=seed(50 + i)))
    return a


def start(o, k):
    """The first policy is the mixture: same draws from the same random numbers, same log pi, entropy; the numbers drawn for the first round of 22."""
    m, f, b = A.SplitActor(o.shape[1]).to(DEV), A.SplitActor(o.shape[1], head='flow').to(DEV), load(0)
    with torch.no_grad():
        (_, c, x), (_, c1, x1) = m.draw(o, seed(M5.SEEDS[0]), k), f.draw(o, seed(M5.SEEDS[0]), k)
        d, e = m.dist(o), f.dist(o)
        return dict(draws=float((x - x1).abs().max()), draws_of_the_first_round_of_22=float((x1 - b['x']).abs().max()), components_equal=bool(torch.equal(c, c1)), log_prob=float((m.head.log_prob(d, k, c, x) - f.head.log_prob(e, k, c, x)).abs().max()), entropy=max(float((p - q).abs().max()) for p, q in zip(m.head.entropies(d, k), f.head.entropies(e, k))), value=float((m.worth(o) - f.worth(o)).abs().max()))


def inverse_and_determinant(o, k):
    a = bent(o.shape[1])
    d = a.dist(o)
    with torch.no_grad():
        c, z = A.InKind.draw(a.head, d, k, seed(1))
        x, j = a.head.through(d, k, z)
        y, j1 = a.head.through(d, k, x, back=True)
        u = a.head.use[k]
        out = dict(moved=float((x - z).abs()[u].mean()), back=float((y - z).abs().max()), determinant_back=float((j - j1).abs().max()), unused_changed=float((x - z).abs()[~u].max()))
        w = torch.where(u, z, 3 * torch.randn_like(z))                       # other values in the unused numbers
        x1, j2 = a.head.through(d, k, w)
        out |= dict(used_depend_on_unused=float((x1 - x).abs()[u].max()), determinant_depends_on_unused=float((j2 - j).abs().max()))
        out |= dict(log_prob_depends_on_unused=float((a.head.log_prob(d, k, c, x) - a.head.log_prob(d, k, c, torch.where(u, x, w))).abs().max()))
    worst = 0.
    for i in torch.randperm(len(k), device=DEV, generator=seed(2))[:48].tolist():
        e = {q: v.detach() if q.startswith('flow') else v[i:i + 1].detach().double() for q, v in d.items()}
        e = {q: v.double() for q, v in e.items()}
        h = copy.deepcopy(a.head).double()
        h.use = a.head.use
        q = a.head.use[k[i]].nonzero()[:, 0]

        def g(v):
            z_ = z[i:i + 1].double().clone()
            z_[0, q] = v
            u_, K = a.head.use[k[i:i + 1]].double(), torch.nn.functional.one_hot(k[i:i + 1], A.KINDS).double()
            for l in range(h.LAYERS):
                s, t = h.layer(e, l, z_, u_, K)
                z_ = z_ * torch.exp(s) + t
            return z_[0, q]
        J = torch.autograd.functional.jacobian(g, z[i, q].double())
        worst = max(worst, abs(float(torch.linalg.slogdet(J)[1]) - float(j[i])))
    return out | dict(determinant_against_autograd=worst)


def old_policy_stays(o, k):
    """Ratio 1 before the update; the copy of the old policy does not follow the weights; entropy of numbers against a large sample of the policy itself."""
    a = bent(o.shape[1])
    with torch.no_grad():
        _, c, x = a.draw(o, seed(3), k)
        old = {q: v.clone() for q, v in a.dist(o).items()}
        l = a.head.log_prob(old, k, c, x)
        first = float(((a.head.log_prob(a.dist(o), k, c, x) - l).exp() - 1).abs().max())
        for p in a.motion_parameters():
            p.add_(.01 * torch.randn_like(p))
        kept, now = float((a.head.log_prob(old, k, c, x) - l).abs().max()), float((a.head.log_prob(a.dist(o), k, c, x) - l).abs().max())
        H = []
        for h in range(3):
            K = torch.full((200_000,), h, device=DEV)
            d = A.repeat({q: v if q.startswith('flow') else v[:1] for q, v in a.dist(o).items()}, len(K))
            _, y = 0, a.head.draw(d, K, seed(4))
            hc, hn = a.head.entropies(d, K)
            H.append(abs(float(-a.head.log_prob(d, K, *y).mean() - (hc + hn).mean())))
    return dict(ratio_before_the_update=first, old_changed_with_the_weights=kept, new_changed=now, entropy_against_samples=H)


def shapes_it_can_have(o, heads=('mixture', 'flow'), begin=None, steps=3000):
    """Maximum likelihood on motions made up here: half pass left, half right; grasp yaw bends with the via place (sine), speed with its square. Same steps for both. Log likelihood on new draws; then what each one draws."""
    n, dev = 4096, DEV
    k = torch.ones(n, dtype=torch.long, device=dev)
    A0, B0, C0, D0 = 1, 2, A.G0 + 3, A.G0 + 5                                # angle and distance of the via state, yaw and speed at the grasp

    def data(g):
        x = .3 * torch.randn(n, A.SIZE, device=dev, generator=g)
        side = torch.where(torch.rand(n, device=dev, generator=g) < .5, -1., 1.)
        u = 2 * torch.rand(n, device=dev, generator=g) - 1
        e = lambda s: s * torch.randn(n, device=dev, generator=g)
        x[:, A0], x[:, B0], x[:, C0], x[:, D0] = .5 * side + e(.08), u, .6 * torch.sin(3 * u) + e(.06), u * u - .5 + e(.06)
        return torch.zeros(n, dtype=torch.long, device=dev), x
    out = {}
    for head in heads:
        a, g = A.SplitActor(o.shape[1], head=head).to(dev), seed(6)
        if begin is not None:
            begin(a, A0)
        opt = torch.optim.Adam(a.motion_parameters(), 1e-3)
        q = lambda i: o[torch.randint(len(o), (n,), device=dev, generator=i)]

        def like(i):                                                         # the component is not given by the data: summed over all of them
            _, x = data(i)
            d = a.dist(q(i))
            return torch.logsumexp(torch.stack([a.head.log_prob(d, k, torch.full((n,), c, device=dev), x) for c in range(A.PARTS)]), 0)
        for _ in range(steps):
            opt.zero_grad(), (-like(g).mean()).backward(), opt.step()
        with torch.no_grad():
            t = [float(like(seed(100 + i)).mean()) for i in range(10)]
            x = torch.cat([a.head.draw(a.dist(q(seed(200 + i))), k, seed(300 + i))[1] for i in range(4)])
        u, m = x[:, B0], x[:, B0].abs() < 1
        out[head] = dict(log_likelihood=sum(t) / 10, left=float((x[:, A0] < -.25).float().mean()), right=float((x[:, A0] > .25).float().mean()), error_of_the_yaw=float((x[:, C0] - .6 * torch.sin(3 * u))[m].abs().mean()), error_of_the_speed=float((x[:, D0] - (u * u - .5))[m].abs().mean()), spread_of_the_place=float(u.std()))
    return out


def learns(o):
    """The PPO of 22 / 23, unchanged, on a made-up reward: a bent ridge, everywhere on it is equally good."""
    o = o[::A.GROUP]
    k, out = A.allotted(len(o)), {}
    for head in ('mixture', 'flow'):
        a, g, R = A.SplitActor(o.shape[1], head=head).to(DEV), seed(8), []
        opt, q, info = torch.optim.Adam(a.motion_parameters(), M5.SET['lr']), o.repeat_interleave(A.GROUP, 0), []
        for _ in range(150):
            with torch.no_grad():
                _, c, x = a.draw(q, g, k)
            y = x[:, A.G0 + 3] - .6 * torch.sin(3 * x[:, 2 * A.VIA + 2])
            r = torch.exp(-(y / .25).square()) * torch.exp(-(x[:, 2 * A.VIA + 2].abs() - 1).clamp_min(0) / .1) + .1 * torch.randn(len(k), device=DEV, generator=g)
            R.append([float(r[k == h].mean()) for h in range(3)])
            info.append(A.update_in_kind(a, opt, q, k, c, x, A.advantage_in_kind(r.view(-1, A.GROUP)).reshape(-1), clip=.2, kl_stop=.1, entropy=1e-3, entropy_choice=.02, gen=g)['kl'])
        u = x[:, 2 * A.VIA + 2]
        out[head] = dict(first=sum(R[0]) / 3, last=sum(sum(v) for v in R[-10:]) / 30, last_of_the_kinds=[sum(v[h] for v in R[-10:]) / 10 for h in range(3)], spread_of_the_place=[float(u[k == h].std()) for h in range(3)], largest_kl=max(max(v) for v in info))
    return out


def real_rounds(heads=('mixture', 'flow'), fresh=False):
    """The training of 22 replayed (split5.check). Before each of its 49 updates an identity flow is put behind its mixture (the policy stays the same, so its motions and rewards are valid) and one update is done with and without it, on 3/4 of the starts, 4 times; gain read on the other 1/4 without clipping. KL measured again with 20 new sets of motions of the old policy."""
    n, k, rows, kls = S.T5.STARTS, A.allotted(S.T5.STARTS), [], []
    actor = A.SplitActor(load(0)['obs'].shape[1], seed=0).to(DEV)
    opt, optv = torch.optim.Adam(actor.motion_parameters(), M5.SET['lr']), torch.optim.Adam(actor.value.parameters(), 1e-3)
    gen, data, kw = seed(M5.SEEDS[0]), [], dict(clip=.2, kl_stop=M5.SET['kl_stop'], entropy=M5.SET['entropy'], entropy_choice=M5.SET['entropy_choice'])
    fold = torch.arange(n, device=DEV).remainder(4).repeat_interleave(A.GROUP)
    for u in range(49):
        b = load(u)
        o, x, c, adv = b['obs'].repeat_interleave(A.GROUP, 0), b['x'], b['part'].long(), A.advantage_in_kind(b['r'].view(n, A.GROUP)).reshape(-1)
        with torch.no_grad():
            assert torch.equal(actor.draw(o, gen, k)[2], x), 'not the same training'
        state, row = gen.get_state(), {}
        scale = torch.stack([adv[k == h].std() for h in range(3)])[k]
        for head in heads:
            G, I = [], []
            for f in range(4):
                a = A.SplitActor(o.shape[1], head=head).to(DEV)
                a.load_state_dict(actor.state_dict(), strict=head == 'mixture')
                P = a.motion_parameters()
                q = torch.optim.Adam(P, M5.SET['lr'])
                named = {id(p): m for m, p in a.named_parameters()}
                at = {m: opt.state[p] for m, p in actor.named_parameters() if p in opt.state}
                for p in P:
                    if named[id(p)] in at and not fresh:
                        q.state[p] = copy.deepcopy(at[named[id(p)]])
                g = torch.Generator(device=DEV)
                g.set_state(state)
                w, z = fold != f, fold == f
                with torch.no_grad():
                    old = {m: v.clone() for m, v in a.dist(o[z]).items()}
                I.append(A.update_in_kind(a, q, o[w], k[w], c[w], x[w], adv[w], gen=g, **kw))
                with torch.no_grad():
                    e = a.dist(o[z])
                    v = ((a.head.log_prob(e, k[z], c[z], x[z]) - a.head.log_prob(old, k[z], c[z], x[z])).exp() - 1) * adv[z] / scale[z]
                    G.append([float(v[k[z] == h].mean()) for h in range(3)])
                    if head == 'flow' and f == 0 and u % 6 == 0:
                        old = {m: v_.clone() for m, v_ in dict(actor.dist(o), h=actor.net(o)).items()} | {f'flow{i}': p for i, p in enumerate(A.SplitActor(o.shape[1], head='flow').to(DEV).head.flow)}
                        e, y = a.dist(o), []
                        for _ in range(20):
                            old.pop('drawn', None)
                            y.append([float(t) for t in (a.head.kl(old, e, k)[k == h].mean() for h in range(3))])
                        old.pop('drawn', None)
                        l = []
                        for _ in range(20):                                   # the plain estimate from new motions: is the one with less noise right?
                            c_, x_ = a.head.draw(old, k, a.head.own(DEV))
                            l.append([float((a.head.log_prob(old, k, c_, x_) - a.head.log_prob(e, k, c_, x_))[k == h].mean()) for h in range(3)])
                        y, l = torch.tensor(y), torch.tensor(l)
                        kls.append(dict(update=u, mean=y.mean(0).tolist(), spread=y.std(0).tolist(), plain=l.mean(0).tolist(), plain_spread=l.std(0).tolist()))
            row[head] = dict(gain=[sum(v[h] for v in G) / 4 for h in range(3)], kl=[max(i['kl'][h] for i in I) for h in range(3)], steps=sum(i['steps'] for i in I) / 4, shrunk=min(i['step_shrunk_to'] for i in I), inside=[sum(i['surrogate'][h] for i in I) / 4 for h in range(3)])
        rows.append(row)
        A.update_in_kind(actor, opt, o, k, c, x, adv, gen=gen, **kw)
        data = data[-(S.KEEP - 1):] + [(b['obs'], b['r'].view(n, A.GROUP))]
        A.update_choice(actor, optv, data, gen=gen)
    T = lambda h, q: torch.tensor([r[h][q] for r in rows])
    if heads != ('mixture', 'flow'):
        return dict(gain_on_other_starts={h: three(T(h, 'gain')) for h in heads}, largest_kl={h: T(h, 'kl').amax(0).tolist() for h in heads}, rounds_taken_back={h: int((T(h, 'shrunk') < 1).sum()) for h in heads})
    return dict(gain_on_other_starts={h: three(T(h, 'gain')) for h in ('mixture', 'flow')}, flow_minus_mixture=three(T('flow', 'gain') - T('mixture', 'gain')), gain_on_the_same_starts={h: three(T(h, 'inside')) for h in ('mixture', 'flow')}, largest_kl={h: T(h, 'kl').amax(0).tolist() for h in ('mixture', 'flow')}, steps={h: float(T(h, 'steps').mean()) for h in ('mixture', 'flow')}, rounds_taken_back={h: int((T(h, 'shrunk') < 1).sum()) for h in ('mixture', 'flow')},
                kl_measured_again=kls, kl_spread=max(max(q['spread']) for q in kls), kl_plain_spread=max(max(q['plain_spread']) for q in kls), kl_against_the_plain_estimate=max(abs(p - m) - 3 * (s * s + t * t) ** .5 / 20 ** .5 for q in kls for p, m, s, t in zip(q['plain'], q['mean'], q['plain_spread'], q['spread'])))


def after(o):
    def sides(a, at):
        with torch.no_grad():
            a.head.mean.bias.view(A.PARTS, A.SIZE)[:, at] = torch.tensor([-.5, -.5, .5, .5], device=DEV)

    def other(i):
        def f(a, at):
            with torch.no_grad():
                a.head.mean.bias.copy_(.35 * torch.randn(a.head.mean.bias.shape, device=DEV, generator=seed(500 + i)))
        return f
    out = dict(components_begin_left_and_right=shapes_it_can_have(o, begin=sides))
    print(json.dumps(out), flush=True)
    out['other_random_places_of_the_components'] = []
    for i in range(5):
        out['other_random_places_of_the_components'].append(shapes_it_can_have(o, begin=other(i), steps=1000))
        print(json.dumps(out['other_random_places_of_the_components'][-1]), flush=True)
    out['one_update_all_with_a_new_Adam'] = {h: real_rounds((h,), fresh=True) for h in ('mixture', 'flow')}
    print(json.dumps(out['one_update_all_with_a_new_Adam']), flush=True)
    json.dump(out, open(OUT / 'after_check.json', 'w'), indent=1)


def pool(a, s, h, m, seed_):
    """m motions of kind h per start -> row numbers, k, c, places before the flow (the mixture itself: the same), x."""
    n = len(s['top'])
    i, k = torch.arange(n, device=DEV).repeat_interleave(m), torch.full((n * m,), h, device=DEV)
    d = {q: v[i] if not q.startswith('flow') else v for q, v in a.dist(A.observe(s)).items()}
    c, z = A.InKind.draw(a.head, d, k, seed(seed_))
    return i, k, c, z, a.head.through(d, k, z)[0] if isinstance(a.head, A.Flow) else z


def groups_of(use):
    """Numbers that belong together: each via state, the grasp, the leaving."""
    g = torch.arange(A.SIZE, device=DEV)
    return [q[use[q]] for q in (g[:A.VIA], g[A.VIA:2 * A.VIA], g[2 * A.VIA:A.G0], g[A.G0:A.E0], g[A.E0:]) if use[q].any()]


def mixed(x, m, parts, g):
    """The numbers of `parts` (lists of columns) each from another of the m motions of the same start: every number keeps its own distribution, the relation between the parts is gone."""
    n, y = len(x) // m, x.clone().view(-1, m, A.SIZE)
    for q in parts:
        p = torch.rand(n, m, device=DEV, generator=g).argsort(1)
        y[..., q] = x.view(n, m, -1).gather(1, p[..., None].expand(-1, -1, A.SIZE))[..., q]
    return y.flatten(0, 1)


def apart(m=32):
    import candidates as C
    import train5 as T5
    from reach5 import F1Pitch
    f1, e2 = F1Pitch(), V.Evaluator('E2')
    s = T5.ready(torch.load(HERE / 'cache/starts_T.pt', weights_only=False))
    n, sd, out = len(s['top']), M5.side_of(s), {}
    P = {}
    for q, run, u in (('K25', 'split', 25), ('K49', 'split', 49), ('F25', 'flow', 25), ('F49', 'flow', 49)):
        S.RUN = run
        P[q] = S.policy(u)

    def look(k, x, few=8):
        z = C.tile(s, torch.arange(n, device=DEV).repeat_interleave(m))
        R, ticks, fine = T5.plans(z, k, x)
        p = torch.where(fine, T5.whole_probability(e2, f1, z, R, ticks), 0.)
        w = p.view(n, m).mean(1)
        # among 8 drawn: shapes that E2 promises and that are > 0.3 m apart
        B, h = M5.shapes(z, k, x)[0].view(n, m, -1, 2), (p >= .5).view(n, m)
        far = (B[:, :few, None] - B[:, None, :few]).norm(dim=-1).mean(-1)
        kept = torch.zeros(n, few, dtype=torch.bool, device=DEV)
        for a in range(few):
            kept[:, a] = h[:, a] & ((far[:, a] > .3) | ~kept).all(1)
        d = M5.different(s, k.view(n, m)[:, :few].flatten(), x.view(n, m, -1)[:, :few].flatten(0, 1), few)
        return w, dict(whole_said_by_E2=[round(v, 4) for v in V.ci(w)], by_side={q: round(float(w[sd == i].mean()), 4) for i, q in enumerate(M5.SIDES)}, limits_kept=round(float(fine.float().mean()), 4), shapes_promised_and_apart_of_8=round(float(kept.sum(1).float().mean()), 2), starts_with_two_or_more=round(float((kept.sum(1) > 1).float().mean()), 3), curve_mean_m_of_8=d['curve_mean_m'], other_side_of_8=d['other_side_of_the_object'])

    within = lambda x, u: (x.view(n, m, -1) - x.view(n, m, -1).mean(1, keepdim=True)).square().sum(1).div(m - 1).mean(0).sqrt()[u]
    with torch.no_grad():
        sigma = {}
        for q, a in P.items():
            for h in range(3):
                u = a.use[h]
                i, k, c, z, x = pool(a, s, h, m, 70 + h)
                W, r = {}, {}
                W['drawn'], r['drawn'] = look(k, x)
                if q[0] == 'F':
                    W['before the flow'], r['before the flow'] = look(k, z)
                W['groups apart'], r['groups apart'] = look(k, mixed(x, m, groups_of(u), seed(80 + h)))
                y = mixed(x, m, [[int(j)] for j in u.nonzero()[:, 0]], seed(90 + h))
                W['all numbers apart'], r['all numbers apart'] = look(k, y)
                sigma[q, h] = within(x, slice(None))
                # relations between the groups inside one start: how much of the variance of a number do the other groups explain (linear, all starts together, each start centred)
                X = (x.view(n, m, -1) - x.view(n, m, -1).mean(1, keepdim=True)).flatten(0, 1)
                R2 = []
                for g in groups_of(u):
                    o = torch.tensor([j for j in u.nonzero()[:, 0].tolist() if j not in g.tolist()], device=DEV)
                    e = X[:, g] - X[:, o] @ torch.linalg.lstsq(X[:, o], X[:, g]).solution
                    R2.append(round(float((1 - e.square().sum(0) / X[:, g].square().sum(0)).mean()), 3))
                r['variance_of_each_group_explained_by_the_others'] = R2
                r['spread_within_a_start_before'], r['spread_within_a_start'] = [round(float(within(v, u).mean()), 3) for v in (z, x)]
                for w in ('groups apart', 'all numbers apart', 'before the flow'):
                    if w in W:
                        r['drawn - ' + w] = [round(v, 4) for v in V.ci(W['drawn'] - W[w])]
                out[f'{q} kind {h}'] = r
        # the mixture, component kept, noise at most as wide as the whole spread of the flow within a start: only narrower, nothing learned
        for q, f in (('K25', 'F25'), ('K49', 'F49')):
            for h in range(3):
                i, k, c, z, x = pool(P[q], s, h, m, 70 + h)
                b = P[q].dist(A.observe(s))['mean'][i, k, c]
                own = (x - b).square().mean(0).sqrt()
                w, r = look(k, b + (x - b) * (sigma[f, h] / own).clamp(max=1.))
                out[f'{q} kind {h}']['noise as narrow as the flow'] = r
        # two sets for physics and the search, kinds as in F49_draw
        k = torch.load(HERE / 'cache/cand_F49_draw.pt', weights_only=False)['kind'].to(DEV)
        A_, N_ = torch.zeros(n, A.SIZE, device=DEV), torch.zeros(n, A.SIZE, device=DEV)
        ca = torch.zeros(n, dtype=torch.long, device=DEV)
        for h in range(3):
            t, at = k == h, torch.arange(n, device=DEV) * m
            _, _, _, _, x = pool(P['F49'], s, h, m, 170 + h)
            A_[t] = mixed(x, m, [[int(j)] for j in P['F49'].use[h].nonzero()[:, 0]], seed(180 + h))[at][t]
            i, kk, c, _, x = pool(P['K49'], s, h, m, 170 + h)
            b = P['K49'].dist(A.observe(s))['mean'][i, kk, c]
            N_[t], ca[t] = (b + (x - b) * (sigma['F49', h] / (x - b).square().mean(0).sqrt()).clamp(max=1.))[at][t], c[at][t]
        for q, x in (('F49_apart', A_), ('K49_narrow', N_)):
            S.write(q, s, k, ca, x, None, f1, e2)

        class Narrow:                                                        # the narrowed mixture, asked for motions as the policies are
            def draw(self, obs, gen=None, k=None):
                k, c, x = P['K49'].draw(obs, gen, k)
                b = P['K49'].dist(obs)['mean'][torch.arange(len(k), device=DEV), k, c]
                own = P['K49'].head.log_std.exp()[c]
                return k, c, b + (x - b) * (torch.stack([sigma['F49', h] for h in range(3)])[k] / own).clamp(max=1.)
        e1 = V.Evaluator('E1')
        S.write('K49_narrowE1', s, *S.best_of_eight(Narrow(), s, seed(5), None, f1, e1), f1, e2)
        S.write('K49_narrowsplit', s, *S.best_of_eight(Narrow(), s, seed(6), A.allotted(n), f1, e1), f1, e2)
    json.dump(out, open(OUT / 'apart.json', 'w'), indent=1)
    for q, r in out.items():
        print(q, {w: (v['whole_said_by_E2'][0], v['limits_kept'], v['shapes_promised_and_apart_of_8'], v['by_side']['behind']) for w, v in r.items() if isinstance(v, dict)}, {w: v for w, v in r.items() if not isinstance(v, dict)}, flush=True)


def times():
    """main5.latency for both; written into the own folder."""
    M5.OUT, out = OUT, {}
    for q, run in (('mixture', 'split'), ('flow', 'flow'), ('mixture again', 'split'), ('flow again', 'flow')):
        S.RUN = run
        M5.policy = S.policy
        M5.latency(49)
        out[q] = json.load(open(OUT / 'latency.json'))
    json.dump(out, open(OUT / 'latency.json', 'w'), indent=1)


def reaches():
    """Does the whole body reach the learning? From the saved motions of both trainings: eight motions of a start only teach by their differences. Within a start and a kind: how much of the reward differences comes from the whole-body part; starts where E2 sees nothing possible, or nothing impossible, in all eight."""
    out = dict(note='predicted by E2, no search. share: covariance of the whole-body part with the reward, within start and kind, divided by the variance of the reward (parts add up to 1)')
    inside = lambda v: torch.cat([q - q.mean(1, keepdim=True) for q in v.split(A.ALLOT, 1)], 1)
    for run in ('split', 'flow'):
        for a, b in ((0, 5), (20, 25), (44, 49)):
            Z = [torch.load(HERE / f'cache/{run}_batch_{u}.pt', map_location='cpu', weights_only=False) for u in range(a, b)]
            p, r, g = (torch.cat([z[q].float().view(-1, A.GROUP) for z in Z]) for q in ('p', 'r', 'got'))
            sd, w = torch.cat([z['side'] for z in Z]), .5 * p * g
            W, T = inside(w), inside(r)
            for q, m in dict(all=sd >= 0, **{q: sd == i for i, q in enumerate(M5.SIDES)}).items():
                out[f'{run} {a + 1}-{b} {q}'] = v = dict(starts=int(m.sum()), all_eight_below_02=round(float((p[m].amax(1) < .2).float().mean()), 3), all_eight_above_08=round(float((p[m].amin(1) > .8).float().mean()), 3), spread_of_the_probability_within_a_start=round(float(inside(p)[m].square().mean().sqrt()), 3), share_of_the_reward_differences_from_the_whole_body=round(float((W[m] * T[m]).sum() / T[m].square().sum()), 3))
                print(run, a + 1, b, q, v)
    json.dump(out, open(OUT / 'reaches.json', 'w'), indent=1)


def summary():
    """Flow (F) against the mixture with the same training (K), the mixture before (M, O) and the mixture K with narrower noise (nothing learned); one figure."""
    L, B = ([json.loads(l) for l in open(HERE / f'results/actor/{q}/log.jsonl')] for q in ('flow', 'split'))
    main = [json.loads(l) for l in open(HERE / 'results/actor/main/log.jsonl')][:len(L)]
    names = [f'{x}{u}_{q}' for x in 'FK' for u in (25, 49) for q in ('mode', 'E1', 'split', 'k0', 'k1', 'k2')] + ['F49_draw', 'K49_draw', 'F49_apart', 'K49_narrow', 'K49_narrowE1', 'K49_narrowsplit', 'M49_mode', 'M49_E1', 'O49_split']
    T = {q: S.table(q) for q in names}
    O, sd = {q: v[1] for q, v in T.items()}, M5.side_of(torch.load(HERE / 'cache/cand_F49_mode.pt', weights_only=False)['scene'])
    masks, KEYS = dict(all=sd >= 0, **{q: sd == i for i, q in enumerate(M5.SIDES)}), S.KEYS + ('good_and_base_does_not_stop',)
    d = lambda a, b: {q: {k: [round(v, 4) for v in V.ci((O[a][k] - O[b][k])[m])] for k in KEYS} for q, m in masks.items()}
    pairs = [(f'F{u}_{q}', f'K{u}_{q}') for u in (25, 49) for q in ('mode', 'E1', 'split', 'k0', 'k1', 'k2')] + [('F49_mode', 'M49_mode'), ('F49_E1', 'M49_E1'), ('F49_split', 'O49_split'), ('F49_mode', 'F25_mode'), ('F49_E1', 'F25_E1'), ('F49_split', 'F25_split'),
             ('F49_draw', 'F49_apart'), ('F49_draw', 'K49_draw'), ('F49_draw', 'K49_narrow'), ('K49_narrow', 'K49_draw'), ('F49_E1', 'K49_narrowE1'), ('F49_split', 'K49_narrowsplit'), ('K49_narrowE1', 'K49_E1'), ('K49_narrowsplit', 'K49_split')]
    minutes = lambda l: round(sum(q['seconds_plans'] + q['seconds_physics'] + q['seconds_rest'] for q in l) / 60, 1)
    out = dict(note='exploratory: item 5 of the check before the training failed. 128 development starts, one motion per start, 1 seed, shares with 95 %, many comparisons. whole: kinematic and geometric search, "not found" is not "impossible". Representative motions of the flow: f(mean of the most probable base component), not its exact mode. narrow: K49 as trained, noise cut to the spread of F49, no training',
               shares={q: {k: v[0][k] for k in KEYS} for q, v in T.items()}, by_side={q: {s: {k: round(float(v[1][k][m].mean()), 3) for k in KEYS} for s, m in masks.items()} for q, v in T.items()}, paired={f'{a} - {b}': d(a, b) for a, b in pairs},
               other={q: {k: v[0][k] for k in ('base_does_not_stop_among_the_found', 'v_hold', 'slowest', 'jerk', 'jerk_yaw', 'seconds', 'kinds')} for q, v in T.items()}, E2={q: v[0].get('E2_wrong_promises_at_05') for q, v in T.items()},
               flow_of_the_last_round=L[-1]['flow'], entropy_of_the_numbers={q: [[l['by_kind'][str(h)]['entropy_numbers'] for h in range(3)] for l in (z[0], z[24], z[-1])] for q, z in (('flow', L), ('mixture', B))},
               steps_per_update={q: round(sum(l['update_']['steps'] for l in z) / len(z), 1) for q, z in (('flow', L), ('mixture', B))}, kl_per_update={q: [round(sum(l['update_']['kl'][h] for l in z) / len(z), 4) for h in range(3)] for q, z in (('flow', L), ('mixture', B))}, rounds_with_a_step_shrunk=sum(l['update_']['step_shrunk_to'] < 1 for l in L),
               training_minutes=dict(flow=minutes(L), mixture=minutes(B)), online_ms=json.load(open(OUT / 'latency.json')))
    json.dump(out, open(OUT / 'summary.json', 'w'), indent=1)
    for q in names:
        print(q, {k: round(100 * T[q][0][k][0], 1) for k in KEYS}, 'behind', out['by_side'][q]['behind']['whole'], out['by_side'][q]['behind']['good'], 'E2 wrong', out['E2'][q]['all'])
    for q, v in out['paired'].items():
        print(q, {k: v['all'][k] for k in KEYS}, 'behind', v['behind']['whole'], v['behind']['good'])
    print(json.dumps({k: out[k] for k in ('entropy_of_the_numbers', 'steps_per_update', 'kl_per_update', 'rounds_with_a_step_shrunk', 'training_minutes', 'online_ms')}))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    C3, N = ('#2a78d6', '#1baf7a', '#eb6834'), '#6b7280'
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    x = [4.096 * (i + 1) for i in range(len(L))]
    for z, k, t in ((ax[0, 0], 'reward', 'Training: mean reward per motion'), (ax[0, 1], 'whole_probability', 'Training: whole body exists (E2, predicted)'), (ax[0, 2], 'entropy_numbers', 'Entropy of the numbers of a motion [nat]')):
        for h, lab in enumerate(('no via', '1 via', '2 vias')):
            z.plot(x, [l['by_kind'][str(h)][k] for l in L], color=C3[h], lw=2, label=f'flow, {lab}')
            z.plot(x, [l['by_kind'][str(h)][k] for l in B], color=C3[h], lw=1.5, ls='--', label=f'mixture, {lab}')
        z.set_title(t), z.set_xlabel('motions learned from [thousand]'), z.set_ylim(0, None), z.legend(frameon=False, fontsize=8, ncol=2)

    def bars(z, groups, series, k, m, title):
        w = .84 / len(series)
        for j, (l_, c_, v) in enumerate(series):
            at = [(i + (j - (len(series) - 1) / 2) * w, V.ci(O[q][k][m])) for i, q in enumerate(v) if q]
            z.bar([a for a, _ in at], [b[0] for _, b in at], w * .92, color=c_, label=l_), z.errorbar([a for a, _ in at], [b[0] for _, b in at], [b[1] for _, b in at], fmt='none', ecolor='#374151', elinewidth=1)
            for a, b in at:
                z.text(a, .015, f'{100 * b[0]:.0f}', ha='center', fontsize=8, color='white')
        z.set_xticks(range(len(groups)), groups, fontsize=9), z.set_title(title), z.set_ylim(0, 1.12), z.legend(frameon=False, fontsize=8, loc='upper left', ncol=2)
    rows = (('mixture, joint (21)', N, (None, 'M49_mode', 'M49_E1', 'O49_split')), ('mixture (23)', C3[0], ('K49_draw', 'K49_mode', 'K49_E1', 'K49_split')), ('mixture (23), noise only narrower', '#4a3aa7', ('K49_narrow', None, 'K49_narrowE1', 'K49_narrowsplit')), ('flow', C3[2], ('F49_draw', 'F49_mode', 'F49_E1', 'F49_split')), ('flow, numbers apart', C3[1], ('F49_apart', None, None, None)))
    g = ('1 drawn', 'representative', '8 drawn + E1', '3/3/2 + E1')
    bars(ax[1, 0], g, rows, 'good', masks['all'], 'Grasp + no stop + whole body, 128 starts [%]')
    bars(ax[1, 1], g, rows, 'whole', masks['all'], 'Whole body found, 128 starts [%]')
    bars(ax[1, 2], g, rows, 'whole', masks['behind'], 'Whole body found, 29 starts behind [%]')
    for z in ax.flat:
        z.spines[['top', 'right']].set_visible(False), z.grid(alpha=.25, axis='y'), z.set_axisbelow(True)
    fig.tight_layout(), fig.savefig(HERE / 'figures/actor_flow.png', dpi=130)


if __name__ == '__main__':
    if sys.argv[1:] == ['after']:
        after(load(0)['obs'].repeat_interleave(A.GROUP, 0))
        sys.exit(0)
    if len(sys.argv) > 1:
        dict(apart=apart, times=times, reaches=reaches, summary=summary)[sys.argv[1]]()
        sys.exit(0)
    o = load(0)['obs'].repeat_interleave(A.GROUP, 0)
    k = A.allotted(len(o) // A.GROUP)
    r = {}
    for q, f in dict(start=lambda: start(o, k), inverse=lambda: inverse_and_determinant(o, k), old=lambda: old_policy_stays(o, k), shapes=lambda: shapes_it_can_have(o), learns=lambda: learns(o), rounds=real_rounds).items():
        r[q] = f()
        print(q, json.dumps(r[q]), flush=True)
    s, i, p, m, f, l, z = r['start'], r['inverse'], r['old'], r['shapes']['mixture'], r['shapes']['flow'], r['learns'], r['rounds']
    rules = dict(starts_as_the_mixture=s['components_equal'] and max(s[q] for q in ('draws', 'draws_of_the_first_round_of_22', 'log_prob', 'entropy', 'value')) < 1e-4,
                 invertible=i['back'] < 1e-3 and i['moved'] > .05, unused_numbers_out=max(i[q] for q in ('unused_changed', 'used_depend_on_unused', 'determinant_depends_on_unused', 'log_prob_depends_on_unused')) < 1e-4, determinant=i['determinant_against_autograd'] < 1e-3,
                 ratio_1_and_old_policy_fixed=p['ratio_before_the_update'] < 1e-3 and p['old_changed_with_the_weights'] == 0 and p['new_changed'] > .1, entropy_of_the_policy_itself=max(p['entropy_against_samples']) < .05,
                 kl=z['kl_spread'] <= .01 and z['kl_against_the_plain_estimate'] <= 0,
                 shapes=f['log_likelihood'] - m['log_likelihood'] >= .3 and min(f['left'], f['right']) >= .4 and f['error_of_the_yaw'] < m['error_of_the_yaw'] and f['error_of_the_speed'] < m['error_of_the_speed'],
                 learns=l['flow']['last'] >= l['mixture']['last'] - .02 and l['flow']['last'] >= l['flow']['first'] + .2,
                 real_rounds=max(z['largest_kl']['flow']) <= .15 and all(d + e >= 0 for d, e in z['flow_minus_mixture']))
    r |= dict(rules=rules, passed=all(rules.values()), parameters={h: sum(q.numel() for q in A.SplitActor(o.shape[1], head=h).motion_parameters()) for h in ('mixture', 'flow')})
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(r, open(OUT / 'check.json', 'w'), indent=1)
    print('RULES', rules, r['passed'], r['parameters'])
    sys.exit(0 if r['passed'] else 3)
