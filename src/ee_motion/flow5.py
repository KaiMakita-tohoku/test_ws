"""Before a flow is trained (rules and limits: knowledge/tasks/ee_learning_design.md, 25). No physics.

  python flow5.py      -> results/actor/flow/check.json; exit code 3: do not train
  python flow5.py after -> after_check.json: looked at because the check of the shapes failed; changes no verdict"""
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


if __name__ == '__main__':
    if sys.argv[1:] == ['after']:
        after(load(0)['obs'].repeat_interleave(A.GROUP, 0))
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
