"""python tests/test_actor.py : the actor and its update, no simulator."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pose  # noqa: E402, F401
import actor5 as A  # noqa: E402
import candidates as C  # noqa: E402

DEV = A.DEV


def make(pitch=False, n=512):
    s = C.starts('starts_T')
    i = torch.randint(128, (n,), device=DEV, generator=torch.Generator(device=DEV).manual_seed(1))
    q = C.tile(s, i)
    obs = A.observe(q)
    a = A.Actor(obs.shape[1], pitch).to(DEV)
    with torch.no_grad():
        for p in a.parameters():
            p.add_(.05 * torch.randn_like(p))                               # not the special case of the start
    return a, obs, q


def test_log_prob():
    """Against torch.distributions, number by number, and the mixture sums to one over the choices."""
    a, obs, _ = make()
    k, c, x = a.draw(obs)
    d, i = a.dist(obs), torch.arange(len(obs), device=DEV)
    n = torch.distributions.Normal(d['mean'][i, k, c], d['log_std'][i, k, c].exp())
    want = torch.distributions.Categorical(logits=a.head.kind(a.net(obs))).log_prob(k) + torch.distributions.Categorical(logits=a.head.part(a.net(obs)).view(-1, 3, 4)[i, k]).log_prob(c) + torch.stack([n.log_prob(x)[j][A.used()[k[j]]].sum() for j in range(len(k))])
    assert (a.log_prob(d, k, c, x) - want).abs().max() < 1e-3
    assert ((d['kind'][..., None] + d['part']).exp().sum((1, 2)) - 1).abs().max() < 1e-5


def test_unused():
    """`used` is right: an unused number changes neither the motion nor log pi nor any gradient, a used one changes the motion."""
    for pitch in (False, True):
        a, obs, q = make(pitch, 64)
        use = A.used(pitch)
        for kind in range(3):
            k = torch.full((64,), kind, device=DEV)
            x = 1.2 * torch.rand(64, A.SIZE, device=DEV) - .6
            c = torch.zeros(64, dtype=torch.long, device=DEV)
            ref, lp = C.plan(q, kind, A.to_plan(x), pitch), a.log_prob(a.dist(obs), k, c, x)
            for j in range(A.SIZE):
                y = x.clone()
                y[:, j] += .3
                m = C.plan(q, kind, A.to_plan(y), pitch)
                moved = max(float((m.P - ref.P).abs().max()), float((m.V - ref.V).abs().max()), float((m.T - ref.T).abs().max())) > 1e-6
                assert moved == bool(use[kind, j]), (pitch, kind, j, moved)
                assert (float((a.log_prob(a.dist(obs), k, c, y) - lp).detach().abs().max()) > 1e-6) == bool(use[kind, j]), (kind, j)
        # gradient of the outputs that only unused numbers have
        a.zero_grad()
        k = torch.zeros(64, dtype=torch.long, device=DEV)
        a.log_prob(a.dist(obs), k, k, x).sum().backward()
        assert float(a.head.log_std.grad[:, ~use[0]].abs().max()) == 0. and float(a.head.mean.bias.grad.view(A.PARTS, A.SIZE)[:, ~use[0]].abs().max()) == 0.


def test_transform():
    """What the plan does to a number (turn, cut) is behind the stored number: ratio 1 before a step also far outside of -1 .. 1; a full turn more is the same motion."""
    a, obs, q = make(n=64)
    k, c, x = a.draw(obs)
    x = x * 4
    lp = a.log_prob(a.dist(obs), k, c, x)
    assert float((a.log_prob(a.dist(obs), k, c, x.clone()) - lp).abs().max()) == 0. and torch.isfinite(lp).all()
    y = x.clone()
    y[:, list(A.ANGLES)] += 2
    assert (A.to_plan(y) - A.to_plan(x)).abs().max() < 1e-4 and A.to_plan(x).abs().max() <= 1


def test_entropy_kl():
    a, obs, _ = make(n=4)
    b = make(n=4)[0]
    with torch.no_grad():
        for p in b.parameters():
            p.add_(.03 * torch.randn_like(p))
        o = obs.repeat_interleave(200_000, 0)
        for t in range(4):
            z = obs[t:t + 1].expand(400_000, -1)
            k, c, x = a.draw(z)
            da, db = a.dist(z[:1]), b.dist(z[:1])
            e = lambda d: {q: v.expand(len(z), *v.shape[1:]) for q, v in d.items()}
            la, lb = a.log_prob(e(da), k, c, x), b.log_prob(e(db), k, c, x)
            assert abs(float(-la.mean() - a.entropy(da)[0])) < .05
            assert abs(float((la - lb).mean() / a.kl(da, db)[0][0]) - 1) < .02


def test_advantage():
    R = torch.randn(1000, 8, device=DEV)
    A_ = A.advantage(R)
    j = 3
    others = torch.cat((R[:, :j], R[:, j + 1:]), 1).mean(1)
    assert (A_[:, j] - (R[:, j] - others)).abs().max() < 1e-5 and A_.sum(1).abs().max() < 1e-4
    # no bias: gradient of E[R] for R = f(x) + difficulty of the start; exact value against the estimate, and less noise than without a baseline
    n, m = 200_000, torch.tensor(.3, device=DEV)
    x = m + torch.randn(n, 8, device=DEV)
    R = x.square() + 5 * torch.randn(n, 1, device=DEV)                      # d/dm E[x^2] = 2 m
    g = (A.advantage(R) * (x - m)).mean(1)
    raw = (R * (x - m)).mean(1)
    assert abs(float(g.mean()) - .6) < 4 * float(g.std()) / n ** .5 and float(g.std()) < .7 * float(raw.std())


def test_same_as_before():
    """The mixture behind the new interface draws the very actions of the first round of the short check, and gives them a finite probability."""
    f = Path(A.__file__).parent / 'cache'
    b, w = torch.load(f / 'actor_short_batch0.pt', weights_only=False), torch.load(f / 'actor_short_first.pt', weights_only=False)
    a = A.Actor(w['F']).to(DEV)
    assert all(torch.equal(v.cpu(), w['net'][k.removeprefix('head.')].cpu()) for k, v in a.state_dict().items())      # same start from seed 0
    a.load(w['net'])
    k, c, x = a.draw(b['obs'].to(DEV), torch.Generator(device=DEV).manual_seed(340077))
    assert torch.equal(k.cpu(), b['kind']) and torch.equal(c.cpu(), b['part']) and (x.cpu() - b['x']).abs().max() < 1e-5


def test_exchange():
    """Another distribution goes through the same update without a change of it; the weight of the choices holds them open."""
    _, obs, _ = make(n=256)
    o, left = obs.repeat_interleave(8, 0), {}
    for head, ec in (('gaussian', None), ('mixture', 1e-3), ('mixture', .2)):
        a, r = A.Actor(obs.shape[1], head=head).to(DEV), []
        opt = torch.optim.Adam(a.parameters(), 1e-3)
        for _ in range(15):
            with torch.no_grad():
                k, c, x = a.draw(o)
            R = torch.exp(-((A.to_plan(x)[:, A.G0 + 5] - .5) / .3).square()) + .3 * (k == 1)
            i = A.update(a, opt, o, k, c, x, A.advantage(R.view(-1, 8)).reshape(-1), entropy_choice=ec)
            r.append(float(R.mean()))
        assert r[-1] > r[0] + .1 and i['kl'] < .0751, (head, r)
        left[head, ec] = float(a.head.entropies(a.dist(obs))[0].mean())
    assert left['mixture', .2] > left['mixture', 1e-3], left


def test_learns():
    """A reward with two equally good places far apart and a kind that is better: the update finds them, eight per start, no simulator."""
    torch.manual_seed(0)
    a, obs, _ = make(n=256)
    opt, r = torch.optim.Adam(a.parameters(), 1e-3), []
    o = obs.repeat_interleave(8, 0)
    for _ in range(40):
        with torch.no_grad():
            k, c, x = a.draw(o)
        y = A.to_plan(x)
        R = torch.exp(-((y[:, A.G0 + 5].abs() - .7) / .3).square()) + .5 * (k == 1) + obs.repeat_interleave(8, 0)[:, 0]
        i = A.update(a, opt, o, k, c, x, A.advantage(R.view(-1, 8)).reshape(-1))
        r.append(float(R.mean() - o[:, 0].mean()))
        assert i['log_prob_error_before'] < 1e-4 and i['kl'] < .0751
    assert r[-1] > r[0] + .2, r


def split(n=512, head='mixture', noise=.05):
    obs = make(n=n)[1]
    a = A.SplitActor(obs.shape[1], head=head).to(DEV)
    with torch.no_grad():
        for p in a.parameters():
            p.add_(noise * torch.randn_like(p))
    return a, obs


def test_split_is_the_conditional():
    """Same start from the same seed as the joint policy; joint log pi = log pi(kind) + conditional log pi; KL and entropy of each kind against samples."""
    obs = make()[1]
    j, a = A.Actor(obs.shape[1]).to(DEV), A.SplitActor(obs.shape[1]).to(DEV)
    k, c, x = j.draw(obs)
    d, e, i = j.dist(obs), a.dist(obs), torch.arange(len(k), device=DEV)
    assert 'kind' not in e and all(torch.equal(d[q], e[q]) for q in e)
    assert (j.log_prob(d, k, c, x) - d['kind'][i, k] - a.head.log_prob(e, k, c, x)).abs().max() < 1e-4
    a, b = split(4)[0], split(4)[0]
    with torch.no_grad():
        for p in b.parameters():                                             # the constructor sets the seed: both would be the same
            p.add_(.03 * torch.randn_like(p))
        for h in range(3):
            k = torch.full((400_000,), h, device=DEV)
            wide = lambda q: {n: v.expand(len(k), *v.shape[1:]) for n, v in q.dist(obs[:1]).items()}
            da, db = wide(a), wide(b)
            c, x = a.head.draw(da, k)
            la, lb = a.head.log_prob(da, k, c, x), b.head.log_prob(db, k, c, x)
            assert abs(float((la - lb).mean() / a.head.kl(da, db, k)[0]) - 1) < .02 and abs(float(-la.mean() - sum(a.head.entropies(da, k))[0])) < .05


def test_split_advantage():
    """Only motions of the same kind are compared: what a kind is worth as a whole cannot enter."""
    R = torch.randn(1000, 8, device=DEV)
    k = A.allotted(1)
    assert k.tolist() == [0, 0, 0, 1, 1, 1, 2, 2]
    a = A.advantage_in_kind(R)
    assert (a[:, 0] - (R[:, 0] - R[:, 1:3].mean(1))).abs().max() < 1e-5 and (a[:, 7] - (R[:, 7] - R[:, 6])).abs().max() < 1e-5
    assert (A.advantage_in_kind(R + torch.tensor([0., 5., -3.], device=DEV)[k]) - a).abs().max() < 1e-4


def test_split_update():
    """The choice of the kind has no influence on the update of the motions and is not changed by it; no kind passes the KL; equal weight although kind 2 has fewer motions."""
    obs = make(n=256)[1]
    o, k, w = obs.repeat_interleave(8, 0), A.allotted(256), []
    for shift in (0., 9.):
        a = A.SplitActor(obs.shape[1]).to(DEV)
        with torch.no_grad():
            a.value[2].bias[0] += shift
            before = [p.clone() for p in a.value.parameters()]
            _, c, x = a.draw(o, torch.Generator(device=DEV).manual_seed(3), k)
        R = -(A.to_plan(x)[:, A.G0 + 5] - .5).square() * torch.tensor([.1, 1., 10.], device=DEV)[k]
        i = A.update_in_kind(a, torch.optim.Adam(a.motion_parameters(), 1e-3), o, k, c, x, A.advantage_in_kind(R.view(-1, 8)).reshape(-1), gen=torch.Generator(device=DEV).manual_seed(4))
        assert all(torch.equal(p, q) for p, q in zip(before, a.value.parameters())) and max(i['kl']) <= .1501, i
        assert max(i['surrogate']) < 3 * min(i['surrogate']), i                 # rewards 100 times larger do not take the update for themselves
        w.append(torch.cat([p.detach().flatten() for p in a.motion_parameters()]))
    assert torch.equal(*w)


def test_split_learns():
    """Kind 2 is the worst at the start and the best once its motions are learned, and only for a part of the starts: kinds keep learning and the choice follows, for each distribution."""
    for head in ('mixture', 'gaussian', 'flow'):
        torch.manual_seed(0)
        obs = make(n=512)[1]
        a, k = A.SplitActor(obs.shape[1], head=head).to(DEV), A.allotted(512)
        om, ov, data, first = torch.optim.Adam(a.motion_parameters(), 1e-3), torch.optim.Adam(a.value.parameters(), 1e-3), [], None
        o, far = obs.repeat_interleave(8, 0), obs[:, 0] > obs[:, 0].median()
        for n in range(60):
            with torch.no_grad():
                _, c, x = a.draw(o, None, k)
            y = A.to_plan(x)[:, A.G0 + 5]
            R = torch.where(k == 2, 1.5 * torch.exp(-((y - .8) / .3).square()) * far.repeat_interleave(8), torch.where(k == 0, .5, .2)) + .3 * torch.randn(len(k), device=DEV)
            if first is None:
                first = [float(R[k == h].mean()) for h in range(3)]
            A.update_in_kind(a, om, o, k, c, x, A.advantage_in_kind(R.view(-1, 8)).reshape(-1))
            data = data[-3:] + [(obs, R.view(-1, 8))]
            A.update_choice(a, ov, data)
        m = a.most_likely(obs)[0]
        assert first[2] < first[0] and float((m[far] == 2).float().mean()) > .9 and float((m[~far] == 0).float().mean()) > .9, (head, first, m.bincount())


def test_each_kind_has_its_own_limit():
    """The first step equals the one before; then a kind at its limit leaves, the others go on; nothing ends above kl_never; what only the kinds that left use stands still."""
    obs = make(n=256)[1]
    o, k, seed = obs.repeat_interleave(8, 0), A.allotted(256), lambda i: torch.Generator(device=DEV).manual_seed(i)
    got = {}
    for how, kw in ((A.update_in_kind, {}), (A.update_each_kind, {}), (A.update_each_kind, dict(kl_never=1e9)), (A.update_each_kind, dict(kl_stop=1e9, kl_never=1e9, epochs=2)), (A.update_in_kind, dict(kl_stop=1e9, epochs=2))):
        a = A.SplitActor(obs.shape[1]).to(DEV)
        with torch.no_grad():
            _, c, x = a.draw(o, seed(3), k)
        y = A.to_plan(x)
        R = torch.where(k == 2, -y[:, A.VIA:A.VIA + 6].square().sum(1), -(y[:, A.G0 + 5] - .5).square())      # kind 2 learns from numbers of its own
        i = how(a, torch.optim.Adam(a.motion_parameters(), 1e-4), o, k, c, x, A.advantage_in_kind(R.view(-1, 8)).reshape(-1), gen=seed(4), **kw)
        got[len(got)] = i, torch.cat([p.detach().flatten() for p in a.motion_parameters()])
    old, new = got[0][0], got[1][0]
    assert torch.allclose(got[3][1], got[4][1], atol=1e-6)                      # nobody leaves: the same update as before
    assert max(new['kl']) <= .15 and max(new['steps_of_the_kinds']) >= old['steps'] and len(set(got[2][0]['steps_of_the_kinds'])) > 1, (old, new, got[2][0])


def test_step_back_restores_adam():
    """One allowed step, then one that is far too large: weights AND the state of Adam are those after the first."""
    obs = make(n=128)[1]
    o, k, seed = obs.repeat_interleave(8, 0), A.allotted(128), lambda i: torch.Generator(device=DEV).manual_seed(i)
    out = []
    for stop in (1, 2):
        a = A.SplitActor(obs.shape[1]).to(DEV)
        opt, real, n = torch.optim.Adam(a.motion_parameters(), 1e-4), torch.optim.Adam.step, [0]
        with torch.no_grad():
            _, c, x = a.draw(o, seed(3), k)

        def step():
            n[0] += 1
            opt.param_groups[0]['lr'] = 1e-4 if n[0] == 1 else 1.
            real(opt)
        opt.step = step
        i = A.update_each_kind(a, opt, o, k, c, x, A.advantage_in_kind(torch.randn(128, 8, device=DEV, generator=seed(5))).reshape(-1), epochs=stop, gen=seed(4))
        out.append((i, [p.detach().clone() for p in a.motion_parameters()], [opt.state[p] for p in a.motion_parameters()]))
    assert out[1][0]['steps'] == 1 and out[1][0]['tried'] == 2 and 'above the limit' in out[1][0]['ended_by'], out[1][0]
    assert all(torch.equal(p, q) for p, q in zip(out[0][1], out[1][1])) and all(torch.equal(s[m], t[m]) for s, t in zip(out[0][2], out[1][2]) for m in ('step', 'exp_avg', 'exp_avg_sq'))


def test_flow_goes_on_after_a_break():
    """Two rounds in one go = one round, everything saved and loaded into a new policy, one round. Without `count` the second round would use the random numbers of the first."""
    obs = make(n=128)[1]
    o, k, seed, end = obs.repeat_interleave(8, 0), A.allotted(128), lambda i: torch.Generator(device=DEV).manual_seed(i), []
    for how in ('one go', 'saved', 'count forgotten'):
        a, g = A.SplitActor(obs.shape[1], head='flow').to(DEV), seed(3)
        opt = torch.optim.Adam(a.motion_parameters(), 3e-4)
        for r in range(2):
            with torch.no_grad():
                _, c, x = a.draw(o, g, k)
            i = A.update_in_kind(a, opt, o, k, c, x, A.advantage_in_kind(-x[:, A.G0 + 5].view(-1, 8)).reshape(-1), gen=g)
            if r == 0 and how != 'one go':
                w, s, n = {q: v.clone() for q, v in a.state_dict().items()}, opt.state_dict(), a.head.count
                a = A.SplitActor(obs.shape[1], head='flow').to(DEV)
                a.load_state_dict(w)
                opt = torch.optim.Adam(a.motion_parameters(), 3e-4)
                opt.load_state_dict(s)
                a.head.count = n if how == 'saved' else 0
        end.append(torch.cat([p.detach().flatten() for p in a.motion_parameters()]))
    assert torch.equal(end[0], end[1]) and not torch.equal(end[0], end[2]), i


def test_who_left_stands_still():
    """Kind 2 leaves at once: the rows that only it uses do not move afterwards, although Adam has momentum."""
    obs = make(n=128)[1]
    o, k, seed = obs.repeat_interleave(8, 0), A.allotted(128), lambda i: torch.Generator(device=DEV).manual_seed(i)
    a = A.SplitActor(obs.shape[1]).to(DEV)
    with torch.no_grad():
        _, c, x = a.draw(o, seed(3), k)
    adv, w = A.advantage_in_kind(torch.randn(128, 8, device=DEV, generator=seed(5))).reshape(-1), []
    adv = torch.where(k == 2, adv, adv * 1e-9)
    kl, real = a.head.kl, []
    a.head.kl = lambda p, q, k_, z=None: torch.where(k_ == 2, .12, .001)        # as if kind 2 had reached its limit after the first step
    opt = torch.optim.Adam(a.motion_parameters(), 1e-3)
    step = opt.step
    opt.step = lambda: (w.append([a.head.shift.bias[2 * A.SIZE:].detach().clone(), a.head.part.weight[2 * A.PARTS:].detach().clone(), a.head.shift.bias[:A.SIZE].detach().clone()]), step())
    i = A.update_each_kind(a, opt, o, k, c, x, adv, epochs=6, gen=seed(4))
    assert i['steps_of_the_kinds'] == [6, 6, 1], i
    assert not torch.equal(w[0][0], w[1][0]) and torch.equal(w[1][0], w[5][0]) and torch.equal(w[1][1], w[5][1]) and not torch.equal(w[1][2], w[5][2])


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f()
            print('passed', n, flush=True)
