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


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f()
            print('passed', n, flush=True)
