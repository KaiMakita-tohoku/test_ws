"""python tests/test_motion.py       the curves of motion.py (torch only)"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import motion as M  # noqa: E402

DEV = 'cuda:0'
g = torch.Generator(device=DEV).manual_seed(0)
r = lambda *s: 2 * torch.rand(*s, generator=g, device=DEV) - 1


def some(N=400, K=6):
    P = torch.cumsum(torch.cat((.6 * r(N, K, 2) + torch.tensor([.5, 0.], device=DEV), .1 * r(N, K, 1), .4 * r(N, K, 1), .15 * r(N, K, 1)), -1), 1)
    V = torch.cat((.5 * r(N, K, 2) + torch.tensor([.5, 0.], device=DEV), .05 * r(N, K, 1), .2 * r(N, K, 2)), -1)
    return P, V, .5 * r(N, 5), M.limits(torch.full((N,), 2., device=DEV)), torch.ones(N, K - 1, device=DEV)


def test_continuous():
    P, V, a0, L, s = some()
    for zero in (True, False):
        m = M.build(P, V, a0, L, s, zero)
        i = m.ok.nonzero()[:, 0]
        assert len(i) > 150, len(i)
        x = m.pick(i)
        e, b = M.poly(x.c[:, :-1], x.T[:, :-1, None]), M.poly(x.c[:, 1:], 0 * x.T[:, 1:, None])
        j = [float((p - q).abs().amax()) for p, q in zip(e, b)]
        assert max(j[0] / 1e-4, j[1] / 1e-3, j[2] / 1e-2) < 1, j
        t = torch.linspace(0, 1, 2001, device=DEV)[None] * x.t[:, -1:]
        p, v, a, jk = x.sample(t)
        assert float((M.groups(v) / x.L[:, 0][:, None]).max()) < 1.03 and float((M.groups(a) / x.L[:, 1][:, None]).max()) < 1.03 and float((M.groups(jk) / x.L[:, 2][:, None]).max()) < 1.05
        assert (p[:, 0] - P[i, 0]).abs().max() < 1e-4
        h = (t[:, 1] - t[:, 0])[:, None, None]
        assert ((p[:, 2:] - p[:, :-2]) / (2 * h) - v[:, 1:-1]).abs().max() < .02
        print('accelerations', '0' if zero else 'smooth', 'within the limits', len(i), 'of', len(P), 'largest jumps p v a j', [f'{q:.1e}' for q in j], 'median squared jerk', round(float(x.jerk2()[0].median()), 1), 'median time', round(float(x.t[:, -1].median()), 2))


def test_least_jerk():
    """Any other inner accelerations with the same knots and times cost more."""
    P, V, a0, L, s = some()
    m = M.build(P, V, a0, L, s, True)
    A = M.accelerations(P, V, a0, 0 * a0, m.T)
    q = lambda A: sum(M.Motion(P, V, A, m.T, L).jerk2())
    base = q(A)
    for _ in range(5):
        d = torch.zeros_like(A)
        d[:, 1:-1] = .3 * r(*A[:, 1:-1].shape)
        assert bool((q(A + d) >= base * (1 - 1e-4)).all())


def test_replanning_changes_nothing():
    P, V, a0, L, s = some(200)
    m = M.build(P, V, a0, L, s)
    m = M.Motion(P, V, M.accelerations(P, V, a0, 0 * a0, m.T), m.T, L)
    worst = 0.
    for i in range(0, 200, 5):
        x = m.pick(torch.tensor([i], device=DEV))
        t0 = float(x.t[0, -1]) * .37
        y = x
        t, done = 0., 0.
        for _ in range(12):                                                 # every 0.1 s anew
            y = M.again(y, .1)
            done += .1
        u = torch.linspace(0, float(x.t[0, -1]) - done, 50, device=DEV)[None]
        worst = max(worst, float((x.sample(u + done)[0] - y.sample(u.double())[0]).abs().max()))
    assert worst < 5e-3, worst
    print('after 12 replannings the rest differs by at most', worst)


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(), print('ok', k)
