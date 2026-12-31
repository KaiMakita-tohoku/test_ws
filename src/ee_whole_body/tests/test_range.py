"""python -m ee_whole_body.tests.test_range     (from src/; GPU, no simulator): range and motion of a pitch chosen by the whole body"""
import math

import torch

from .. import forward as F
from .. import free_pitch as Q

DEV, D = F.DEV, math.pi / 180


def parts(pitch='range'):
    import whole as B
    from ..dynamics import Ground
    R = B.tables.Reach()
    P = F.make(Ground(R.r), R, pitch)
    P.ground = Ground(R.r)
    return P, R


def test_bounds():
    t = (torch.arange(300, device=DEV) * .01)[None]
    lo, hi = F.bounds(Q.SPEC['P2'], t, torch.tensor([100], device=DEV), torch.tensor([130], device=DEV))
    assert abs(float(hi[0, 50]) - 30 * D) < 1e-6 and abs(float(hi[0, 70]) - 5 * D) < 1e-6 and float(lo[0, 160]) == 0. and abs(float(lo[0, 162]) + 30 * D) < 1e-6


def test_pitch_and_lag():
    """The quick pitch of the residual is that of pose.angles; the accelerations beside a link are those of its neighbours."""
    from pose import angles, from_g
    P, R = parts()
    q, s, W, T, _ = R.library('C2', .85, 400)
    x = torch.cat((torch.rand(len(q), 3, device=DEV), s, q + .15 * torch.randn_like(q)), 1)
    want = angles(from_g((P.r.stand(x[:, :3], x[:, 3:5]) @ P.r.arm(x[:, 5:]))[:, :3, :3]))[1]
    level = want.abs() < 60 * D
    assert float((P.pitch(x) - want)[level].abs().max()) < .02, float((P.pitch(x) - want)[level].abs().max())
    N, K = 3, 12
    y = x[:N * K].view(N, K, 10)
    live = torch.arange(K, device=DEV)[None] < torch.tensor([12, 9, 5], device=DEV)[:, None]
    P.lagged(y, live)
    p = P.pitch(y.reshape(-1, 10)).view(N, K)
    a = lambda n, k: float((p[n, k - 1] - 2 * p[n, k] + p[n, k + 1]) / .01)
    m = 0
    for n in range(N):
        L = int(live[n].sum())
        for k in range(L - 1):                                               # link k: knots k, k + 1, k + 2
            b, h = float(P.beside[0][m]), float(P.beside[1][m])
            m += 1
            if k + 2 < L:
                assert abs(b - (a(n, k) if k else a(n, 1))) < 1e-2 * max(1, abs(b)) and abs(h - (a(n, k + 2) if k + 3 < L else a(n, k + 1))) < 1e-2 * max(1, abs(h)), (n, k)
    assert m == len(P.beside[0])


def test_judge():
    """A stored solution with a hand that is tilted by known angles is refused or taken by the range alone."""
    name = 'G_g2_25'
    X = torch.load(Q.HERE / f'cache/bf_{name}.pt', weights_only=False)
    a, b = Q.judge(X['x'], name, 'P1'), Q.judge(X['x'], name, 'P2')
    assert bool((~a['ok'] | b['ok']).all()), 'P1 lies inside of P2'
    others = [k for k in range(14) if k not in (2, 5)]
    assert torch.equal(a['kinds'][:, others], X['kinds'][:, others]), 'all other conditions are those of B-F'
    print('solutions of P0', int(X['ok'].sum()), 'that keep P1', int(a['ok'].sum()), 'P2', int(b['ok'].sum()), 'range P1', int((a['kinds'][:, 2] & X['ok']).sum()), 'range P2', int((b['kinds'][:, 2] & X['ok']).sum()), 'speed, acceleration, jerk of the pitch', (a['pitch_kinds'] & X['ok'][:, None]).sum(0).tolist())


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(), print('ok', n)
