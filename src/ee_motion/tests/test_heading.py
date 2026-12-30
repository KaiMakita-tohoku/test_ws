"""python tests/test_heading.py       yaw that belongs to the direction of travel (heading5.py; torch only, cache/cand_T_N1.pt)"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import candidates as C  # noqa: E402
import heading5 as H  # noqa: E402

if not torch.cuda.is_available():
    C.DEV, load = 'cpu', torch.load
    torch.load = lambda *a, **k: load(*a, **{**k, 'map_location': 'cpu'})


def some(kind, n=48):
    s, c = C.starts('starts_T'), torch.load(C.HERE / 'cache/cand_T_N1.pt', map_location='cpu', weights_only=False)
    i = (c['quick']['kind'] == kind).nonzero()[:n, 0]
    x, z = c['action'][i].to(C.DEV), C.tile(s, (i % 128).to(C.DEV))
    m = C.plan(z, kind, x, False)
    return m, x, lambda q, j=None: (C.over(q, C.tile(z, j) if j is not None else z, q.t[:, kind + 2]) * 100).round() / 100


def test_basis():
    u = torch.linspace(.01, .99, 99, dtype=torch.float64)
    assert (H.basis(u).sum(-1) - 1).abs().max() < 1e-12
    for k in (1, 2, 3):
        d = (H.basis(u + 1e-5, k - 1) - H.basis(u - 1e-5, k - 1)) / 2e-5
        assert (d - H.basis(u, k)).abs().max() < 1e-3 * H.basis(u, k).abs().max(), k


def test_never_backwards_and_the_rest_unchanged():
    for kind in (0, 1, 2):
        m, x, ends = some(kind)
        T0 = m.T.clone()
        for name, y in dict(P1=H.Follows(m, ends(m), kind), P2=H.together(m, kind, x, ends)).items():
            assert torch.equal(T0, m.T), 'the given motion was changed'
            i = y.ok.nonzero()[:, 0]
            y = y.pick(i)
            t = (.002 * torch.arange(8000, device=i.device)[None].expand(len(i), -1)).minimum(y.te[:, None] - 1e-4)      # finer than the check inside
            p, v, a, j = y.sample(t)
            f = v[..., 0] * torch.cos(p[..., 3]) + v[..., 1] * torch.sin(p[..., 3])
            assert float(f.min()) > -2e-3, float(f.min())
            assert float(v[..., 3].abs().max()) < H.M.V_LIM[2] * 1.01 and float(a[..., 3].abs().max()) < H.M.A_LIM[2] * 1.01 and float(j[..., 3].abs().max()) < H.M.J_LIM[2] * 1.02
            d = (p[:, 2:, 3] - p[:, :-2, 3]) / .004 - v[:, 1:-1, 3]
            assert float(d.masked_fill(t[:, 2:] >= y.te[:, None] - .01, 0.).abs().max()) < .02
            p0, v0, a0, _ = m.pick(i).sample(torch.zeros(len(i), 1, device=i.device))
            q0, w0, b0, _ = y.sample(torch.zeros(len(i), 1, device=i.device))
            assert max(float((q0 - p0).abs().max()), float((w0 - v0).abs().max()), float((b0 - a0).abs().max())) < 5e-3
            g = y.t[:, kind + 2:kind + 3]
            q, w = y.sample(g)[:2]
            k = m.pick(i).P[:, kind + 2]
            assert float((q[:, 0, :3] - k[:, :3]).abs().max()) < 2e-3 and float((torch.cos(q[:, 0, 3] - k[:, 3])).min()) > .99999 and float(w[:, 0, 3].abs().max()) < 5e-3
            e = y.te[:, None]
            b, a_ = y.sample(e - 1e-5), y.sample(e + 1e-4)
            assert max(float((b[o] - a_[o])[..., 3].abs().max()) for o in range(3)) < 3e-3, 'yaw not C2 at the end'
            assert float(y.finer()[:, 0].max()) < 2e-3
            if name == 'P1':
                assert (y.sample(t)[0][..., :3] - m.pick(i).sample(t)[0][..., :3]).abs().max() == 0
            print('kind', kind, name, 'possible', len(i), 'of', len(x), 'slowest forwards', round(float(f.min()), 4))


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(), print('ok', k)
