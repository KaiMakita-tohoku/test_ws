"""python tests/test_sixteen.py            rewards of stage 16 (torch only, CUDA, no physics)"""
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import far_d5 as D  # noqa: E402
import far_fifteen as X  # noqa: E402
import far_sixteen as Y  # noqa: E402
from test_fifteen import play  # noqa: E402


def test_only_two_parts_differ():
    c, N = D.settings(512, 1, mode='geometric'), 512
    ref = play(X.env_of(c, None, 1, 'S1'))
    for q, (still, early) in Y.KINDS.items():
        e = Y.env_of(c, None, 1, q)
        R = play(e)
        total, age, seen, closing, ends = torch.zeros(N, device='cuda:0'), torch.zeros(N, device='cuda:0'), 0., 0., 0
        empties = 0.
        for a, b in zip(ref, R):
            assert torch.equal(a[3], b[3]) and torch.equal(a[2], b[2]) and torch.equal(a[5], b[5])     # same plans, same ends
            took = b[1].get('empty')
            assert took is None or (float(took.max()) <= 0 and not bool((took < 0)[(b[5] < 2)].any()))         # never a gain, only in failures
            empties += 0. if took is None else float((took < 0).sum())
            for k in a[1]:
                if k != 'progress' or not still:
                    assert torch.equal(a[1][k], b[1][k]), (q, k)
            closing += float((a[1]['progress'] - b[1]['progress']).abs().sum())
            assert (b[0] - sum(b[1].values())).abs().max() < 1e-4
            seen = max(seen, float(b[1]['early'].max()))
            total += b[1]['early'] * .998 ** age
            age += 1
            assert not bool(b[2].any()) or float(total[b[2]].abs().max()) < 1e-3     # sum 0 at every end, success or failure
            ends += int(b[2].sum())
            total, age = torch.where(b[2], 0., total), torch.where(b[2], 0., age)
        assert ends > 300 and (seen > 1) == early and (closing > 1) == still, (q, ends, seen, closing)
        print(q, 'ends', ends, 'largest early', round(seen, 2), 'approach that differs', round(closing, 1), 'empty closings charged', empties)


def test_nothing_between_beam_and_hold():
    e = Y.env_of(D.settings(512, 1, mode='geometric'), None, 1, 'S1b')
    keep, n = [], 0
    old = e._tick

    def tick(p, ir, got):
        keep.append((e.pot.clone(), e.first_ir.clone(), e.t.clone(), e.was_held.clone()))
        old(p, ir, got)
    e._tick = tick
    play(e, steps=130)
    for a, b in zip(keep, keep[1:]):
        m = (a[1] >= 0) & (a[1] == b[1]) & ~a[3] & ~b[3] & (b[2] > a[2])
        assert torch.equal(a[0][m], b[0][m])
        n += int(m.sum())
    assert n > 1000
    print('ticks between beam and hold', n)


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(), print('ok', k, flush=True)
