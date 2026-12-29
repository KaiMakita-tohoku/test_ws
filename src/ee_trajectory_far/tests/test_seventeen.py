"""python tests/test_seventeen.py            the look ahead of stage 17 (torch only, CUDA, no physics)"""
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import far_d5 as D  # noqa: E402
import far_seventeen as Z  # noqa: E402
import far_sixteen as Y  # noqa: E402
from test_fifteen import play  # noqa: E402

DEV = 'cuda:0'


def test_only_the_look_ahead_is_added():
    c, N = D.settings(512, 1, mode='geometric'), 512
    ref = play(Y.env_of(c, None, 1, 'S1b'))
    for h in (.5, 2.):
        R = play(Z.env_of(c, None, 1, horizon=h))
        total, age, seen, ends = torch.zeros(N, device=DEV), torch.zeros(N, device=DEV), 0., torch.zeros(8, dtype=torch.long)
        for a, b in zip(ref, R):
            assert torch.equal(a[3], b[3]) and torch.equal(a[2], b[2]) and torch.equal(a[5], b[5])      # same plans, same ends
            assert all(torch.equal(a[1][k], b[1][k]) for k in a[1]) and set(b[1]) - set(a[1]) == {'ahead'}
            assert (b[0] - sum(b[1].values())).abs().max() < 1e-4
            seen = max(seen, float(b[1]['ahead'].abs().max()))
            total += b[1]['ahead'] * .998 ** age
            age += 1
            assert not bool(b[2].any()) or float(total[b[2]].abs().max()) < 1e-3     # sum 0 at every end: success, failure, time over
            ends += torch.bincount(b[5][b[2]], minlength=8).cpu()
            total, age = torch.where(b[2], 0., total), torch.where(b[2], 0., age)
        assert seen > 1 and int(ends.sum()) > 300
        print('horizon', h, 'largest', round(seen, 2), 'ends by reason', ends.tolist())


def test_prediction_is_the_plan():
    """What is said to be planned is what an unchanged plan executes: the next 0.1 s of the plan cost exactly the first two points, if the next plan is the rest of this one."""
    e = Z.env_of(D.settings(512, 1, mode='geometric'), None, 1, horizon=2.)
    e.trail = []
    from trajectory import Planner
    old, n, fill = e.step_plan, 0, 0

    def spy(plan):
        nonlocal n, fill
        P0 = e.rest(2.) if e.last_plan is not None else None
        out = old(plan)
        if P0 is not None:                                                  # kept plans go on as predicted
            P, on = P0
            m = e.kept & on[:, 1] & ~out[1]
            if bool(m.any()):
                Q = Planner.sample(e.last_plan, torch.full((e.N, 1), .1, device=DEV))[0][:, 0]
                assert (Q[m, :3] - P[m, 1, :3]).norm(dim=-1).max() < 2e-3
                n += int(m.sum())
        via = e.via_on & ~e.last_plan['single'] & (e.via_i + 1 >= e.via_n) & ~e.kept & ~e.via_now
        if bool(via.any()):                                                 # nothing behind the last via state
            assert (e.plan_end[via] - (e.last_plan['T1'][via] - .1).clamp_min(0)).abs().max() < 1e-4
            fill += int(via.sum())
        return out
    e.step_plan = spy
    play(e, steps=130)
    print('kept plans compared', n, 'plans that end at a via state', fill)
    c = torch.stack([x['c'] for x in e.trail], 1)
    assert float(c.min()) >= 0 and float(c.max()) <= 1


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(), print('ok', k, flush=True)
