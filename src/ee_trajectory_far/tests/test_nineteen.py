"""python tests/test_nineteen.py            the leaving of stage 19 (torch only, CUDA, no physics)"""
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import far_d5 as D  # noqa: E402
import far_eighteen as E  # noqa: E402
import far_nineteen as Z  # noqa: E402
from test_eighteen import LIMIT  # noqa: E402
from test_fifteen import play  # noqa: E402

DEV, N = 'cuda:0', 512
c = D.settings(N, 1, mode='geometric')


def test_present_length_is_s3a():
    a, b = play(E.env_of(c, None, 1, 'S3a1')), play(Z.env_of(c, None, 1))
    worst, n = 0., 0
    same = torch.ones(N, dtype=torch.bool, device=DEV)
    for x, y in zip(a, b):
        d = (x[0] - y[0]).abs()
        worst, n = max(worst, float(d[same].max()) if bool(same.any()) else 0.), n + int(same.sum())
        assert torch.equal(x[2][same], y[2][same])
        same &= ~x[2]
    assert worst < 5e-3 and n > 20000, (worst, n)
    print('first episodes: steps', n, 'largest difference of a reward', worst)


def test_lengths():
    for name, L in Z.LENGTHS.items():
        env, step, R = Z.env_of(c, None, 1, L), None, []
        step = env.step_plan
        got = torch.full((N,), -1., device=DEV)

        def spy(plan):
            was = env.was_held.clone()
            r = step(plan)
            new = env.was_held & ~was & env.commit
            got[new] = env.end()[2][new]
            R.append((env.jump.clone(), env.hist_ok.clone(), env.episode_length_buf == 1, env.leave_on.clone(), env.end()[0].clone(), env.corrected_leave.clone(), r[3]['reason'].clone()))
            return r
        env.step_plan = spy
        play(env, steps=150)
        worst = torch.stack([x[0][~x[2]].amax(0) for x in R if bool((~x[2]).any())]).amax(0)
        g = got[got >= 0]
        assert bool((worst[:6] <= torch.tensor(LIMIT, device=DEV)).all()), (name, worst.tolist())
        moved = max(float((y[4] - x[4])[m, :2].norm(dim=-1).max()) for x, y in zip(R, R[1:]) if bool((m := x[3] & y[3]).any()))
        assert moved < .35, (name, moved)
        if L != 'free':
            assert abs(float(g.median()) - L) < .15, (name, float(g.median()))
        print(name, 'plan left at the hold [s], 10/50/90 %', [round(float(g.quantile(q)), 2) for q in (.1, .5, .9)], 'largest jumps', [f'{v:.0e}' for v in worst[:6].tolist()], 'end moved by one correction at most [cm]', round(100 * moved, 1), 'holds', len(g))


def test_one_calculation():
    """The cost told for an action is the cost of the section that is planned with it: same outputs, stretched by the limits."""
    from trajectory import poly
    env, n, off, stretched, height = Z.env_of(c, None, 1), 0, 0., 0, 0.
    old = env._through_candidate

    def spy(local, a, q):
        nonlocal n, off, stretched, height
        want = E.cost_of(env, a)
        b = a.clone()
        b[:, 2] = -b[:, 2]
        out = old(local, a, q)
        m = (env.how == 1) & ~env.way                                       # with a way of the global decision yaw and direction are not those outputs
        if bool(m.any()):
            u = .05 * torch.arange(1, 81, device=DEV)
            P = poly(out['c2'], torch.minimum(u[None].expand(N, 80), out['T2'][:, None]))[0]
            f = torch.stack([env.ask(P[:, j])[0] for j in range(80)], 1)
            real = 10 * .05 * (((.1 - f) / .1).clamp_min(0).square() * (u[None] <= out['T2'][:, None] + 1e-4)).sum(1)
            off, n, stretched = max(off, float((real - want)[m].abs().max())), n + int(m.sum()), stretched + int(env.stretched[m].sum())
            height = max(height, float((E.cost_of(env, b) - want)[m].abs().max()))
        return out
    env._through_candidate = spy
    play(env, steps=100)
    assert n > 500 and off < 2e-3 and height > .1, (n, off, height)
    print('plans', n, 'largest difference of the cost [points]', round(off, 5), 'stretched', stretched, 'the height output matters by up to', round(height, 2))


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(), print('ok', k, flush=True)
