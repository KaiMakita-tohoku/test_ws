"""python tests/test_eighteen.py            the leaving plan of stage 18 (torch only, CUDA, no physics)"""
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import far_d5 as D  # noqa: E402
import far_eighteen as Z  # noqa: E402
import far_sixteen as Y  # noqa: E402
from test_fifteen import play  # noqa: E402
from trajectory import HOLDING, Planner  # noqa: E402

DEV, N = 'cuda:0', 512
LIMIT = (1e-4, 1.8e-3, 1e-3, 1.8e-3, 1e-2, 1.8e-2)                          # place, yaw, speeds, accelerations
c = D.settings(N, 1, mode='geometric')


def watched(env, act=None):
    """Runs R3; act(env): disturbs before a step. -> per step what was planned."""
    rows, old, was = [], env.step_plan, [None]

    def spy(plan):
        prev, ref = env.last_plan, [x.clone() for x in env.ref]
        r = old(plan)
        rows.append(dict(prev=prev, now=env.last_plan, ref=ref, on=env.leave_on.clone(), gave=env.gave.clone(), jump=env.jump.clone(), held=env.was_held.clone(), te=r[1].clone(), end=r[3]['reason'].clone(), kept=env.kept | env.braked, small=getattr(env, 'corrected_leave', env.leave_on & False).clone(), first_step=env.episode_length_buf == 1))
        if act:
            act(env)
        return r
    env.step_plan = spy
    play(env, steps=130)
    return rows


def test_same_until_the_hold():
    a, b = play(Y.env_of(c, None, 1, 'S1b')), play(Z.env_of(c, None, 1, 'S3a1'))
    e = Z.env_of(c, None, 1, 'S3a1')
    R = watched(e)
    same = torch.ones(N, dtype=torch.bool, device=DEV)
    n = 0
    for x, y, r in zip(a, b, R):
        same &= ~r['on'] & ~r['te']                                         # first episode, until the first step on the leaving plan
        assert torch.equal(x[0][same], y[0][same]) and torch.equal(x[3][same], y[3][same])
        n += int(same.sum())
    assert n > 5000
    print('steps with the same plans and rewards', n)


def test_goes_on():
    for st in ('S3a0', 'S3a1'):
        R = watched(Z.env_of(c, None, 1, st))
        n, far, small, worst = 0, 0., 0, torch.zeros(8, device=DEV)
        for r in R:
            worst = torch.maximum(worst, r['jump'][~r['first_step']].amax(0)) if bool((~r['first_step']).any()) else worst
            m = r['on'] & ~r['kept']
            if r['prev'] is None or not bool(m.any()):
                continue
            u = torch.full((N, 1), .1, device=DEV)
            d = (Planner.sample(r['prev'], 2 * u)[0] - Planner.sample(r['now'], u)[0])[:, 0, :3].norm(dim=-1)[m]
            n, far, small = n + int(m.sum()), max(far, float(d.max())), small + int(r['small'][m].sum())
        assert n > 1000 and far < (2e-4 if st == 'S3a0' else .02), (n, far)
        assert bool((worst[:6] <= torch.tensor(LIMIT, device=DEV)).all()), worst.tolist()
        assert (small > 0) == (st == 'S3a1')
        print(st, 'steps on the plan', n, 'solved again', small, 'largest change of the next 0.1 s [mm]', round(1000 * far, 3), 'largest jumps', [f'{v:.1e}' for v in worst.tolist()])


def test_given_up_when_needed():
    """The fingers close further than the object allows, the drive is thrown off: the plan is dropped at once, without a jump, and never taken up again in this hold."""
    for what in ('fingers', 'drive'):
        hit = torch.arange(N, device=DEV) % 2 == 0

        def act(e):
            m = hit & e.leave_on
            if what == 'fingers':
                e.back.q = torch.where(m[:, None], e.back.q - .008, e.back.q)
            else:
                e.back.p = torch.where(m[:, None], e.back.p + torch.tensor([.06, 0., 0., 0.], device=DEV), e.back.p)
        R = watched(Z.env_of(c, None, 1, 'S3a1'), act)
        g = sum(int((r['gave'][hit] == 1).sum()) for r in R)
        o = sum(int((r['gave'][~hit] == 1).sum()) for r in R)
        again = sum(int((x['gave'] == 1)[(y['on'])].sum()) for x, y in zip(R, R[1:]))
        worst = torch.stack([r['jump'][~r['first_step']].amax(0) for r in R if bool((~r['first_step']).any())]).amax(0)
        assert g > 50 and o == 0 and again == 0 and bool((worst[:6] <= torch.tensor(LIMIT, device=DEV)).all()), (what, g, o, again, worst.tolist())
        print(what, 'given up', g, 'undisturbed lanes', o)


def test_hold_before_the_candidate():
    """A hold that comes while the plan has not reached the candidate: solved from the state reached to the planned end."""
    e = Z.env_of(c, None, 1, 'S3a1')
    old, n, off = e._through_candidate, [0], [0.]

    def early(local, a, q):
        lp = e.last_plan
        if lp is not None and bool((m := e.commit & e.hist_ok & (lp['T1'] > .35) & (lp['T1'] < .6) & (e.grip.state == 0)).any()):
            e.grip.state[m] = HOLDING
            e.back.q = torch.where(m[:, None], (e.back.q * 0 + (e.scene['d'] / 2)[:, None] - (Z.G.opening(torch.zeros(1, device=DEV)) / 2)), e.back.q)
            end = Planner.sample(lp, (lp['T1'] + lp['T2'])[:, None] - 1e-5)[0][:, 0]
            out = old(local, a, q)
            k = m & e.leave_on & e.corrected_leave
            if bool(k.any()):
                got = Planner.sample(out, (out['T1'] + out['T2'])[:, None] - 1e-5)[0][:, 0]
                off[0] = max(off[0], float((got - end)[k, :3].norm(dim=-1).max()))
                n[0] += int(k.sum())
            return out
        return old(local, a, q)
    e._through_candidate = early
    play(e, steps=60)
    assert n[0] > 20 and off[0] < .06, (n, off)
    print('early holds connected', n[0], 'end moved at most [cm]', round(100 * off[0], 2))


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(), print('ok', k, flush=True)
