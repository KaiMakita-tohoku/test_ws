"""python tests/test_decide.py            one owner of the leaving (torch only, CUDA, no physics)"""
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import far_d5 as D  # noqa: E402
import far_decide as Z  # noqa: E402
import far_fifteen as X  # noqa: E402
import far_flow as W  # noqa: E402
import far_g as S  # noqa: E402
from trajectory import wrap  # noqa: E402

DEV, N = 'cuda:0', 1024
c = D.settings(N // 8, 8, mode='geometric')


def world(length=2.):
    env = Z.env_of(c, None, 8, length=length)
    env.gen.manual_seed(3), torch.manual_seed(0)
    return (env, *Z.begin(env, c))


def drive(env, L, G, steps, each=None):
    L.book = Z.Book(env)
    with torch.inference_mode():
        for k in range(steps):
            act = L.act_with(env, env.get_observations(), G)
            pl = env.make_plan(act)
            r, te, _, info = env.step_plan(pl)
            L.book.after(r, te, info, c.gamma)
            if each:
                each(k, act, pl, r, te, info)
            L.result(r, te, G.after(r, te, info))


def test_networks_begin_as_before():
    env, alg, A, B, L, I, leaver = world()
    old = X.begin(Z.env_of(c, None, 8, length=2.), c)[0].actor
    L.leaver, G = leaver, W.Half(env, A, B, c.gamma, 24)
    drive(env, L, G, 40)
    o = L.buf[-1]['obs']
    with torch.no_grad():
        a, b = alg.actor(o), old(o)
        free = o['leave'][:, 0] < .5
        assert torch.equal(a[free], b[free]) and bool(free.any()) and bool((~free).any())                 # before the decision: the same outputs
        d = leaver.dist(o).loc
        way = o['via'][:, Z.WAY] > .5
        assert (d[~way, 0] - b[~way, 14]).abs().max() < 1e-6 and (d[:, 1] - b[:, 15].clamp(-1, 1)).abs().max() < 1e-6 and (d[:, 2] - b[:, 2].clamp(-1, 1)).abs().max() < 1e-6
        x = b.clone()
        x[:, 14:16] = o['leave'][:, 1:3]
        h = alg.actor.mlp(alg.actor.get_latent(o))
        old.via = o['via']
        assert (a[~free, :9] - old._local(h, x[:, 9:])[~free]).abs().max() < 1e-5                           # after it: the old local plan, told the decision
    print('lanes before / after the decision', int(free.sum()), int((~free).sum()))


def test_probabilities():
    env, alg, A, B, L, I, leaver = world()
    L.leaver, G = leaver, W.Half(env, A, B, c.gamma, 24)
    drive(env, L, G, 90)
    Dn = L.book.take()
    from tensordict import TensorDict
    o = TensorDict({k: Dn[k] for k in ('policy', 'via', 'leave')}, batch_size=[len(Dn['G'])], device=DEV)
    with torch.no_grad():
        assert (leaver.dist(o).log_prob(Dn['x']).sum(-1) - Dn['logp']).abs().max() < 1e-4
    worst = 0.
    for b in L.buf[::9]:
        alg.actor(b['obs'], stochastic_output=True)
        worst = max(worst, float((alg.actor.get_output_log_prob(b['a']).view(-1) - b['logp']).abs().max()))
        p = torch.cat(alg.actor.output_distribution_params, -1)
        assert (p - b['par']).abs().max() < 1e-4 and bool((p[:, 14:16] == b['a'][:, 14:16]).all()) and bool((p[:, 31:33] == 1).all())
    with torch.no_grad():                                                   # another decision, stored as given: no change of the ratio by the two entries themselves
        b = L.buf[50]
        alg.actor(b['obs'], stochastic_output=True)
        l0 = alg.actor.get_output_log_prob(b['a'])
        g = b['g'].clone()
        g[:, Z.TURN] += .7
        d = alg.actor.global_dist(b['obs_pre'])
        assert torch.equal(d.log_prob(g), d.log_prob(b['g'])) and torch.isfinite(l0).all()
    assert worst < 1e-4
    print('decisions finished', len(Dn['G']), 'largest log ratio of the 10 Hz head', worst)


def test_one_owner():
    """Other outputs 14, 15 and another turn of the exit in the global decision: the same plan. Another decision: another plan, exactly the one decided."""
    env, alg, A, B, L, I, leaver = world()
    L.leaver, G = leaver, W.Half(env, A, B, c.gamma, 24)
    n, changed, count = 0, 0., torch.zeros(N, device=DEV)
    old, was = env._through_candidate, [env.L_on.clone()]

    def spy(local, a, q):
        nonlocal n, changed
        keep = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in env.__dict__.items() if k in ('commit', 'eta', 'straight_s', 'leave_on', 'seg_T', 'seg_p', 'seg_v', 'gave', 'corrected_leave', 'how', 'stretched', 'was_open', 'asked', 'refused', 'gave_up', 'cand', 'took', 'L')}
        b, r = a.clone(), q.clone()
        b[:, 14:16], r[:, 5:] = -b[:, 14:16], r[:, 5:] + 1.
        x = old(local, b, r)
        for k, v in keep.items():
            setattr(env, k, v)
        y = old(local, a, q)
        assert all(torch.equal(x[k], y[k]) for k in y)
        t = env.how == 1
        if bool(t.any()):
            e = Z.poly(y['c2'], y['T2'][:, None])[1][:, 0]
            head = torch.atan2(e[:, 1], e[:, 0])
            fast = t & (env.L[:, 1] > .05)
            changed = max(changed, float(wrap(head - env.L[:, 0])[fast].abs().max()) if bool(fast.any()) else 0.)
            n += int(t.sum())
        return y
    env._through_candidate = spy

    def each(k, act, pl, r, te, info):
        count.add_((env.L_on & ~was[0]).float())
        assert bool((count <= 1).all()) and not bool((env.commit & ~env.L_on).any())                       # once per episode, no plan without it
        count.mul_((~te).float())
        was[0] = env.L_on & ~te
    drive(env, L, G, 90, each)
    assert n > 1000 and changed < 2e-3, (n, changed)
    print('new plans', n, 'largest difference of the heading [rad]', changed)


def test_observation_is_the_plan():
    env, alg, A, B, L, I, leaver = world()
    L.leaver, G = leaver, W.Half(env, A, B, c.gamma, 24)
    seen = []

    def each(k, act, pl, r, te, info):
        o = env.leave_obs()
        m = env.commit & ~te & (o[:, 7] > .5)                               # on the way out
        if bool(m.any()):
            from far_env import Planner
            LP = env.last_plan
            T = LP['T1'] + LP['T2']
            p, v = (x[:, 0] for x in Planner.sample(LP, (T - 1e-5)[:, None])[:2])
            p = p + v * env.straight_s[:, None]
            d = Z.rot2(-env.back.p[:, 3], (p - env.back.p)[:, :2]) / 2
            seen.append((float((o[m, 8:10] - d[m]).abs().max()), float((o[m, 18] * 3 - (T + env.straight_s - .1)[m]).abs().max()), int(m.sum()), float((o[m, 18] * 3).max())))
    drive(env, L, G, 90, each)
    assert max(s[0] for s in seen) < 1e-4 and max(s[1] for s in seen) < 1e-4 and sum(s[2] for s in seen) > 1000
    print('states on the way out', sum(s[2] for s in seen), 'longest time left [s]', round(max(s[3] for s in seen), 2))


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(), print('ok', k, flush=True)
