"""python tests/test_d4.py        D4: via states, two time scales (torch only, CUDA)"""
import math
import sys
from pathlib import Path

import torch
from torch.distributions import Bernoulli, Categorical, Normal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from far_config import HERE, LEVELS  # noqa: E402
import far_eval as FE  # noqa: E402
import far_d4 as D  # noqa: E402
from far_env import FarEnv  # noqa: E402
from trajectory import OPEN  # noqa: E402

DEV, D3G = 'cuda:0', HERE / 'results/stage5/D3G_g998/model.pt'


def env4(n=512, level='L4', **k):
    c = D.cfg4(D3G, **{**LEVELS[level], 'mode': 'geometric', 'num_envs': n, 'seed': 3, **k})
    return D.GlobalEnv(c, DEV, record=True)


def test_without_via_states_it_is_d3g():
    """Same weights, no via state: every plan and every episode is that of D3-G."""
    from far_train import load_policy
    e = env4()
    act = D.build4(e, e.cfg, D3G).actor.eval()
    f = FarEnv(e.cfg, DEV, record=True)
    old = load_policy(D3G, f, f.cfg)
    K = []
    for x, fn in ((e, D.policy4(act, choose=lambda q: None)), (e, D.policy4(act)), (f, lambda q: q.make_plan(old(q)))):
        x.gen.manual_seed(5)
        with torch.inference_mode():
            K.append(FE.rollout(x, fn))
    for k in K[:2]:                                                         # also: the untrained global head prefers 'none'
        for q in ('i_key', 'time', 'jerk_int', 'depth_max', 'reason', 'return', 'true_success'):
            assert (k[q] - K[2][q]).abs().max() <= 1e-3 * K[2][q].abs().max().clamp_min(1), q
    assert (K[2]['true_grasp'] >= 0).all() and (K[2]['t_ir'] > 0).float().mean() > .9      # (the torch-only gripper does not hold a passing object: grasps are tested with PhysX)


def _vias(e, two=True, far=1.):
    """Some via states beside the way (not a route round anything)."""
    o, p, z = e.grasp_p[:, :2], e.ref[0][:, :2], torch.zeros(e.N, device=DEV)
    B = e.bearing()
    s = torch.where(torch.arange(e.N, device=DEV) % 2 == 0, 1., -1.)
    u = lambda t: torch.stack((torch.cos(t), torch.sin(t)), -1)
    P = torch.stack((o + far * u(B + s * 1.2), o + .5 * u(B + s * 2.4)), 1)
    V = torch.stack((.8 * u(B + s * 2.6), .4 * u(B + s * 2.4 + math.pi)), 1)
    return P, V, z.long() + (2 if two else 1), z + .7


def test_via_states_are_passed_in_motion():
    """The gripper passes through the states held, at their velocity, without a stop and within the limits; the plan stays the same curve."""
    e = env4(1024, 'L4')
    act = D.build4(e, e.cfg, D3G).actor.eval()
    e.gen.manual_seed(5)
    e.reset(torch.ones(e.N, dtype=torch.bool, device=DEV))
    P, V, n, pace = _vias(e)
    fn, miss, sp, hit, over = D.policy4(act, choose=lambda q: None), [], [], torch.zeros(e.N, device=DEV), 0.
    took = None
    with torch.inference_mode():
        for k in range(140):
            if k == 0:
                e.decide[:] = False
                e.set_via(e.t > -1, P, V, n, pace)
                took = e.via_on.clone()
            i, on = e.via_i.clone(), e.via_on.clone()
            _, te, _, info = e.step_plan(fn(e))
            m = on & (e.via_i > i)
            if m.any():                                                     # nearest of the ten ticks of this step
                d = torch.stack([(f['pref'][:, :2] - P[torch.arange(e.N, device=DEV), i.clamp_max(1)]).norm(dim=-1) for f in info['frames']]).amin(0)[m]
                miss.append(d), hit.add_(m.float())
                v = torch.stack([f['vref'][:, :2] for f in info['frames']])
                sp.append(((v - V[torch.arange(e.N, device=DEV), i.clamp_max(1)][None]).norm(dim=-1)).amin(0)[m])
            used = took & (hit < 2)
            over = max(over, float((torch.stack([f['vref'][:, :2].norm(dim=-1) for f in info['frames']]).amax(0) / e.scene['v_max'])[used].max()) if used.any() else 0.)
            for q in ('jump_p', 'jump_v', 'jump_a'):
                assert e.S[q].max() < 2e-2, (k, q, float(e.S[q].max()))
            if k > 100:
                break
            e.via_on &= ~te
    miss, sp = torch.cat(miss), torch.cat(sp)
    assert took.float().mean() > .9, float(took.float().mean())
    assert (hit[took] == 2).float().mean() > .9, float((hit[took] == 2).float().mean())
    assert miss.quantile(.99) < .02 and sp.quantile(.99) < .1, (float(miss.quantile(.99)), float(sp.quantile(.99)))
    assert over < 1.01, over


def test_via_states_stay_in_the_world_and_can_change():
    e = env4(256, 'L2')
    act = D.build4(e, e.cfg, D3G).actor.eval()
    fn = D.policy4(act, choose=lambda q: None)
    P, V, n, pace = _vias(e)
    ids = e.via_t >= 0
    with torch.inference_mode():
        e.set_via(ids, P, V, n, pace)
        on = e.via_on.clone()
        for k in range(8):
            e.step_plan(fn(e))
        assert torch.equal(e.via_p[on], P[on]) and (e.back.p[:, :2] - e.dep_p)[on].norm(dim=-1).mean() > .05
        o = e.via_obs()
        want = D.rot2(-e.back.p[:, 3], P[:, 0] - e.back.p[:, :2]) / 2
        assert (o[on, 2:4] - want[on].clamp(-2.5, 2.5)).abs().max() < 1e-4  # seen from the gripper it moves, in the world it does not
        P2 = P + torch.tensor([.3, -.4], device=DEV)
        e.set_via(ids, P2, V, n, pace)                                      # change under way: position, velocity, acceleration go on
        for k in range(6):
            e.step_plan(fn(e))
        assert (e.via_p[e.via_on] - P2[e.via_on]).abs().max() == 0
        assert max(float(e.S[q].max()) for q in ('jump_p', 'jump_v', 'jump_a')) < 2e-2 and e.S['unsafe'].max() == 0


def test_when_decisions_are_made():
    e = env4(1024, 'L4')
    act = D.build4(e, e.cfg, D3G).actor.eval()
    e.gen.manual_seed(1), torch.manual_seed(1)
    e.reset(torch.ones(e.N, dtype=torch.bool, device=DEV))
    fn, last, seen, live = D.policy4(act, explore=True), torch.full((e.N,), -99., device=DEV), 0, torch.ones(e.N, dtype=torch.bool, device=DEV)
    assert e.decide.all()
    with torch.inference_mode():
        for k in range(80):
            d, on, held = e.decide.clone(), e.via_on.clone(), e.via_t.clone()
            assert not (d & e.commit).any() and not (d & ~e.phase()).any()
            later = d & (last > -90) & live & ~e.first                      # first: start, or the object has just been taken
            assert (e.t[later] - last[later] >= e.cfg.g_check - .11).all() or e.S['g_out_of_reach'].max() > 0
            d0 = d & on & live & ~e.first
            assert (held[d0] >= e.cfg.g_hold - 1e-3).all()
            last, seen = torch.where(d, e.t, last), seen + int(later.sum())
            _, te, _, _ = e.step_plan(fn(e))
            live &= ~te
            assert not (e.via_on & e.commit).any()
    assert seen > 200
    e = env4(1024, 'L4')                                                    # while via states are held the untrained head mostly keeps them
    P, V, n, pace = _vias(e)
    e.set_via(e.t > -1, P, V, n, pace)
    e.first[:], e.decide[:] = False, True
    with torch.inference_mode():
        p = act.global_dist(e.get_observations()).lk.exp()
    assert p[e.via_on, 0].min() > .9 and p[~e.via_on, 1].min() > .75 if (~e.via_on).any() else p[:, 0].min() > .9


def test_probability_of_global_actions():
    N, dev = 4096, DEV
    torch.manual_seed(0)
    logits, side, mean, std, keep = torch.randn(N, 4, device=dev), torch.randn(N, device=dev), torch.randn(N, 11, device=dev), torch.rand(11, device=dev) + .2, torch.rand(N, device=dev) < .5
    held = torch.rand(N, device=dev) < .3
    d = D.GlobalDist(logits, side, mean, std, keep, held=held)
    g = d.sample()
    k = g[:, 0].long()
    assert not (~keep & (k == 0)).any()
    x = logits.clone()
    x[~keep, 0] = -1e9
    hand = Categorical(logits=x).log_prob(k)
    n = Normal(mean, std).log_prob(g[:, 2:])
    b = Bernoulli(logits=side).log_prob((g[:, 1] > 0).float())
    hand = hand + (k >= 2) * (b + n[:, :4].sum(-1) + n[:, 8] + n[:, 9:].sum(-1) * ~held) + (k == 3) * n[:, 4:8].sum(-1)
    assert (hand - d.log_prob(g)).abs().max() < 1e-3
    h = g.clone()                                                           # numbers without effect do not count
    h[k < 2, 1:] = 3.
    h[k == 2, 6:10] = 3.
    h[held, 11:] = 3.
    assert (d.log_prob(h) - d.log_prob(g)).abs().max() == 0
    # entropy and KL against sampling
    one = lambda q: q[:1].expand(200000, *q.shape[1:])
    d1 = D.GlobalDist(one(logits), one(side), one(mean), std, one(keep | True))
    d2 = D.GlobalDist(one(logits) * .5, one(side) + .3, one(mean) + .1, std * 1.2, one(keep | True))
    s = d1.sample()
    assert abs(float(-d1.log_prob(s).mean() - d1.entropy()[0])) < .02
    assert abs(float((d1.log_prob(s) - d2.log_prob(s)).mean() - d2.kl_from(d1.params())[0])) < .02 and d1.kl_from(d1.params()).abs().max() < 1e-5


def test_advantages_over_sections_of_different_length():
    """Against the formula of the instruction, written out section by section."""
    torch.manual_seed(2)
    T, N, ga, la, lg = 40, 64, .998, .95, .9
    r, done = torch.randn(T, N, dtype=torch.double), torch.rand(T, N) < .05
    on = torch.rand(T, N) < .15
    on[0, ::2] = True
    on[1:] |= done[:-1]                                                     # a new episode begins with a decision
    pre, post, last = torch.randn(T, N, dtype=torch.double), torch.randn(T, N, dtype=torch.double), torch.randn(N, dtype=torch.double)
    al, ag, n = D.advantages(r, done, on, pre, post, last, ga, la, lg)
    for j in range(N):
        for t in range(T):                                                  # local GAE
            a, w = 0., 1.
            for i in range(t, T):
                nv = 0. if done[i, j] else (last[j] if i == T - 1 else post[i + 1, j])
                a += w * (r[i, j] + ga * nv - post[i, j])
                if done[i, j]:
                    break
                w *= ga * la
            assert abs(a - al[t, j]) < 1e-9
        ks = [t for t in range(T) if on[t, j]]
        A = {}
        for q in reversed(range(len(ks))):
            t, R, i = ks[q], 0., 0
            while True:
                R += ga ** i * r[t + i, j]
                i += 1
                if done[t + i - 1, j]:
                    V, A1 = 0., 0.
                    break
                if t + i == T:
                    V, A1 = last[j], 0.
                    break
                if on[t + i, j]:
                    V, A1 = pre[t + i, j], A[t + i]
                    break
            assert n[t, j] == i
            A[t] = R + ga ** i * V - pre[t, j] + ga ** i * lg * A1
            assert abs(A[t] - ag[t, j]) < 1e-9
    assert (ag[~on] == 0).all() and (n[on] > 0).all()


def test_learning_step():
    """One global probability per decision, ratios start at 1 for both kinds of action, one update runs and reaches all heads."""
    c = dict(rollout=24, minibatches=2, epochs=2, noise_tau=2., noise_gain=1.)
    e = env4(512, 'L4', **c)
    alg = D.build4(e, e.cfg, D3G)
    L = D.Learner(alg, e.cfg)
    e.reset(torch.ones(e.N, dtype=torch.bool, device=DEV))
    with torch.inference_mode():
        for k in range(e.cfg.rollout):
            _, r, d, _ = e.step(L.act(e))
            L.buf[-1].update(r=r.clone(), done=d.bool().clone())            # normalisers stay: the ratio has to be exactly 1
        L.finish(e)
        on = torch.stack([b['on'] for b in L.buf])
        assert on[0].all() and .02 < on[1:].float().mean() < .2 and (L.n[on] >= 1).all() and L.n.max() > 9
        for b in L.buf[::5]:
            L.actor(b['obs'], stochastic_output=True)
            assert (L.actor.get_output_log_prob(b['a']).view(-1) - b['logp']).abs().max() < 2e-2
            q = b['obs'].clone()
            q['via'] = b['via_pre']
            G = L.actor.global_dist(q)
            assert (G.log_prob(b['g']) - b['g_logp'])[b['on']].abs().max() < 1e-2 if b['on'].any() else True
            assert (G.kl_from(b['g_par'])).abs().max() < 1e-3
            assert (L.critic(b['obs'])[:, 0] - b['post']).abs().max() < 1e-2
    for b in L.buf:
        for q in b:
            b[q] = b[q].clone()
    w = {k: v.clone() for k, v in L.actor.state_dict().items()}
    s = L.update()
    assert all(math.isfinite(x) for x in s.values()), s
    ch = {k.split('.')[0] for k, v in L.actor.state_dict().items() if (v - w[k]).abs().max() > 0}
    assert {'head_g', 'head_v', 'head_l', 'head_c', 'mlp', 'g_log_std'} <= ch, ch


def test_the_way_sets_the_direction_of_the_grasp():
    """Along a chosen way the plan through the candidate has the yaw and the exit direction of the way; without a way those of D3-G."""
    e = env4(1024, 'L4')
    act = D.build4(e, e.cfg, D3G).actor.eval()
    e.gen.manual_seed(1), torch.manual_seed(1)
    e.reset(torch.ones(e.N, dtype=torch.bool, device=DEV))
    fn, seen, other = D.policy4(act, explore=True, local_noise=False), 0, 0
    with torch.inference_mode():
        for k in range(70):
            _, te, _, _ = e.step_plan(fn(e))
            m = e.commit & e.way & (e.grip.state == OPEN) & ~e.was_held & ~te
            if m.any():
                assert D.wrap(e.cand[m, 3] - e.way_yaw[m]).abs().max() < 1e-3 and D.wrap(e.cand[m, 5] - e.way_exit[m]).abs().max() < 1e-3
            seen, other = seen + int(m.sum()), other + int((e.commit & ~e.way).sum())
            e.reset(te)
    assert seen > 100 and other > 100, (seen, other)


def test_no_truth_and_no_table_in_the_choice():
    """The decision uses object and gripper only; moving the table does not move a via state. The observation does not change with the true object."""
    e = env4(256, 'L4')
    g = torch.cat((torch.full((e.N, 1), 3., device=DEV), torch.ones(e.N, 1, device=DEV), torch.randn(e.N, 11, device=DEV)), -1)
    P = e.decode_global(g)[0]
    keep = {k: e.scene[k].clone() for k in ('centre', 'tyaw', 'half', 'edge_n')}
    e.scene['centre'] += 1.
    e.scene['tyaw'] += 1.
    e.scene['edge_n'] *= -1
    e.map.centre, e.map.yaw = e.scene['centre'], e.scene['tyaw']
    assert torch.equal(P, e.decode_global(g)[0])
    for k, x in keep.items():
        e.scene[k] = x
    e.map.centre, e.map.yaw = keep['centre'], keep['tyaw']
    o = e.via_obs()
    e.back.obj_p = e.back.obj_p + .3
    assert torch.equal(o, e.via_obs())


if __name__ == '__main__':
    T = [(k, f) for k, f in list(globals().items()) if k.startswith('test_') and (len(sys.argv) < 2 or sys.argv[1] in k)]
    bad = 0
    for k, f in T:
        try:
            f()
            print('ok  ', k, flush=True)
        except Exception as x:                                              # noqa: BLE001
            import traceback
            bad += 1
            print('FAIL', k, repr(x)[:400], traceback.format_exc().splitlines()[-3:], flush=True)
    print(f'{len(T) - bad}/{len(T)} tests passed')
