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


def collect(e, L, n):
    with torch.inference_mode():
        e.reset(torch.ones(e.N, dtype=torch.bool, device=DEV))
        for k in range(n):
            _, r, d, _ = e.step(L.act(e))
            L.result(r, d)
        L.finish(e)


def test_learning_step():
    """The real sequence of the training, with a noise gain other than 1: one global probability per decision, both ratios and both values start as stored (normalisers
    stand still until the update is over, whole observation before the decision stored), one update reaches all heads."""
    e = env4(512, 'L4', rollout=24, minibatches=2, epochs=2, noise_tau=2., noise_gain=3., g_first=(.1, .45, .45))
    L = D.Learner(D.build4(e, e.cfg, D3G), e.cfg)
    L.actor.train(), L.critic.train()
    seen = 0
    for turn in range(2):                                                   # the second rollout begins in the middle of episodes, with moved normalisers
        collect(e, L, e.cfg.rollout)
        on = torch.stack([b['on'] for b in L.buf])
        assert turn or on[0].all()
        assert .02 < on[1:].float().mean() < .2 and (L.n[on] >= 1).all() and L.n.max() > 9
        for b in L.buf[::5]:
            with torch.no_grad():
                assert (L.local(b['obs'], b['a'])[0] - b['logp']).abs().max() < 2e-2
                G = L.actor.global_dist(b['obs_pre'])
                assert (G.log_prob(b['g']) - b['g_logp'])[b['on']].abs().max() < 1e-2 if b['on'].any() else True
                assert (G.kl_from(b['g_par'])).abs().max() < 1e-3
                assert (L.critic(b['obs'])[:, 0] - b['post']).abs().max() < 1e-2 and (L.critic(b['obs_pre'])[:, 0] - b['pre']).abs().max() < 1e-2
            seen += int((b['obs_pre']['noise'] != b['obs']['noise']).any(-1).sum())
        w, c0 = {k: v.clone() for k, v in L.actor.state_dict().items()}, int(L.actor.obs_normalizer.count)
        s = L.update()
        assert all(math.isfinite(x) for x in s.values()), s
        assert s['ratio0_local'] < 2e-2 and s['ratio0_global'] < 1e-2 and s['value0_global'] < 1e-2, s
        assert s['global_samples'] == int(on.sum()) and int(L.actor.obs_normalizer.count) - c0 == 512 * 24
        ch = {k.split('.')[0] for k, v in L.actor.state_dict().items() if (v - w[k]).abs().max() > 0}
        assert {'head_g', 'head_v', 'head_l', 'head_c', 'mlp', 'g_log_std'} <= ch, ch
    assert seen > 0                                                         # the case that restoring 'via' alone would have missed


def test_floor_for_ways():
    """First decision of the way in: P(way) >= .3 whatever is learned; probability, entropy and KL are those of what is drawn; the mean action asks the learned part; other decisions untouched."""
    n = 4096
    torch.manual_seed(0)
    z = lambda *s: torch.zeros(*s, device=DEV)
    logits = torch.tensor([0., 12., -3., 0.], device=DEV).repeat(n, 1)
    floor = .3 * (torch.arange(n, device=DEV) % 2 == 0).float()
    G = D.GlobalDist(logits, z(n), z(n, 11), z(11) + .4, z(n).bool(), floor=floor)
    p, on = G.lk.exp(), floor > 0
    want = .7 * torch.softmax(torch.tensor([-30., 12., -3., 0.], device=DEV), 0) + .3 * torch.tensor([0., 0., .5, .5], device=DEV)
    assert (p[on] - want).abs().max() < 1e-6 and (p[on][:, D.ONE:].sum(-1) >= .3).all() and torch.equal(G.lk[~on], G.pi[~on]) and (p.sum(-1) - 1).abs().max() < 1e-5
    g = G.sample()
    assert abs(float((g[on, 0] >= D.ONE).float().mean()) - .3) < .04 and (g[~on, 0] == D.NONE).all() and (G.sample(mode=True)[:, 0] == D.NONE).all()
    k = g[:, 0].long()
    x = Normal(z(n, 11), .4).log_prob(g[:, 2:]) * G.USE.to(DEV)[k]
    assert (G.log_prob(g) - (torch.where(on, want[k].log(), torch.log_softmax(G.pi, -1).gather(1, k[:, None])[:, 0]) + (k >= D.ONE) * math.log(.5) + x.sum(-1))).abs().max() < 1e-4
    H = D.GlobalDist(logits * .1, z(n) + .3, z(n, 11) + .1, z(11) + .5, z(n).bool(), floor=floor)
    s = [D.GlobalDist(logits[:1].repeat(400000, 1) * a, z(400000) + b, z(400000, 11) + m, z(11) + sd, z(400000).bool(), floor=z(400000) + .3) for a, b, m, sd in ((1., 0., 0., .4), (.1, .3, .1, .5))]
    y = s[0].sample()
    kl, en = float((s[0].log_prob(y) - s[1].log_prob(y)).mean()), float(-s[0].log_prob(y).mean())
    assert abs(kl - float(H.kl_from(G.params())[0])) < .02 and abs(en - float(G.entropy()[0])) < .02, (kl, float(H.kl_from(G.params())[0]), en, float(G.entropy()[0]))


def _made_up(L, gain_way, slope):
    """Real rollout, made-up returns of the decisions: with a way gain_way + slope * (first number, in deviations), without 0."""
    L.ag = L.ag.clone()
    for t, b in enumerate(L.buf):
        way = b['g'][:, 0] >= D.ONE
        e = (b['g'][:, 2] - b['g_par'][:, 5]) / b['g_par'][:, 5 + D.CONT]
        L.ag[t] = torch.where(b['on'] & way, gain_way + slope * e, 0.)


def test_good_ways_are_learned_although_ways_are_worse():
    """Ways lose 10 on average, those with a large first number less. The numbers move to the better ways while the kind moves away from ways.
    One advantage for both points the same way on average (the loss of 10 is a baseline too), but it drags the ten numbers without effect along: noise. Q - V comes to know
    the loss of 10; without ways there is no loss for the numbers."""
    from copy import deepcopy
    moved = {}
    for split in (True, False):
        torch.manual_seed(2)
        e = env4(512, 'L4', rollout=24, minibatches=2, epochs=4, noise_tau=2., noise_gain=1., g_first=(.1, .45, .45), g_floor=.3, g_split=split)
        L = D.Learner(D.build4(e, e.cfg, D3G), e.cfg, 1e-4)
        L.actor.train(), L.critic.train()
        for turn in range(4):
            collect(e, L, 24)
            b0 = L.buf[0]                                                   # every lane: first decision
            with torch.no_grad():
                G0 = L.actor.global_dist(b0['obs_pre'])
                way = b0['g'][:, 0] >= D.ONE
            _made_up(L, -10., 2.)
            s = L.update()
            with torch.no_grad():
                G1 = L.actor.global_dist(b0['obs_pre'])
            m = ((G1.mean - G0.mean) / G0.std).mean(0)
            d = m[0], m[1:].square().mean().sqrt(), (G1.pi[:, D.ONE:].exp().sum(-1) - G0.pi[:, D.ONE:].exp().sum(-1)).mean()
            moved.setdefault(split, []).append([float(x) for x in d])
            assert s['ratio0_global'] < 1e-2
            if split:
                assert s['surrogate_param'] != 0 and abs(s['adv_type_one'] + 10) < 1.5 and s['n_one'] + s['n_two'] > .25 * 512
        if split:
            with torch.no_grad():
                q = L.critic.over_v(b0['obs_pre'], b0['g'][:, 0].long())
            print('     Q - V with, without a way', float(q[way].mean()), float(q[~way].mean()))
            assert q[way].mean() < -5 and q[~way].mean().abs() < 3
            collect(e, L, 24)                                               # no way chosen: nothing for the numbers
            for b in L.buf:
                b['g'], b['g_two'] = torch.cat((0 * b['g'][:, :1] + D.NONE, b['g'][:, 1:]), -1), torch.stack((b['g_two'][:, 0], 0 * b['g_two'][:, 1]), -1)
            assert L.update()['surrogate_param'] == 0
    print('     change of the first number, of the ten others (rms) [deviations], of P(way), per update; split', moved[True], 'joint', moved[False])
    assert all(x[0] > 0 for x in moved[True]) and sum(x[2] for x in moved[True]) < 0
    clean = {q: sum(x[0] for x in v) / sum(x[1] for x in v) for q, v in moved.items()}
    print('     right number / others', clean)
    assert clean[True] > clean[False]


def test_start_of_stage_9():
    """Only the kind of the first decision and the deviations of the numbers are new; the moments of Adam follow their parameters; the first updates stay small and leave a head of the later
    decisions apart from that of the first one. As many samples per minibatch and steps per transition with 4,096 lanes as with 2,048."""
    import tempfile
    import far_nine as N
    from far_train4 import STAGE8, STAGE9, config
    a, b = config(**STAGE8), config(**STAGE9)
    assert a.num_envs * a.rollout / a.minibatches == b.num_envs * b.rollout / b.minibatches and a.epochs * a.minibatches / (a.num_envs * a.rollout) == b.epochs * b.minibatches / (b.num_envs * b.rollout)
    e = env4(512, 'L4', rollout=24, minibatches=2, epochs=2, **{k: v for k, v in STAGE9.items() if k not in ('num_envs', 'minibatches')}, depart='front', noise_tau=2., noise_gain=1.)
    with tempfile.TemporaryDirectory() as d:
        A, B = N.prepare(dst=Path(d) / 'start.pt', env=e)                   # asserts that nothing else differs
    pa, pb = dict(zip(N.names(A), A.opt.param_groups[0]['params'])), dict(zip(N.names(B), B.opt.param_groups[0]['params']))
    for n, p in pb.items():
        if n in pa and n != 'actor.g_log_std':
            assert torch.equal(p, pa[n]) and torch.equal(B.opt.state[p]['exp_avg'], A.opt.state[pa[n]]['exp_avg']) and torch.equal(B.opt.state[p]['exp_avg_sq'], A.opt.state[pa[n]]['exp_avg_sq'])
        else:
            assert n.startswith('actor.head_k') or n == 'actor.g_log_std'
            assert p not in B.opt.state or not B.opt.state[p]
    B.actor.train(), B.critic.train()
    collect(e, B, 24)
    s = B.update()
    print('     first update: kl', s['kl'], 'largest', s['kl_max'], 'global', s['kl_global'], 'numbers of a way', s['kl_param_given_way'])
    assert s['ratio0_local'] < 1e-2 and s['ratio0_global'] < 1e-2 and s['kl_max'] < .1 and s['kl_global'] < .1


def test_evaluations_are_due():
    """Every mark is evaluated once, within the budget, none left out (they were in stage 7)."""
    from far_train4 import due, review8
    per, marks, n, at = 48 * 2048, [1.25, 2.5, 3.75, 5.], 0, []
    while n + per <= 5_000_000:
        n += per
        if due(n, per, marks):
            at.append((marks.pop(0), n))
    assert not marks and len(at) == 4 and all(0 <= m * 1e6 - x < per for m, x in at), at
    row = lambda g, d, **k: dict(all={**dict(success=.95, violations=0, table_contact=0), **k}, forced={q: dict(gain=g, error=.2, depth=d) for q in ('one', 'two')})
    log = [dict(ratio0_local=1e-4, ratio0_global=0., kl=.01)]
    assert not review8(row(1., -.05), row(-1., 0.), log) and review8(row(-1., -.05), row(-1., 0.), log) and review8(row(1., 0.), row(-1., 0.), log)
    assert review8(row(1., -.05, success=.8), row(-1., 0.), log) and review8(row(1., -.05), row(-1., 0.), [dict(log[0], kl=.2)])


def test_d3g_is_the_ppo_of_rsl_rl():
    """Without the global head, the learner does what the PPO of RSL-RL does (one full batch: same returns, same step, same learning rate)."""
    from far_train import build
    e = env4(256, 'L4', rollout=16, minibatches=1, epochs=2, noise_tau=2., noise_gain=1.)
    A, B = build(e, e.cfg), build(e, e.cfg)
    ck = torch.load(D3G, map_location=DEV, weights_only=False)['alg']
    for x in (A, B):
        x.load(ck, None, True)
        x.optimizer = torch.optim.Adam([*x.actor.parameters(), *x.critic.parameters()], lr=1e-4)
        x.learning_rate = 1e-4
    L = D.Learner(A, e.cfg, 1e-4)
    collect(e, L, 16)
    assert not any(b['on'].any() for b in L.buf)
    with torch.inference_mode():
        last = e.get_observations()
        for b in L.buf:
            B.transition.hidden_states = (None, None)
            B.transition.actions, B.transition.values, B.transition.actions_log_prob = b['a'], b['post'][:, None], b['logp']
            B.transition.distribution_params, B.transition.observations = tuple(b['par'].chunk(2, -1)), b['obs']
            B.transition.rewards, B.transition.dones = b['r'], b['done'].long()
            B.storage.add_transition(B.transition)
            B.transition.clear()
        B.compute_returns(last)
        assert (B.storage.returns[..., 0] - torch.stack([b['post'] for b in L.buf]) - L.al).abs().max() < 1e-3
    L.update(), B.update()
    assert abs(L.lr - B.learning_rate) < 1e-12
    flat_ = lambda P: torch.cat([p.detach().flatten() for p in P])
    for n in ('actor', 'critic'):                                           # relative to the step: Adam blows up rounding errors of single tiny gradients
        x, y, z = flat_(getattr(A, n).parameters()), flat_(getattr(B, n).parameters()), flat_(ck[n + '_state_dict'][k] for k, _ in getattr(A, n).named_parameters())
        q = float((x - y).norm() / (x - z).norm())
        print('     difference / step', n, q)
        assert q < 1e-2 and (x - z).abs().max() > 1e-5, (n, q)


def test_rollout_boundary():
    """A section cut by the end of a rollout ends with the value of the state reached; the rest of it is credited to nobody in the next rollout; nothing passes the
    end of an episode; a probability is counted once."""
    T, N, ga, lg = 12, 3, .9, .8
    r, done, on = torch.ones(T, N, dtype=torch.double), torch.zeros(T, N).bool(), torch.zeros(T, N).bool()
    on[0, 0], on[9, 0] = True, True                                         # lane 0: second section cut after 3 steps
    on[2, 1], done[5, 1], on[6, 1] = True, True, True                        # lane 1: rollout begins inside a section (steps 0, 1); an episode ends at 5
    v, last = torch.zeros(T, N, dtype=torch.double), torch.tensor([7., 7., 7.], dtype=torch.double)
    _, ag, n = D.advantages(r, done, on, v, v, last, ga, .95, lg)
    s = lambda k: sum(ga ** i for i in range(k))
    A9 = s(3) + ga ** 3 * 7
    assert abs(ag[9, 0] - A9) < 1e-9 and abs(ag[0, 0] - (s(9) + ga ** 9 * lg * A9)) < 1e-9
    assert abs(ag[2, 1] - s(4)) < 1e-9 and n[2, 1] == 4                      # nothing of the next episode
    assert (ag[~on] == 0).all() and (n[~on] == 0).all()
    r2 = r.clone()
    r2[6:, 1] += 5
    r2[:2, 1] += 5
    assert D.advantages(r2, done, on, v, v, last, ga, .95, lg)[1][2, 1] == ag[2, 1]
    cut = D.unfinished(done, on)
    assert cut[9, 0] and cut[6, 1] and cut.sum() == 2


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
