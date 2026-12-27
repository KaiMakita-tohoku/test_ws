"""python tests/test_far.py            torch-only tests (CUDA)
python tests/test_far.py physics    PhysX: tracking and IR up to 3 m/s, environments do not touch each other, passing grasps (one Isaac Sim process)"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from far_config import LEVELS, make, replace  # noqa: E402
import far_eval as FE  # noqa: E402
import gripper as G  # noqa: E402
from far_base import Script, route  # noqa: E402
from far_env import FarEnv, REASONS, decode_d2a  # noqa: E402
from map_provider import OracleMap  # noqa: E402
from trajectory import Planner, group_norms, rot2, wrap  # noqa: E402

DEV = 'cuda:0'
rnd = lambda *s: 2 * torch.rand(*s, device=DEV) - 1


def env_of(level='L4', n=1024, **k):
    return FarEnv(make(**{**LEVELS[level], 'mode': 'geometric', 'num_envs': n, 'seed': 3, **k}), DEV, record=True)


def test_starts_all_around():
    e = env_of('L2', 16384)
    i, good = e.start_info(), e.scene['start_ok'] > 0
    assert good.float().mean() > .999
    d, a = i['i_dist'], i['i_side'] * 180 / math.pi
    assert d.min() > .999 and d.max() < 5.001
    share = lambda x, lo, hi, n: torch.histc(x, n, lo, hi) / len(x) * n
    assert (share(d, 1, 5, 8) > .7).all(), share(d, 1, 5, 8)
    assert (share(a, -180, 180, 12) > .75).all() and (share(i['i_yaw'] * 180 / math.pi, -180, 180, 12) > .85).all(), share(a, -180, 180, 12)
    pts = e.points(e.ref[0], torch.full((e.N, 2), G.TRAVEL, device=DEV))
    assert (e.map.sdf(pts[..., :2]).amin(-1)[good] > .019).all()              # no part above the table, whatever the height
    f = env_of('L0', 4096).start_info()
    assert f['i_dist'].max() < 2.001 and f['i_side'].abs().max() * 180 / math.pi < 30.1


def test_moving_starts_up_to_3_m_s():
    e = env_of('L4', 16384)
    v, a, L = e.ref[1], e.ref[2], e.planner.L
    assert (group_norms(v) <= L[:, 0] + 1e-5).all() and v[:, :2].norm(dim=-1).max() > 2.2
    assert (e.planner.brake(*e.ref)[0] <= 1.001).float().mean() > .97          # a stop within the limits exists
    assert e.scene['v_max'].min() >= 1 and e.scene['v_max'].max() > 2.9


def test_exit_is_outside_and_far():
    e = env_of('L2', 8192)
    s = e.scene
    d = (s['region'] - s['obj'][:, :2]).norm(dim=-1)
    ok = e.map.sdf(s['region'][:, None])[:, 0] >= e.cfg.region_sdf - 1e-4
    assert ok.float().mean() > .999 and d.min() > .999 and d.max() < 3.001


def test_intrusion_depth_and_symmetry():
    """Depth equals the distance to the nearest edge, and the cost of the same motion is the same for all four edges."""
    e = env_of('L2', 4, d_s=.02)
    m = OracleMap(torch.zeros(4, 2, device=DEV), torch.tensor([.3, .3 + math.pi / 2, .3 + math.pi, .3 - math.pi / 2], device=DEV), torch.full((4, 2), .4, device=DEV), torch.full((4,), .8, device=DEV), torch.full((4,), .03, device=DEV))
    p = torch.cat((rot2(torch.tensor([.3 + k * math.pi / 2 for k in range(4)], device=DEV), torch.tensor([[-.45, .1]], device=DEV).expand(4, 2)), torch.full((4, 1), .9, device=DEV), torch.tensor([[.3 + k * math.pi / 2] for k in range(4)], device=DEV)), -1)
    x = -m.sdf(e.points(p, torch.full((4, 2), G.TRAVEL, device=DEV))[..., :2])
    tip = G.GripperPoints(DEV).p[:, 0].max()
    assert (x.amax(-1) - (tip - .05)).abs().max() < 1e-4, (x.amax(-1), tip)
    # brute force: distance of points inside to the outline
    q = rnd(4, 500, 2) * .39
    g = rot2(m.yaw.repeat_interleave(500), q.flatten(0, 1)).view(4, 500, 2)
    assert (-m.sdf(g) - (.4 - q.abs()).amin(-1)).abs().max() < 1e-5


def test_actions_respect_the_limits():
    e = env_of('L4')
    c, L, z = e.cfg, e.planner.L, torch.zeros(e.N, 9, device=DEV)
    dec = lambda a: decode_d2a(c, a, e.ref, e.scene['v_max'])
    for a in (rnd(e.N, 9) * 3, z + 1, z - 1):
        d = dec(a)
        assert (group_norms(d['v1']) <= L[:, 0] * (1 + 1e-5)).all() and (d['T'] >= c.t_pred[0] - 1e-5).all() and (d['T'] <= c.t_pred[1] + 1e-5).all()
    # in the TCP frame: the same action turned with the gripper, first the position, then the velocity
    for i, k in ((0, 'p1'), (4, 'v1')):
        a = z.clone()
        a[:, i] = 1.
        x = (dec(a)[k] - dec(z)[k])[:, :2]
        m = (dec(a)['v1'][:, :2].norm(dim=-1) < .9 * e.scene['v_max']) & (x.norm(dim=-1) > 1e-3)
        assert m.any() and wrap(torch.atan2(x[:, 1], x[:, 0]) - e.ref[0][:, 3])[m].abs().max() < 1e-2
    # most random requests are feasible as they are, hardly any plan is rejected
    kept = 0.
    for _ in range(40):
        _, te, _, i = e.step_plan(e.make_plan(.5 * torch.randn(e.N, 9, device=DEV)))
        kept += float((e.kept | e.braked | e.unsafe).float().mean()) / 40
        e.reset(te)
    assert kept < .02, kept


def test_replanning_is_c2_and_the_fallback_is_honest():
    e = env_of('L4', 2048, act_share=1.5, t_pred=(.5, 2.))                  # requests far beyond the limits
    n = dict(kept=0, braked=0, unsafe=0, steps=0, viol=0)
    for _ in range(60):
        ref = [x.clone() for x in e.ref]
        had = e.hist_ok.clone()
        _, te, _, i = e.step_plan(e.make_plan(3 * rnd(e.N, 9)))
        pl = i['plan']
        s0 = Planner.sample(pl, torch.zeros(e.N, 1, device=DEV))
        for x, y, tol in zip(s0, ref, (1e-4, 1e-3, 1e-2)):
            assert (x[:, 0] - y).abs().max() < tol
        # dense check of the executed part: over a limit only where it was reported
        t = torch.linspace(0, .1, 101, device=DEV)[None].expand(e.N, -1)
        ex = torch.stack([(group_norms(x) / e.planner.L[:, None, k]).amax((1, 2)) for k, x in enumerate(Planner.sample(pl, t)[1:])]).amax(0)
        assert ((ex <= 1.02) | e.unsafe).all(), float(ex[~e.unsafe].max())
        assert not (e.kept & ~had).any() and not (e.kept & e.braked).any() and not (e.unsafe & (pl['ratio'] <= 1.001)).any() and ((pl['ratio'] <= 1.001) | e.unsafe).all()
        assert (pl['T1'] + pl['T2'] >= .1 - 1e-4)[e.kept].all()
        for k in ('kept', 'braked', 'unsafe'):
            n[k] += int(getattr(e, k).sum())
        n['steps'] += e.N
        e.reset(te)
    assert n['kept'] > 0 and n['unsafe'] < .02 * n['steps'], n


def test_kept_plan_is_the_same_curve():
    e = env_of('L3', 512)
    a = torch.zeros(e.N, 9, device=DEV)
    a[:, 4], a[:, 8] = .3, 1.                                  # 2 s, moving at its end
    e.step_plan(e.make_plan(a))
    old = e.last_plan
    assert (old['ratio'] <= 1.001).all()
    bad = e.make_plan(a)
    bad['ratio'] = torch.full_like(bad['ratio'], 2.)
    new = e._fallback(bad)
    assert e.kept.all()
    t = torch.linspace(0, 1., 30, device=DEV)[None].expand(e.N, -1)
    for x, y, tol in zip(Planner.sample(old, t + .1), Planner.sample(new, t), (1e-3, 2e-3, 1e-2)):
        assert (x - y).abs().max() < tol


def test_no_truth_in_observation_or_reward():
    e = env_of('L4', 512)
    with torch.inference_mode():
        for _ in range(12):
            e.step_plan(Script.__call__(getattr(e, 'scr', None) or setattr(e, 'scr', Script(e, 'B0')) or e.scr, e))
        o, b = e.observe(), e.back
        b.obj_p, b.obj_v, b.captured, b.contact = b.obj_p + 1, b.obj_v + 1, ~b.captured, b.contact + 5
        e.hold_t, e.was_true, e.max_contact, e.pass_t, e.true_passed = e.hold_t + 1, ~e.was_true, e.max_contact + 9, e.pass_t + 1, ~e.true_passed
        assert torch.equal(o, e.observe())
        # reward and end: other truth, same sensors (the IR reading is given)
        f, g = env_of('L4', 512), env_of('L4', 512)
        g.back.held = lambda: torch.ones(512, dtype=torch.bool, device=DEV)
        g.back.contact_max = g.back.contact_max + 50
        a = rnd(512, 9)
        x, y = f.step_plan(f.make_plan(a)), g.step_plan(g.make_plan(a))
        assert torch.equal(x[0], y[0]) and torch.equal(x[1], y[1])


def test_exit_is_passed_in_motion_and_the_hold_has_to_last():
    e = env_of('L2', 256)
    with torch.inference_mode():
        k = FE.rollout(e, Script(e, 'B3'))
    ok = k['true_success'] > 0
    assert ok.float().mean() > .97 and k['v_at_pass'][ok].median() > .3
    # the object is lost 0.2 s after the passage: no success
    e = env_of('L2', 256)
    h0, seen = e.back.held, torch.zeros(256, device=DEV)

    def held():
        seen.add_(e.true_passed.float())
        return h0() & (seen < 20)
    e.back.held = held
    with torch.inference_mode():
        k = FE.rollout(e, Script(e, 'B3'))
    assert (k['true_pass'] > 0).float().mean() > .9 and k['true_success'].sum() == 0


def test_time_over_and_push_end_the_episode():
    e = env_of('L0', 64, max_time=1.)
    for _ in range(10):
        r, te, tu, i = e.step_plan(e.make_plan(torch.zeros(64, 9, device=DEV)))
    assert te.all() and not tu.any() and (i['reason'] == REASONS.index('timeout')).all() and (i['parts']['fail'] < 0).all()
    e = env_of('L0', 64)                                                    # a finger into the known object
    o = e.grasp_p
    p = torch.cat((o + rot2(torch.zeros(64, device=DEV), torch.tensor([[-.03, .042, 0.]], device=DEV).expand(64, 3)), torch.zeros(64, 1, device=DEV)), -1)
    e.ref = [p, 0 * p, 0 * p]
    e.hist_ok[:] = False
    for k in range(4):                                                      # not at once: the beam may still react
        r, te, _, i = e.step_plan(e.make_plan(torch.zeros(64, 9, device=DEV)))
        assert te.any() == (k == 3) or k == 2
        if te.all():
            break
    assert (i['reason'] == REASONS.index('pushed')).float().mean() > .9, i['reason']


def test_standing_still_earns_nothing():
    e = env_of('L2', 256)
    a = torch.zeros(256, 9, device=DEV)
    tot = 0
    for _ in range(20):
        r, *_ = e.step_plan(e.make_plan(a))
        tot = tot + r
    assert (tot < 0).all()


def test_way_round_the_table():
    e = env_of('L2', 2048)
    o, s = e.grasp_p[:, :2], e.scene
    pre = o + s['edge_n'] * (e.obj_depth + .3)[:, None]
    P, n = route(e.map, e.ref[0][:, :2], pre)
    a = torch.cat((e.ref[0][:, None, :2], P), 1)
    u = torch.linspace(0, 1, 50, device=DEV)[None, :, None]
    lo = torch.stack([e.map.sdf(a[:, i, None] + u * (a[:, i + 1] - a[:, i])[:, None]).amin(-1) for i in range(3)]).amin(0)
    assert (lo > .02).float().mean() > .99 and (n > 1).float().mean() > .3


def _d3(method, n=64):
    from far_train import build
    e = env_of('L3', n, method=method)
    return e, build(e, e.cfg)


def test_d3_probability_belongs_to_the_stored_candidate():
    from torch.distributions import Normal
    for method in ('D3A', 'D3B'):
        e, alg = _d3(method)
        obs, net = e.get_observations(), alg.actor
        torch.nn.init.normal_(net.head_l[-1].weight if hasattr(net.head_l, '__getitem__') else list(net.head_l.parameters())[-2], std=.5)      # local head reacts strongly
        a = alg.act(obs)
        old = alg.transition.actions_log_prob.clone()
        h = net.mlp(net.get_latent(obs))
        s = torch.exp(net.distribution.log_std_param)
        c, l = a[:, 9:], a[:, :9]
        by_hand = Normal(net.head_c(h), s[9:]).log_prob(c).sum(-1) + Normal(net.head_l(torch.cat((h, c), -1)), s[:9]).log_prob(l).sum(-1)
        assert (by_hand - old).abs().max() < 1e-3
        for _ in range(3):                                                  # as in the PPO update: another forward pass draws other candidates
            b = net(obs, stochastic_output=True)
            assert (b[:, 9:] - c).abs().max() > .1
            assert (net.get_output_log_prob(a) - old).abs().max() < 1e-3
            assert (net.output_mean[:, :9] - net.head_l(torch.cat((h, c), -1))).abs().max() < 1e-4
        # the ratio of unchanged weights is 1 (KL 0), the gradient reaches both heads
        p = tuple(x.detach().clone() for x in net.output_distribution_params)
        assert net.get_kl_divergence(alg.transition.distribution_params, p).abs().max() < 1e-4
        net.get_output_log_prob(a).sum().backward()
        assert net.head_c.weight.grad.abs().sum() > 0 and all(q.grad.abs().sum() > 0 for q in net.head_l.parameters())


def test_d3_candidate_changes_the_local_plan_and_ppo_runs():
    e, alg = _d3('D3B', 256)
    obs, net = e.get_observations(), alg.actor
    with torch.no_grad():
        a = net(obs)
        net.replace = lambda c: c + 1.
        b = net(obs)
        net.replace = None
    assert (a[:, 9:] - b[:, 9:]).abs().max() == 0 and (a[:, :9] - b[:, :9]).abs().mean() > 1e-3
    before = {k: v.clone() for k, v in net.state_dict().items()}
    alg.train_mode()
    with torch.inference_mode():
        for _ in range(e.cfg.rollout):
            obs, r, d, ex = e.step(alg.act(obs))
            alg.process_env_step(obs, r, d, {})
        alg.compute_returns(obs)
    loss = alg.update()
    assert all(math.isfinite(v) for v in loss.values()) and any((before[k] - v).abs().max() > 0 for k, v in net.state_dict().items() if 'head' in k)


def test_d3_candidates_are_kept_in_the_world():
    from far_env import decode_candidate
    e = env_of('L3', 2048, method='D3B')
    s, c = e.scene, e.cfg
    q = decode_candidate(c, 2 * rnd(e.N, 7), e.ref[0][:, 3], s)
    l = rot2(-q[:, 3], q[:, :2] - s['obj'][:, :2])
    assert l[:, 0].abs().max() <= c.c_forward + 1e-5 and (l[:, 1].abs() + s['d'] / 2 <= G.opening(G.TRAVEL) / 2 - c.c_side_gap + 1e-5).all()
    z = q[:, 2] - s['top']
    assert (z >= c.grasp_h_min - 1e-5).all() and (z <= (s['h'] - .012).clamp_min(c.grasp_h_min) + 1e-5).all()
    assert (q[:, 4] >= 0).all() and q[:, 4].min() < .01 and (q[:, 6] <= s['v_max'] + 1e-5).all()
    assert torch.histc(q[:, 3], 8, -math.pi, math.pi).min() > 100              # any grasp yaw
    # the gripper turns by 40 deg and the policy compensates: the candidate is the same, no update is counted
    a = rnd(e.N, 16) * .5
    e.make_plan(a)
    old = e.cand.clone()
    e.hist_ok[:] = True
    e.ref[0] = e.ref[0] + torch.tensor([0., 0., 0., .7], device=DEV)
    b = a.clone()
    b[:, [12, 14]] -= .7 / math.pi
    e.make_plan(b)
    assert (e.cand[:, :3] - old[:, :3]).abs().max() < 1e-5 and wrap(e.cand[:, [3, 5]] - old[:, [3, 5]]).abs().max() < 1e-4 and e.cand_upd.max() < 1e-2


def test_near_starts_are_open_empty_and_clear():
    for l in ('L-2', 'L-1'):
        e = env_of(l, 8192)
        s, p = e.scene, e.ref[0]
        i, pts = e.start_info(), e.points(p, torch.full((e.N, 2), G.TRAVEL, device=DEV))
        good = s['start_ok'] > 0
        r = pts - s['obj'][:, None]
        gap = torch.maximum(r[..., :2].norm(dim=-1) - s['d'][:, None] / 2, r[..., 2].abs() - s['h'][:, None] / 2).amin(-1)
        assert good.float().mean() > .999 and (gap[good] > .009).all() and not e.map.hits(pts)[good].any() and (e.grip.state == 0).all()
        assert not G.segment_cylinder(*G.ir_segment(p, torch.full((e.N, 2), G.TRAVEL, device=DEV)), s['obj'], torch.tensor([[0., 0., 1.]], device=DEV).expand(e.N, 3), s['d'] / 2, s['h'])[good].any()
        assert ((-e.map.sdf(pts[..., :2])).amax(-1)[good] <= e.cfg.start_depth + 1e-4).all() and i['i_dist'].min() >= e.cfg.r0[0] - 1e-3
        assert i['i_yaw'].abs().max() * 180 / math.pi <= e.cfg.yaw0 + .1 and torch.histc(p[:, 3], 8, -math.pi, math.pi).min() > 600        # no preferred direction in the world


def test_capture_distance_knows_front_side_and_back():
    e = env_of('L-2', 8, obj_d=(.04, .04))
    f = lambda x, y=0., z=0.: float(e.capture(torch.tensor([[x, y, z]], device=DEV).expand(8, 3))[0])
    assert f(G.IR_X) < 1e-6 and f(.08) < f(.12) and f(.08, .01) < f(.08, .02)
    assert f(.012, .06) > f(.08, .06) - .05 and f(.012, .06) > f(.09) and f(-.09) > f(-.05) and f(.05, .06) > f(.08)
    assert abs(f(.05, .03) - f(.05, -.03)) < 1e-6 and f(.012, 0, .05) > .09


def test_reward_order_near_the_object():
    """Grasping has to be worth more than every failure, even without leaving afterwards; standing still is the worst way to end but knocking is no way out."""
    import far_diag as D
    v = {}
    for m, kw in {'success': {}, 'grasp, stays': dict(leave=False), 'knocks': dict(off=(0, .045, 0)), 'side': dict(dyaw=90)}.items():
        e = env_of('L-2', 128)
        with torch.inference_mode():
            v[m] = float(FE.rollout(e, D.Reach(e, **kw))['discounted'].mean())
    assert v['success'] > v['grasp, stays'] + 5 and v['grasp, stays'] > max(v['knocks'], v['side']) + 2, v


def _commit(e, on=1., **k):
    a = torch.zeros(e.N, 17, device=DEV)
    a[:, 16] = on
    for i, x in k.items():
        a[:, int(i[1:])] = x
    return a


def test_d3g_runs_through_its_candidate():
    e = env_of('L-1', 1024, method='D3G', c_time=(.3, 2.))
    a = _commit(e, a8=.5, a13=-.6, a14=.3, a15=-.2)
    loc = e.make_plan(_commit(e, -1., a8=.5))
    assert not e.commit.any() and loc['single'].all()                       # switch off: the free local plan of D2-A
    pl = e.make_plan(a)
    on = e.commit
    assert on.float().mean() > .5 and (pl['ratio'][on] <= 1.001).all() and (pl['T1'][on] <= e.cfg.c_time[1] + 1e-4).all() and (~pl['single'])[on].all()
    s = Planner.sample(pl, pl['T1'][:, None] - 1e-4)
    q = e.cand
    assert (s[0][:, 0, :3] - q[:, :3])[on].abs().max() < 1e-3 and wrap(s[0][:, 0, 3] - q[:, 3])[on].abs().max() < 1e-2
    want = q[:, 4:5] * torch.stack((torch.cos(q[:, 3]), torch.sin(q[:, 3])), -1)
    assert (s[1][:, 0, :2] - want)[on].abs().max() < 1e-2
    end = Planner.sample(pl, (pl['T1'] + pl['T2'])[:, None] - 1e-4)[1][:, 0, :2]
    assert (end - q[:, 6:7] * torch.stack((torch.cos(q[:, 5]), torch.sin(q[:, 5])), -1))[on].abs().max() < 1e-2      # leaves in motion
    # out of reach: the switch has no effect
    f = env_of('L2', 1024, method='D3G')
    f.make_plan(_commit(f))
    d = f.start_info()['i_dist']
    assert not f.commit[d > 2.2].any()


def test_d3g_is_continuous_and_cannot_put_the_grasp_off():
    e = env_of('L-1', 1024, method='D3G')
    g, used, eta_free = torch.Generator(DEV).manual_seed(1), 0, 0
    for _ in range(40):
        ref, eta, was, st = [x.clone() for x in e.ref], e.eta.clone(), e.commit.clone(), e.grip.state.clone()
        a = .5 * torch.randn(e.N, 17, device=DEV, generator=g)
        a[:, 16] += .8
        pl = e.make_plan(a)
        both = was & e.commit & (st == 0) & (eta > 1e-3)
        assert (pl['T1'] <= eta + e.cfg.c_slack + 1e-3)[both].all()
        used += int(both.sum())
        _, te, _, i = e.step_plan(pl)
        s0 = Planner.sample(i['plan'], torch.zeros(e.N, 1, device=DEV))
        for x, y, tol in zip(s0, ref, (1e-4, 1e-3, 1e-2)):
            assert (x[:, 0] - y).abs().max() < tol
        e.reset(te)
    assert used > 1000


def test_d3g_probability_and_ppo():
    e, alg = _d3('D3G', 256)
    obs, net = e.get_observations(), alg.actor
    a = alg.act(obs)
    old = alg.transition.actions_log_prob.clone()
    net(obs, stochastic_output=True)
    assert a.shape[1] == 17 and (net.get_output_log_prob(a) - old).abs().max() < 1e-3
    alg.train_mode()
    with torch.inference_mode():
        for _ in range(e.cfg.rollout):
            obs, r, d, ex = e.step(alg.act(obs))
            alg.process_env_step(obs, r, d, {})
        alg.compute_returns(obs)
    assert all(math.isfinite(v) for v in alg.update().values())


def test_yaw_count_is_moved_by_full_turns_without_a_change():
    e = env_of('L3', 256)
    e.ref[0][:, 3] = e.back.p[:, 3] = 1.39 * math.pi
    a = torch.zeros(256, 9, device=DEV)
    a[:, 3], a[:, 7] = 1., 1.
    seen = False
    for _ in range(12):
        o0 = e.last_plan
        _, _, _, i = e.step_plan(e.make_plan(a))
        end = Planner.sample(i['plan'], torch.full((256, 1), .1, device=DEV))
        rest = Planner.sample(Planner.rest_of(e.last_plan, .1), torch.zeros(256, 1, device=DEV))
        assert wrap(end[0][:, 0, 3] - e.ref[0][:, 3]).abs().max() < 1e-4 and (rest[0][:, 0] - e.ref[0]).abs().max() < 1e-3 and e.ref[0][:, 3].abs().max() < 1.5 * math.pi
        seen |= bool((end[0][:, 0, 3] - e.ref[0][:, 3]).abs().max() > 6)
    assert seen


def test_levels_do_not_leave_settings_behind():
    from far_train import at_level
    from far_config import asdict
    c = make(**LEVELS['L-2'])
    for l in LEVELS:
        if l != 'L5':
            assert asdict(at_level(c, l, {})) == asdict(make(**LEVELS[l])), l


def test_yaw_and_translation_limits_are_separate():
    a, b = env_of('L0', 256), env_of('L3', 256)
    assert (a.planner.L[:, :, 2] == b.planner.L[:, :, 2]).all() and abs(float(b.planner.L[0, 0, 2]) - math.pi / 2) < 1e-6 and b.planner.L[:, 0, 0].max() > 2.5
    # a large turn asked for slows the translation: how much (reported, not hidden)
    z = torch.zeros(256, 9, device=DEV)
    z[:, 4], z[:, 8] = 1., -1.
    y = z.clone()
    y[:, 3], y[:, 7] = 1., 1.
    assert (b.make_plan(y)['T2'] / b.make_plan(z)['T2']).max() < 2.


def test_motion_statistics():
    dt, T = .01, 400
    t = torch.arange(T, device=DEV) * dt
    v = torch.zeros(3, T, 2, device=DEV)
    v[0, :, 0] = .5                                                         # keeps going
    v[1, :, 0] = torch.where(t < 2.2, .5, -.5)                              # turns back while closing
    v[2, :, 0] = torch.where(t < 1.9, .5, 0.)                               # stops: no direction afterwards
    x = torch.zeros(3, T, 7, device=DEV)
    x[..., :2] = v.cumsum(1) * dt
    x[..., 5] = 1.
    x[..., 3] = torch.where(t < 1., 1., 0.)                                 # yaw ready after 1 s, 0.5 m before the object
    st = torch.where(t < 2., 0, torch.where(t < 2.3, 1, 2)).expand(3, T)
    m = FE.motion(v, x, st, torch.ones(3, T, dtype=torch.bool, device=DEV), dict(t_ir=torch.full((3,), 2., device=DEV)), dt)
    assert m['turn_grasp'][0] < 1 and m['turn_grasp'][1] > 179 and m['turn_grasp'][2].isnan() and m['reversals'].tolist() == [0, 1, 0]
    assert abs(float(m['prep_dist'][0]) - .5) < .02 and abs(float(m['close_time'][0]) - .3) < .02 and m['v_min_grasp'][2] == 0 and m['v_fwd_ir'][0] > .49 and m['v_side_ir'][0] < 1e-6


def test_mixed_lanes():
    """Part of the L4 training lanes start as in L2 and L3; without mix no random number is drawn (evaluation episodes unchanged)."""
    e, f = env_of('L4', 8192, mix=(.2, .3)), env_of('L4', 8192)
    v, w = e.ref[1].norm(dim=-1) > 0, e.scene['v_max']
    assert abs(float((~v & (w == 1)).float().mean()) - .2) < .02 and abs(float((~v & (w > 1)).float().mean()) - .3) < .02 and (e.ref[2].norm(dim=-1)[~v] == 0).all()
    assert (f.ref[1].norm(dim=-1) > 0).float().mean() > .99 and (f.scene['v_max'] == 1).sum() == 0


def test_d3g_starts_as_the_d2a_policy():
    from far_policy import from_d2a
    from far_train import build
    p = Path(__file__).resolve().parents[1] / 'results/stage3/init/model.pt'
    ck = torch.load(p, map_location=DEV, weights_only=False)
    d, g = env_of('L4', 512), env_of('L4', 512, method='D3G')
    old, new = build(d, d.cfg), build(g, g.cfg)
    old.load(ck['alg'], None, True)
    from_d2a(ck, new)
    off = torch.full((512, 1), -1., device=DEV)
    old.eval_mode(), new.eval_mode()
    with torch.inference_mode():
        for _ in range(40):
            o, q = d.get_observations(), g.get_observations()
            a, b = old.actor(o), new.actor(q)
            assert (a - b[:, :9]).abs().max() < 2e-3 * a.abs().max().clamp_min(1) and (old.critic(o) - new.critic(q)).abs().max() < 1e-2 and (b[:, 16] > 0).all()
            r1, r2 = d.step(a)[1], g.step(torch.cat((a, b[:, 9:16], off), -1))[1]
            assert (r1 - r2).abs().max() < 1e-4
    new.train_mode()
    new.actor(q, stochastic_output=True)
    new.actor.get_output_log_prob(b).sum().backward()
    assert all(x.requires_grad and x.grad is not None for x in new.actor.parameters())


def test_jerk_by_phase():
    from trajectory import poly, quintic
    dt, T = .01, 400
    z = torch.zeros(1, 4, device=DEV)
    p1 = torch.tensor([[2., 0, 0, 1.]], device=DEV)
    P, V, A, J = poly(quintic(z, z, z, p1, z, z, torch.tensor([4.], device=DEV)), (torch.arange(T, device=DEV)[None] + 1) * dt)
    st = torch.where(torch.arange(T, device=DEV) < 320, 0, 2)[None]
    m = FE.sections(P, V, A, J, st, torch.ones(1, T, dtype=torch.bool, device=DEV), torch.tensor([[1.5, 0.]], device=DEV), torch.tensor([3.], device=DEV), dt)
    parts = sum(float(m[f's_{q}_int']) for q in ('far', 'approach', 'closing', 'leaving'))
    want = 720 * 4 / 4 ** 5
    assert abs(parts - want) < .03 * want and abs(float(m['s_all_int']) - want) < .03 * want and abs(float(m['s_all_dimless']) - 720) < 25 and abs(float(m['s_all_yaw_dimless']) - 720) < 25
    assert float(m['s_leaving_time']) > .79 and m['far_flips'] == 0 and m['far_bend'] < 1
    assert abs(float(m['need_in'] + m['need_out']) - float((J[0, :300, :3] ** 2).sum() + (J[0, 320:, :3] ** 2).sum()) * dt) < .03 * want      # the curve is already the smoothest one


# ---------------------------------------------------------------- stage 4
def test_departure_along_the_gripper():
    """F1: start velocity and acceleration on the axis of the gripper, first movement from rest too, no step, free afterwards; F0 unchanged."""
    f0, f1 = env_of('L4', 4096), env_of('L4', 4096, depart='front')
    side = lambda x, y: x[:, 0] * -torch.sin(y) + x[:, 1] * torch.cos(y)
    fwd = lambda x, y: x[:, 0] * torch.cos(y) + x[:, 1] * torch.sin(y)
    p, v, a = f1.ref
    assert side(v, p[:, 3]).abs().max() < 1e-5 and side(a, p[:, 3]).abs().max() < 1e-5 and fwd(v, p[:, 3]).min() >= 0 and (side(f0.ref[1], f0.ref[0][:, 3]).abs() > .1).float().mean() > .5
    assert ((f0.ref[0] - p).abs().amax(-1) < 1e-6).float().mean() > .9 and not f0.departing.any()              # the same places
    o = f1.start_info()
    assert (o['i_yaw'].abs() > 2.6).float().mean() > .1                                                           # facing away is included
    e = env_of('L3', 1024, depart='front')
    y0, p0 = e.ref[0][:, 3].clone(), e.ref[0].clone()
    act = torch.zeros(1024, 9, device=DEV)
    act[:, 0], act[:, 1], act[:, 4], act[:, 5] = -.7, .7, -.7, .7                                                 # asks for backwards and left
    left, last = torch.zeros(1024, dtype=torch.bool, device=DEV), [x.clone() for x in e.ref]
    assert e.departing.all()
    for _ in range(14):
        pl = e._depart(e.make_plan(act))
        s = Planner.sample(pl, torch.zeros(1024, 1, device=DEV))
        assert all((x[:, 0] - y).abs().max() < 1e-3 for x, y in zip(s, e.ref))                                    # position, speed, acceleration go on
        was = e.departing.clone()
        e.step_plan(e.make_plan(act))
        d = e.ref[0] - p0
        assert side(d, y0)[was].abs().max() < 1e-4 and fwd(e.ref[1], y0)[was].min() > 0 if was.any() else True
        left |= ~e.departing
    assert left.all() and (side(e.ref[1], y0).abs() > .1).float().mean() > .95                                    # sideways speed afterwards


def _noisy(n=4096, tau=2., **k):
    k = {'noise_gain': 3., **k}
    from far_train import build
    e = env_of('L4', n, method='D3G', noise_tau=tau, depart='front', rollout=8, minibatches=2, **k)
    return e, build(e, e.cfg)


def test_correlated_noise():
    """Autocorrelation and spread of the noise, kept in the world, none near the object; the mean action does not see it."""
    e, _ = _noisy()
    m, s, seen = 0, 0, []
    for _ in range(30):                                                    # the process itself: rho from the observation, fixed gripper
        o = e.get_observations()
        r = o['noise'][:, 4:5]
        x = r * o['noise'][:, :4] + (1 - r ** 2).sqrt() * torch.randn(e.N, 4, device=DEV)
        seen.append((e.eps.flatten(1).clone(), r[:, 0].clone()))
        e.keep_noise(x)
    A, r = torch.stack([x for x, _ in seen]), seen[0][1]
    far, near = r > .95, r == 0
    want = math.exp(-.1 / 2.)
    c = lambda k, m: float((A[0, m] * A[k, m]).mean())
    assert far.sum() > 1000 and abs(c(1, far) - want) < .03 and abs(c(10, far) - want ** 10) < .03 and abs(float(A[-1][far].std()) - 1) < .03
    e.back.p = torch.cat((e.grasp_p + torch.tensor([.45, 0., 0.], device=DEV), e.back.p[:, 3:]), -1)
    assert (e.get_observations()['noise'][:, 4] == 0).all()
    e2, alg = _noisy(256)
    alg.eval_mode()
    o = e2.get_observations()
    q = o.clone()
    q['noise'] = torch.randn_like(q['noise'])
    with torch.inference_mode():
        assert torch.equal(alg.actor(o), alg.actor(q))


def test_correlated_noise_probability():
    """PPO: the stored probability is that of the conditional Gaussian (by hand), the ratio starts at 1, KL at 0; the product over a sequence equals the joint
    density of the correlated noise; tau = 0 gives the old numbers; an update runs."""
    from torch.distributions import MultivariateNormal, Normal
    e, alg = _noisy(512)
    alg.train_mode()
    with torch.no_grad():
        alg.actor.distribution.log_std_param.copy_(torch.linspace(-1.5, -.3, 17, device=DEV))
    obs, S, P, seq = e.get_observations(), alg.actor.distribution.log_std_param.exp().detach(), [], []
    with torch.inference_mode():
        for k in range(8):
            a = alg.act(obs)
            l, n = alg.transition.actions_log_prob.clone(), obs['noise']
            mu = alg.actor._local(alg.actor.h, a[:, 9:])
            sd, mean = S[:9].expand(512, 9).clone(), mu.clone()
            i, r, g = [0, 1, 4, 5], n[:, 4:5], n[:, 5:]
            assert ((g - 1) * (r == 0)).abs().max() == 0 and g.max() == 3
            mean[:, i] += S[i] * g * r * n[:, :4]
            sd[:, i] = S[i] * g * (1 - r ** 2).sqrt()
            hand = Normal(mean, sd).log_prob(a[:, :9]).sum(-1) + Normal(alg.actor.head_c(alg.actor.h), S[9:]).log_prob(a[:, 9:]).sum(-1)
            assert (hand - l.view(-1)).abs().max() < 1e-2, float((hand - l.view(-1)).abs().max())
            assert (alg.actor.drawn - ((a[:, :9] - mu) / S[:9])[:, i] / g).abs().max() < 1e-4
            e.keep_noise(alg.actor.drawn)
            old = [x.clone() for x in alg.transition.distribution_params]
            alg.actor(obs, stochastic_output=True)                          # another draw, then the stored action again
            assert (alg.actor.get_output_log_prob(a).view(-1) - l.view(-1)).abs().max() < 1e-2 and alg.actor.get_kl_divergence(old, alg.actor.output_distribution_params).abs().max() < 1e-4
            obs, r_, d, x = e.step(a)
            x.pop('time_outs')
            alg.process_env_step(obs, r_, d, x)
        alg.compute_returns(obs)
    w = [x.detach().clone() for x in alg.actor.parameters()]
    loss = alg.update()
    assert all(math.isfinite(v) for v in loss.values()) and any((x - y).abs().max() > 0 for x, y in zip(w, alg.actor.parameters()))
    # joint density of the sequence: first value N(0, 1), then the conditionals
    T, r = 12, math.exp(-.1 / 2.)
    x = [torch.randn(200, device=DEV)]
    for _ in range(T - 1):
        x.append(r * x[-1] + math.sqrt(1 - r * r) * torch.randn(200, device=DEV))
    x = torch.stack(x, 1).double()
    t = torch.arange(T, device=DEV).double()
    joint = MultivariateNormal(0 * t, r ** (t[:, None] - t).abs()).log_prob(x)
    assert (joint - Normal(0., 1.).log_prob(x[:, 0]) - Normal(r * x[:, :-1], math.sqrt(1 - r * r)).log_prob(x[:, 1:]).sum(-1)).abs().max() < 1e-6


def test_tail_after_a_success_of_the_proxies():
    """The statistics of the episode do not change; the strict result can only be confirmed later, never without the object."""
    c, keep = env_of('L2', 512), FE.TAIL
    R = []
    try:
        for t in (0, keep):
            FE.TAIL = t
            c.gen.manual_seed(4)
            with torch.inference_mode():
                R.append(FE.rollout(c, Script(c, 'B0')))
    finally:
        FE.TAIL = keep
    a, b = R
    for q in ('time', 'jerk_int', 'depth_max', 'reason', 'return', 'true_at_end', 'turn_grasp', 's_leaving_int'):
        x, y = torch.nan_to_num(a[q]), torch.nan_to_num(b[q])
        assert (x - y).abs().max() <= 1e-4 * y.abs().max().clamp_min(1), q
    assert ((b['true_success'] >= b['true_at_end']).all() and (b['true_success'] > 0).float().mean() > .95 and (b['verdict'][b['reason'] == 1] > 0).all())


def test_straight_baselines_after_the_departure():
    """F1: B0 and B1 lay their straight line once the departure is over (stage 4 laid it at the start and came in up to 50 deg beside the fingers)."""
    for kind in ('B0', 'B1'):
        R = []
        for replan in (False, True):
            c = env_of('L2', 1024, depart='front')
            c.gen.manual_seed(4)
            with torch.inference_mode():
                R.append((FE.rollout(c, Script(c, kind, replan=replan))['true_success'] > 0).float().mean())
        assert R[1] > .97 and R[1] > R[0] + .1, (kind, R)


def test_way_chosen_and_both_discounts():
    """path_choice tells the way round from the way across; the discounted sums belong to their factors; the training gets the factor of the settings."""
    c = env_of('L2', 1024, depart='front')
    K = {}
    for m in ('B1', 'B3'):
        c.gen.manual_seed(4)
        with torch.inference_mode():
            K[m] = FE.rollout(c, Script(c, m))
        assert (K[m]['disc995'] - K[m]['discounted']).abs().max() < 1e-3 and c.cfg.gamma == .995
    b = (K['B1']['i_side'].abs() * 180 / math.pi > 150) & (K['B1']['i_corner'] == 0)
    assert (K['B3']['side_entry'][b] < 60).float().mean() > .9 and (K['B1']['side_entry'][b] > 90).float().mean() > .9
    assert (K['B1']['track'][b][:, 0].norm(dim=-1) - K['B1']['i_dist'][b]).abs().max() < .1 and K['B1']['track'][b][:, 0, 0].max() < 0      # behind: negative x
    from far_train import build
    d = env_of('L4', 8, method='D3G', depart='front', noise_tau=2., noise_gain=3., gamma=.998)
    assert build(d, d.cfg).gamma == .998


# ---------------------------------------------------------------- physics (one process)
def physics():
    from sim import PhysicsBackend
    N = 512
    back = PhysicsBackend(make(**{**LEVELS['L3'], 'num_envs': N, 'seed': 5}))
    out = []

    def check(name, ok, detail=''):
        out.append(bool(ok))
        print('ok  ' if ok else 'FAIL', name, detail, flush=True)
    e = FarEnv(make(**{**LEVELS['L3'], 'num_envs': N, 'seed': 5}), DEV, back, record=True)
    dt = .01
    line = torch.arange(N, device=DEV)
    with torch.inference_mode():
        # 1 free motion up to 3 m/s over 5 m, 1 m above the tables, through the neighbouring environments
        for vm in (1., 2., 3.):
            e.reset(torch.ones(N, dtype=torch.bool, device=DEV))
            T, th = 1.875 * 5 / vm, line * 2 * math.pi / N
            p0 = torch.stack((-2.5 * torch.cos(th), -2.5 * torch.sin(th), 0 * th + 1.8, 0 * th), -1)
            p1 = torch.stack((2.5 * torch.cos(th), 2.5 * torch.sin(th), 0 * th + 1.8, 0 * th + 2.), -1)
            from trajectory import poly, quintic
            z = 0 * p0
            c2 = quintic(p0, z, z, p1, z, z, 0 * th + T)
            back.reset(torch.ones(N, dtype=torch.bool, device=DEV), p0, z, e.scene)
            ep = ev = 0.
            for k in range(1, int(T / dt)):
                p, v, a, _ = (x[:, 0] for x in poly(c2, torch.full((N, 1), k * dt, device=DEV)))
                back.advance(p, v, a, torch.full((N,), G.TRAVEL, device=DEV))
                ep, ev = max(ep, float((back.p - p)[:, :3].norm(dim=-1).max())), max(ev, float((back.v - v)[:, :3].norm(dim=-1).max()))
            check(f'free tracking, peak {vm:.0f} m/s', ep < .003, f'position {1000 * ep:.2f} mm, velocity {ev:.3f} m/s, peak acceleration {5.77 * 5 / T ** 2:.1f} m/s2')
        # 2 environments: drive the grippers at table and object height through the places of the neighbours
        e.reset(torch.ones(N, dtype=torch.bool, device=DEV))
        obj0, hit = back.obj_p.clone(), 0.
        side = torch.where(line % 2 == 0, 1., -1.)
        for k in range(300):
            x = 2.2 + 3.6 * k / 300                                         # 2.2 .. 5.8 m from the own table, the neighbour is 4 m away
            p = torch.stack((0 * side, side * x, e.scene['top'] - .01, 0 * side), -1)
            if k == 0:
                back.reset(torch.ones(N, dtype=torch.bool, device=DEV), p, 0 * p, e.scene)
                obj0 = e.scene['obj'].clone()
            back.advance(p, torch.stack((0 * side, side * 1.2, 0 * side, 0 * side), -1), 0 * p, torch.full((N,), G.TRAVEL, device=DEV))
            hit = max(hit, float(back.F.max()))
        ep = float((back.p - p)[:, :3].norm(dim=-1).max())
        check('neighbouring environments do not touch', hit == 0 and ep < .003 and (back.obj_p - obj0).norm(dim=-1).max() < .003, f'largest contact {hit:.3f} N, position error {1000 * ep:.2f} mm, objects moved {1000 * float((back.obj_p - obj0).norm(dim=-1).max()):.2f} mm')
        # 3 straight pass at constant speed: IR detection, passing grasp by speed (diagnosis of the gripper, no planner)
        rows = []
        for v0 in (.1, .2, .3, .4, .5, .75, 1., 2., 3.):
            e.reset(torch.ones(N, dtype=torch.bool, device=DEV))
            s, o = e.scene, e.grasp_p
            yaw = torch.atan2(-s['edge_n'][:, 1], -s['edge_n'][:, 0])
            d = torch.stack((torch.cos(yaw), torch.sin(yaw), 0 * yaw), -1)
            run = .15
            p = torch.cat((o - run * d, yaw[:, None]), -1)
            vel = torch.cat((v0 * d, 0 * yaw[:, None]), -1)
            back.reset(torch.ones(N, dtype=torch.bool, device=DEV), p, vel, s)
            e.grip.reset(torch.ones(N, dtype=torch.bool, device=DEV))
            tick, mid, ir = torch.zeros(N, dtype=torch.bool, device=DEV), torch.zeros(N, dtype=torch.bool, device=DEV), torch.zeros(N, dtype=torch.bool, device=DEV)
            pp, held = p, torch.zeros(N, device=DEV)
            stop = int((run + .10) / v0 / dt)
            for k in range(1, stop + 80):
                g = min(k, stop)
                x = torch.cat((o + (v0 * g * dt - run) * d, yaw[:, None]), -1)
                back.advance(x, vel * (k <= stop), 0 * p, e.grip.tick(ir, back.q.mean(-1)))
                f = lambda y: G.segment_cylinder(*G.ir_segment(y, back.q), back.obj_p, back.obj_axis, s['d'] / 2, s['h'])
                n1 = f(back.p)
                n2 = n1 | f((back.p + pp) / 2)
                tick, mid, pp, ir = tick | n1, mid | n2, back.p, n2
                if k <= stop:
                    held = torch.where(back.held(), held + 1, 0.)
            rows.append((v0, float(tick.float().mean()), float(mid.float().mean()), float(back.held().float().mean())))
            print(f'     pass at {v0} m/s: IR at the ticks {rows[-1][1]:.3f}, with half ticks {rows[-1][2]:.3f}, held afterwards {rows[-1][3]:.3f}', flush=True)
        check('IR sees the object at every speed', all(r[2] == 1 for r in rows if r[0] <= 1.), str([r[2] for r in rows]))
        # 3b more than one full turn: the yaw joint wraps at 2 pi
        f = FarEnv(make(**{**LEVELS['L3'], 'num_envs': N, 'seed': 5, 'max_time': 25.}), DEV, back, record=True)
        act = torch.zeros(N, 9, device=DEV)
        act[:, 3] = act[:, 7] = torch.where(line % 2 == 0, 1., -1.)
        worst, turned = 0., torch.zeros(N, device=DEV)
        f.cfg = replace(f.cfg, z_hi=9., z_lo=-9.)
        for _ in range(90):
            _, te, _, i = f.step_plan(f.make_plan(act))
            worst = max(worst, float(torch.stack([(x['p'][:, :3] - x['pref'][:, :3]).norm(dim=-1) for x in i['frames']]).max()))
            turned += i['frames'][-1]['v'][:, 3] * .1
        check('turning past 360 deg', worst < .003 and turned.abs().min() > 6.5, f'turned at least {float(turned.abs().min()) * 57.3:.0f} deg, position error {1000 * worst:.2f} mm')
        # 4 whole task by contact only
        for l, m in (('L-2', 'B0'), ('L2', 'B3'), ('L4', 'B3')):
            f = FarEnv(make(**{**LEVELS[l], 'num_envs': N, 'seed': 5}), DEV, back, record=True)
            r = FE.one(FE.rollout(f, Script(f, m)))
            print(FE.line(l, m, r), flush=True)
            check(f'{m} in {l}: grasp, carry and passage by contact only', r['success'][0] > .9, '')
    print(f'{sum(out)}/{len(out)} physics tests passed', flush=True)
    FE.leave(0 if all(out) else 1)


if __name__ == '__main__':
    if 'physics' in sys.argv:
        physics()
    fns = [(k, v) for k, v in list(globals().items()) if k.startswith('test_')]
    bad = 0
    for k, fn in fns:
        torch.manual_seed(0)
        try:
            fn()
            print('ok  ', k)
        except Exception as ex:  # noqa: BLE001
            import traceback
            bad += 1
            t = traceback.extract_tb(ex.__traceback__)[-1]
            print('FAIL', k, type(ex).__name__, str(ex)[:400], t.lineno, t.line)
    print(f'{len(fns) - bad}/{len(fns)} tests passed')
    sys.exit(bad > 0)
