"""python tests/test_fifteen.py            rewards of stage 15 (torch only, CUDA, no physics)"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import far_d5 as D  # noqa: E402
import far_fifteen as X  # noqa: E402
import far_flow as W  # noqa: E402
import far_g as S  # noqa: E402

DEV, OUT = 'cuda:0', {}


def play(env, seed=3, steps=130, keep=None):
    """Mean actions of R3 with the wide first decision -> per step reward, parts, lanes that ended, actions."""
    w = W.load(env, X.START)['B']
    f = S.blocks(env, [(w, 'mode')], {})
    env.gen.manual_seed(seed), torch.manual_seed(0)
    env.reset(torch.ones(env.N, dtype=torch.bool, device=DEV))
    R = []
    with torch.inference_mode():
        for _ in range(steps):
            p = f(env)
            r, te, _, i = env.step_plan(p)
            R.append((r.clone(), {k: v.clone() for k, v in i['parts'].items()}, te.clone(), p['c1'].clone(), i.get('reach'), i['reason'].clone()))
            if keep is not None:
                keep.append((env.last_plan, [x.clone() for x in env.ran], {k: v.clone() for k, v in env.scene.items() if torch.is_tensor(v)}))
            env.reset(te)
    return R


def test_s0_is_r3_and_s1_differs_in_one_thing():
    c = D.settings(512, 1, mode='geometric')
    old, s0, s1 = play(W.env_of(c, None, 1, 'R3', record=False, stay=True)), play(X.env_of(c, None, 1, 'S0')), play(X.env_of(c, None, 1, 'S1'))
    n = 0
    for a, b, d in zip(old, s0, s1):
        assert torch.equal(a[0], b[0]) and torch.equal(a[2], b[2]) and torch.equal(a[3], b[3]) and torch.equal(b[3], d[3]) and torch.equal(b[2], d[2])      # rewards of S0 and R3, same ends, same plans in all three
        for k in b[1]:
            if k not in ('in_time', 'in_depth', 'reach'):
                assert torch.equal(b[1][k], d[1][k]), k
        assert float(d[1]['in_time'].abs().sum() + d[1]['in_depth'].abs().sum() + b[1]['reach'].abs().sum()) == 0
        assert (d[0] - (b[0] - b[1]['in_time'] - b[1]['in_depth'] + d[1]['reach'])).abs().max() < 1e-4
        assert (d[1]['reach'] + X.WEIGHT * d[4]['cost']).abs().max() < 1e-6
        n += int(a[2].sum())
    assert n > 300 and sum(float(-d[1]['reach'].sum()) for d in s1) > 10


def test_cost_is_that_of_the_check():
    """Sum over the step = the formula of ee_reachability/reward_check.py at the same moments."""
    from fast import into_table
    lack = lambda f, tau, _: ((tau - f) / tau).clamp_min(0).square()      # reward_check.lack (that module cannot be imported here: modules of the same name)
    from reward_fit import F1
    f1, K = F1(), []
    R = play(X.env_of(D.settings(512, 1, mode='geometric'), None, 1, 'S1'), keep=K, steps=90)
    from trajectory import Planner
    for (r, parts, te, _, q, _), (plan, ran, s) in list(zip(R, K))[::7]:
        t = torch.tensor([.05, .10], device=DEV)
        P = Planner.sample(plan, t[None].expand(512, 2))[0]
        c = 0
        for j, k in enumerate((4, 9)):
            l, y = into_table(P[:, j, :2], P[:, j, 3], s)
            c = c + lack(f1(l, y, P[:, j, 2], 2 * s['half'], s['top']), X.TAU, 'share') * ran[k] * .05
        assert (c - q['cost']).abs().max() < 1e-4


def test_critic_only():
    c = replace(X.settings(), num_envs=256, rollout=4, minibatches=2)
    e = X.env_of(replace(c, mode='geometric'), None, S.K, 'S1', mix=True)
    alg, A, B, L, I = X.begin(e, c)
    e.gen.manual_seed(1), torch.manual_seed(1)
    before = {k: v.clone() for k, v in alg.actor.state_dict().items()}
    value = {k: v.clone() for k, v in alg.critic.state_dict().items()}
    with torch.inference_mode():
        G = W.Half(e, A, B, c.gamma, 0)
        for _ in range(12):
            r, te, _, i = e.step_plan(e.make_plan(L.act_with(e, e.get_observations(), G)))
            L.result(r, te, G.after(r, te, i))
        L.finish(e)
    lr = L.lr
    X.value_only(L)
    assert all(torch.equal(v, alg.actor.state_dict()[k]) for k, v in before.items()) and lr == L.lr
    assert any(not torch.equal(v, alg.critic.state_dict()[k]) for k, v in value.items())


def test_heights_and_starts():
    e = X.env_of(D.settings(8192, 1, mode='geometric'), None, 1, 'S1')
    e.gen.manual_seed(5)
    e.reset(torch.ones(8192, dtype=torch.bool, device=DEV))
    f, known = e.ask(e.ref[0])
    OUT['starts'] = dict(n=8192, height_without_enough_poses=round(float((e.f1.height(e.ref[0][:, 2]) < .999).float().mean()), 4), no_pose_at_all=round(float((e.f1.height(e.ref[0][:, 2]) < .01).float().mean()), 4), below_the_threshold=round(float((f < X.TAU).float().mean()), 4), of_these_for_want_of_data=round(float((~known & (f < X.TAU)).float().sum() / (f < X.TAU).float().sum().clamp_min(1)), 3))
    P = e.ref[0].clone()
    P[:, 2] = 1.4
    f, known = e.ask(P)
    assert float(f.max()) == 0 and not bool(known.any())
    P[:, 2], P[:, :2] = 1., P[:, :2] + 50
    f, known = e.ask(P)
    assert float(f.min()) == 1 and bool(known.all())


def test_no_gain_from_failing():
    """Every moment of the saved motions of R3 (starts 0 - 257): what is still to come, with the cost of F1, against the mildest failure at once (outside, drop: 5; the time left is charged as always)."""
    gamma = .998
    d = torch.load(X.HERE.parent / 'ee_reachability/cache/reward_check.pt', map_location=DEV, weights_only=False)
    s, k = d['S'], d['k']
    ok = k['true_success'] > 0
    t, g = s['t'], gamma ** (s['t'] * 10)
    x = ((X.TAU - s['f']) / X.TAU).clamp_min(0).square() * s['live'] * g * .05
    rest = x.flip(1).cumsum(1).flip(1)
    before = lambda q: (t < k[q][:, None]).float()
    # exit, passage and success are paid after the hold; of the gain for coming nearer nothing is counted
    gain = (k['d_exit'] + k['d_pass'] + k['d_success'])[:, None] * torch.where(t < k['t_hold'][:, None], 1., ((k['time'][:, None] - t) / (k['time'] - k['t_hold'])[:, None].clamp_min(.1)).clamp(0, 1)) + 10 * before('t_hold') * gamma ** (k['t_hold'] * 10)[:, None]
    # the success itself is still to come at every moment
    gain = torch.maximum(gain, k['d_success'][:, None].expand_as(gain))
    jerk = (k['d_jerk'] + k['d_jerk_yaw'])[:, None]                          # all of it, although a part is over
    m = s['live'] & ok[:, None]
    v = gain - X.WEIGHT * rest + jerk + 5 * g
    v = v[m]
    lost = m & ~s['found'][:, None]
    OUT['failing_at_once'] = dict(moments=int(m.sum()), better_than_going_on=round(float((v < 0).float().mean()), 5), in_motions_without_whole_body=round(float(((gain - X.WEIGHT * rest + jerk + 5 * g)[lost] < 0).float().mean()), 5), smallest_advantage_of_going_on=round(float(v.min()), 2), quantile_0_1_percent=round(float(v[:: max(1, len(v) // 10 ** 6)].quantile(.001)), 2))
    assert OUT['failing_at_once']['better_than_going_on'] < .005


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_') and (len(sys.argv) < 2 or sys.argv[1] in k):
            v(), print('ok', k, flush=True)
    print(json.dumps(OUT, indent=1))
    X.OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) < 2:
        json.dump(OUT, open(X.OUT / 'before.json', 'w'), indent=1)
