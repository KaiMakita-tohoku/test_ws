"""python tests/test_flow.py            speed kept through the grasp, noise of running lanes (torch only, CUDA)"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import far_d5 as D  # noqa: E402
import far_eval as FE  # noqa: E402
import far_flow as W  # noqa: E402
import far_g as S  # noqa: E402

DEV = 'cuda:0'


def path(v):
    """[L, 2] velocities every 0.01 s -> kept() with 30 ticks before, 30 until the hold, 50 after."""
    P = torch.cat((torch.zeros(1, 2), torch.cumsum(torch.tensor(v, dtype=torch.float) * .01, 0)))
    P = torch.cat((P, P[-1:].expand(W.RING - len(P), 2)))[None]
    i = lambda x: torch.tensor([x])
    return float(W.kept(P, i(0), i(30), i(60), i(110))[0])


def test_what_counts_as_kept():
    f = lambda a, b, c: [a] * 30 + [b] * 30 + [c] * 50
    even, slow = path(f((.4, 0), (.4, 0), (.4, 0))), path(f((.2, 0), (.2, 0), (.2, 0)))
    assert abs(even - .4) < 1e-3 and abs(slow - .2) < 1e-3
    burst = path([(.2, 0)] * 55 + [(1., 0)] * 10 + [(.2, 0)] * 45)              # fast only at the hold
    assert abs(burst - .2) < 1e-2
    assert path(f((.6, 0), (.6, 0), (.6, 0))[:40] + [(0., 0)] * 12 + [(.6, 0)] * 58) < .02      # a stop of 0.12 s
    assert path(f((.4, 0), (.2, 0), (-.3, 0))) < 1e-3 and path(f((.4, 0), (.1, 0), (-.4, 0))) < 1e-3      # turns back
    assert abs(path([(.4, 0)] * 30 + [(.4 * .866, .2)] * 30 + [(.2, .4 * .866)] * 50) - .4 * .866) < .01      # curve of 60 deg: cos 30


def test_long_way_between_beam_and_hold():
    """Beam long before the hold (stopped the first run of R1): no error, nothing kept."""
    e = W.env_of(D.settings(8, 1, mode='geometric'), None, 1, 'R2')
    e.reset(torch.ones(8, dtype=torch.bool, device=DEV))
    p, no = torch.zeros(8, 4, device=DEV), torch.zeros(8, dtype=torch.bool, device=DEV)
    m = no.clone()
    m[2], late = True, no.clone()
    late[3] = True
    for k in range(1000):
        p = p + .004
        e._tick(p, m if k == 50 else late if k == 660 else no, (m | late) if k == 700 else no)
    torch.cuda.synchronize()
    assert float(e.flow[2]) == 0 and abs(float(e.flow[3]) - .4 * 2 ** .5) < 1e-2


def test_noise_of_running_lanes_stays():
    """A reset of some lanes leaves the noise state of all others alone; a group that begins together shares it."""
    e = D.tiled(S.K)(D.settings(32, S.K, mode='geometric'), DEV)
    e.reset(torch.ones(e.N, dtype=torch.bool, device=DEV))
    e.eps = torch.randn_like(e.eps)
    old, m = e.eps.clone(), torch.zeros(e.N, dtype=torch.bool, device=DEV)
    m[5] = m[32 + 7] = True                                                 # single lanes that have ended
    m[torch.arange(S.K, device=DEV) * 32 + 9] = True                        # a whole group
    e.reset(m)
    assert torch.equal(e.eps[~m], old[~m]) and not bool((e.eps[m] == old[m]).all(-1).all(-1).any())
    g = e.eps.view(S.K, 32, -1)[:, 9]
    assert (g - g[:1]).abs().max() == 0


def test_measured_along_the_episode():
    """v_flow of the environment against the recorded motion; paid once, with success only; reward R0 is the old one."""
    c = D.settings(256, 1, mode='geometric')
    R = {}
    for q in ('R0', 'R1', 'R2'):
        e = W.env_of(c, None, 1, q)
        w = S.frozen(*S.load(e, W.START)[:2])
        P, X = [], None
        tick = e._tick
        e._tick = lambda p, i, g, t=tick, P=P: (P.append(p[:, :2].clone()), t(p, i, g))[1]
        B, _, _ = W.rollout(e, 3, [(w, 'mode')])
        R[q] = (B[0], torch.stack(P, 1).cpu())
    k, P = R['R2']
    ok = k['reason'] == 1
    assert ok.float().mean() > .3
    assert torch.allclose(k['d_flow'] > 0, (k['v_flow'] > 0) & ok) if False else bool(((k['d_flow'] > 0) == ((k['v_flow'] > 0) & ok)).all())
    pay = 2 * (k['v_flow'] / .5).clamp(0, 1) * ok * .998 ** (k['steps'] - 1)
    assert (k['d_flow'] - pay).abs().max() < 1e-3
    for q in ('depth_max', 'jerk_int', 'v_flow'):
        assert torch.equal(R['R0'][0][q], k[q])                             # the reward does not touch the motion
    z, o, t = R['R0'][0], R['R1'][0], k
    assert (o['d_in_depth'] - 2 * z['d_in_depth']).abs().max() < 1e-3 and (o['d_in_time'] - 2 * z['d_in_time']).abs().max() < 1e-3 and (o['d_jerk'] - z['d_jerk']).abs().max() < 1e-3
    assert (o['discounted'] - z['discounted'] - z['d_in_depth'] - z['d_in_time']).abs().max() < 1e-2 and (t['discounted'] - o['discounted'] - t['d_flow']).abs().max() < 1e-2
    n = 0
    for i in ok.nonzero()[:40, 0].tolist():                                 # again from the positions
        a = int(round(float(k['t_ir'][i]) * 100)) - 1
        v = (P[i, 10:] - P[i, :-10]) / .1
        lo = v[max(a - 30, 0):a + 60].norm(dim=-1).amin()
        assert k['v_flow'][i] <= lo + .02
        n += 1
    assert n > 20
    print('v_flow mean', float(k['v_flow'][ok].mean()), 'v_min_grasp', float(k['v_min_grasp'][ok].nanmean()))


def test_half_and_half():
    """Lanes 0 - 3 from the usual, 4 - 7 from the wide distribution; stored probability = that of the own distribution; ways are kept until passed; bound decisions are no samples; both move, trunks do not."""
    import copy
    c = D.settings(96, S.K, mode='geometric', rollout=24)
    e = W.env_of(c, None, S.K, 'R2', record=False, stay=True)
    alg, A, ck = S.load(e, W.START)
    B = W.widened(A)
    L = W.Rest(alg, c, 1e-5)
    I = dict(A=W.Better(A, c.clip, c.entropy, .02, .1), B=W.Better(B, c.clip, c.entropy, .06, .3))
    e.gen.manual_seed(1), torch.manual_seed(1)
    kept = [0, 0]
    with torch.inference_mode():
        Q = W.Half(e, A, B, c.gamma, 0)
        for _ in range(150):
            was, i = e.via_on.clone(), e.bound().clone()
            a = L.act_with(e, e.get_observations(), Q)
            assert bool((e.via_on | ~i).all())                              # no decision takes a way away
            assert not bool((L.buf[-1]['on'] & i).any())
            r, te, _, info = e.step_plan(e.make_plan(a))
            L.result(r, te, Q.after(r, te, info))
        L.finish(e)
    x = Q.take()
    from tensordict import TensorDict
    for net, s in ((A, slice(0, 4)), (B, slice(4, 8))):
        o = TensorDict(dict(policy=x['policy'][:, s].flatten(0, 1).clone(), via=x['via'][:, s].flatten(0, 1).clone()), batch_size=[4 * len(x['G'])], device=DEV)
        with torch.no_grad():
            d = net.global_dist(o)
        assert (d.log_prob(x['g'][:, s].flatten(0, 1)) - x['logp'][:, s].flatten()).abs().max() < 1e-3
        assert torch.allclose(d.std[0], x['par'][:, s].flatten(0, 1)[0, -11:])
    up = x['g'][:, 4:, 1].flatten() > 0
    assert .25 < float(up.float().mean()) < .75
    old = {q: copy.deepcopy(n.state_dict()) for q, n in (('A', A), ('B', B))}
    for q, s in (('A', slice(0, 4)), ('B', slice(4, 8))):
        i = I[q]({k: v[:, s].clone() for k, v in x.items()})
        assert i['kl_since_drawing'] < 1e-3 and i['left_out'] == 0 and abs(i['weight'] - 1) < 1e-3 and 0 < i['kl'] <= 1.5 * I[q].kl + 1e-6, i
        moved = {k for k, v in I[q].first.state_dict().items() if not torch.equal(v, old[q][k])}
        assert moved and all(k.startswith(S.LEARNED) for k in moved)
        j = I[q]({k: v[:, s].clone() for k, v in x.items()})                # the same samples again: now drawn one update ago
        assert j['kl_since_drawing'] > .3 * i['kl'] and j['old_ratio_outside'] > 0 and j['clipped'] < 1
    assert L.update()['ratio0_local'] < 1e-2


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_') and (len(sys.argv) < 2 or sys.argv[1] in k):
            v(), print('ok', k, flush=True)
