"""python tests/test_g.py            groups, first decision, PPO of the rest (torch only, CUDA)"""
import copy
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import far_d5 as D  # noqa: E402
import far_eval as FE  # noqa: E402
import far_g as S  # noqa: E402
import far_train4 as F  # noqa: E402

DEV, K = 'cuda:0', S.K


def make(n=64, **k):
    c = replace(D.settings(n, K, mode='geometric'), **k)
    e = D.tiled(K)(c, DEV, record=True)
    alg, first, ck = S.load(e, S.START)
    return c, e, alg, first, ck


def stream(c, e, alg, first, steps, L=None, spread=0, seed=5):
    """What train() does between two updates."""
    e.gen.manual_seed(seed), torch.manual_seed(seed)
    with torch.inference_mode():
        Q = S.Groups(e, first, c.gamma, spread)
        for _ in range(steps):
            o = e.get_observations()
            if L:
                a = L.act_with(e, o, Q)
            else:
                e.set_global(Q.decide(o, alg.actor.global_dist(o).sample(mode=True)))
                a = alg.actor(e.after_decision(o))
            r, te, _, info = e.step_plan(e.make_plan(a))
            m = Q.after(r, te, info)
            if L:
                L.result(r, te, m)
        if L:
            L.finish(e)
    return Q


def test_first_decision_stands_alone():
    """The copy gives what D4 gives; learning it moves neither its trunk nor anything of the actor, but does move the first decision."""
    c, e, alg, first, _ = make()
    S.frozen(alg, copy.deepcopy(first))
    e.gen.manual_seed(1)
    e.reset(torch.ones(e.N, dtype=torch.bool, device=DEV))
    o = e.get_observations()
    with torch.no_grad():
        assert torch.equal(first.global_dist(o).params(), alg.actor.global_dist(o).params())
    old, act = copy.deepcopy(first.state_dict()), copy.deepcopy(alg.actor.state_dict())
    I = S.Improve(first, c.clip, c.entropy, 1e-4)
    T = {k: v.clone() for k, v in stream(c, e, alg, first, 130).take().items()}
    info = I(T)
    moved = {k for k, v in first.state_dict().items() if not torch.equal(v, old[k])}
    assert moved and all(k.startswith(S.LEARNED) for k in moved), moved
    assert any(k.startswith('head_g') for k in moved) and any(k.startswith('head_k') for k in moved)
    assert all(torch.equal(v, act[k]) for k, v in alg.actor.state_dict().items())
    assert info['logp_moved_since_drawing'] < 1e-4 and info['logp_unmoved_share'] > .999, info
    assert 0 < info['kl_first'] <= 1.5 * S.KL + 1e-6, info


def test_probability_and_starts():
    """8 different draws from the same start, floor included; stored probability = that of the stored parameters; frequencies of the kinds."""
    c, e, alg, first, _ = make(256)
    T = stream(c, e, alg, first, 130).take()
    assert (T['policy'] - T['policy'][:, :1]).abs().max() == 0 and (T['via'] - T['via'][:, :1]).abs().max() == 0
    assert (T['g'][:, 0, 2:] - T['g'][:, 1, 2:]).abs().amax(-1).min() > 0
    from tensordict import TensorDict
    o = TensorDict(dict(policy=T['policy'].flatten(0, 1).clone(), via=T['via'].flatten(0, 1).clone()), batch_size=[T['G'].numel()], device=DEV)
    with torch.no_grad():
        d = first.global_dist(o)
    assert (d.log_prob(T['g'].flatten(0, 1)) - T['logp'].flatten()).abs().max() < 1e-3
    k = T['g'][..., 0].flatten().long()
    assert all(abs(float((k == i).float().mean() - d.lk.exp()[:, i].mean())) < .03 for i in range(4)) and float((k == S.NONE).float().mean()) < .75


def test_return_is_that_of_the_whole_episode():
    """Return of a group lane = discounted return of far_eval for the same start and way; advantage by hand."""
    c, e, alg, first, _ = make()
    T = stream(c, e, alg, first, 1200 // 5 + 12).take()
    n = 64
    W = S.frozen(alg, first)
    e.gen.manual_seed(5), torch.manual_seed(5)                              # the starts of the first round again; the drawn ways are then run by the evaluation
    with torch.inference_mode():
        S.Groups(e, first, c.gamma, 0)
        o = e.get_observations()
    key = {tuple(x.tolist()): i for i, x in enumerate((o['policy'][:n, :30] * 1000).round())}
    row = [(key.get(tuple(x.tolist())), j) for j, x in enumerate((T['policy'][:, 0, :30] * 1000).round())]
    row = [(i, j) for i, j in row if i is not None]
    assert len(row) >= n - 2, len(row)
    g = torch.zeros(n, K, 13, device=DEV)
    for i, j in row:
        g[i] = T['g'][j]
    B, _, _ = S.run(e, 5, [(W, ('take', g[:, b])) for b in range(K)])
    R = torch.stack([b['discounted'] for b in B], 1)
    i, j = (torch.tensor(x) for x in zip(*row))
    d = (R[i] - T['G'].cpu()[j]).abs()
    print("return, differences", d.flatten().quantile(torch.tensor([.5, .9, .95, .99, 1.])), (d > .02).float().mean(), "worst", (d > .02).nonzero()[:8].tolist(), "block share", (d > .02).float().mean(0))
    assert d.max() < 2e-2, d.max()
    a = T['G'][0]
    assert abs(float(S.others(T['G'])[0, 2] - (a[2] - (a.sum() - a[2]) / 7))) < 1e-4


def test_rest_only_learns_from_what_counts():
    """Rows of the PPO = steps of running episodes; no first decision among its global samples; ratios begin at 1; the first decision does not move."""
    c, e, alg, first, ck = make(64, minibatches=2)
    L = S.Rest(alg, c, 1e-5)
    f0 = copy.deepcopy(first.state_dict())
    a0 = copy.deepcopy(alg.actor.state_dict())
    Q = stream(c, e, alg, first, 100, L, spread=30)
    B = L.buf[0]
    assert len(B['a']) == Q.used < Q.total and not bool((B['on'] & B['first']).any()) and bool(B['on'].any()) and bool(B['counts'].all())
    info = L.update()
    assert info['ratio0_local'] < 1e-2 and info['ratio0_global'] < 1e-2, info
    assert all(torch.equal(v, f0[k]) for k, v in first.state_dict().items()) and not all(torch.equal(v, a0[k]) for k, v in alg.actor.state_dict().items())


def test_it_learns():
    """Made-up return: the nearer the first number to .5 the better. The mean moves there, the kinds with it (no way gets less)."""
    c, e, alg, first, _ = make(128)
    I = S.Improve(first, c.clip, c.entropy)
    T = stream(c, e, alg, first, 130).take()
    from tensordict import TensorDict
    o = TensorDict(dict(policy=T['policy'].flatten(0, 1).clone(), via=T['via'].flatten(0, 1).clone()), batch_size=[T['G'].numel()], device=DEV)
    m = []
    for _ in range(25):
        with torch.no_grad():
            d = first.global_dist(o)
            g = d.sample()
            G = torch.where(g[:, 0] >= S.ONE, 5 - 10 * (g[:, 2] - .5).abs(), -5.)
            v = lambda x: x.view(len(T['G']), K, *x.shape[1:]).clone()
        m.append((float((d.mean[:, 0] - .5).abs().mean()), float(d.pi[:, S.NONE].exp().mean())))
        I({**{k: x.clone() for k, x in T.items()}, 'g': v(g), 'logp': v(d.log_prob(g)), 'G': v(G)})
    print('distance', [round(x[0], 2) for x in m[::6]], 'no way', [round(x[1], 2) for x in m[::6]])
    assert m[-1][0] < .7 * m[0][0] and m[-1][1] < m[0][1]


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_') and (len(sys.argv) < 2 or sys.argv[1] in k):
            v(), print('ok', k, flush=True)
