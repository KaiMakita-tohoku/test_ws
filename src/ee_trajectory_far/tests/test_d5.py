"""python tests/test_d5.py            D5: candidates, evaluator (torch only, CUDA)
python tests/test_d5.py physics     the same start and the same candidate in 8 lanes, light collection against far_eval.rollout (Isaac Sim)"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import far_d5 as D  # noqa: E402
import far_eval as FE  # noqa: E402
from far_d4 import CONT, NONE, ONE, TWO, policy4  # noqa: E402

DEV = 'cuda:0'


def env(n=64, blocks=D.K, record=True):
    return D.tiled(blocks)(D.settings(n, blocks, mode='geometric'), DEV, record=record)


def begin(e, seed=3):
    e.gen.manual_seed(seed), torch.manual_seed(0)
    e.reset(torch.ones(e.N, dtype=torch.bool, device=DEV))
    return e.get_observations()


def test_d4_is_loaded_and_stays():
    """Own head of the first decision, deviations, normalisers and Q(s, kind) as in the file; nothing changes while candidates are run."""
    e = env()
    A, C = D.d4(e)
    ck = torch.load(D.MODEL, map_location=DEV, weights_only=False)
    assert ck['transitions'] == 2_359_296 and A.OWN and any(k.startswith('head_k') for k in ck['alg']['actor_state_dict']) and any(k.startswith('kinds') for k in ck['alg']['critic_state_dict'])
    same = lambda: all(torch.equal(v, ck['alg'][q][k]) for m, q in ((A, 'actor_state_dict'), (C, 'critic_state_dict')) for k, v in m.state_dict().items())
    assert same() and not any(p.requires_grad for m in (A, C) for p in m.parameters())
    with torch.inference_mode():
        o = begin(e)
        assert torch.allclose(A.global_dist(o).std[0], ck['alg']['actor_state_dict']['g_log_std'].exp())
        D.gather(e, A, C, 5, 20, 60)
    assert same()


def test_blocks_have_the_same_start():
    e = env()
    A, C = D.d4(e)
    with torch.inference_mode():
        for seed in (1, 2):
            o = begin(e, seed)
            d = A.global_dist(o)
            diff = D.same_starts(e)
            assert max(diff.values()) == 0, diff
            f = lambda x: float((x.view(D.K, 64, -1) - x.view(D.K, 64, -1)[:1]).abs().max())
            assert all(f(x) == 0 for x in (o['policy'], o['via'], o['noise'], e.grasp_p, *e.ref)) and all(f(x) < 1e-5 for x in (d.pi, d.mean, d.side)), [f(x) for x in (d.pi, d.mean, d.side)]
            assert len(e.scene['obj'][:64].unique(dim=0)) == 64
    e = D.GlobalEnv(D.settings(64, 1, mode='geometric'), DEV)                 # the training: every lane its own noise state
    assert e.tiles == 1 and len(e.eps.unique(dim=0)) == 64


def test_candidates():
    """Kinds as ordered, mean actions first (best of 3 is a subset of best of 8), numbers from the deviations of the last model, the choice of the kind plays no part, chance frequencies of the side."""
    e = env(4096, 1)
    A, C = D.d4(e)
    with torch.inference_mode():
        d = A.global_dist(begin(e))
        z, u = D.draws(4096, D.KINDS, 0)
        c = D.propose(d, D.KINDS, D.MEAN, z, u)
        assert D.KINDS[:3] == (NONE, ONE, TWO) and all((c[:, i, 0] == k).all() for i, k in enumerate(D.KINDS))
        m = d.sample(mode=True)
        for i in range(3):
            assert torch.equal(c[:, i, 1:], m[:, 1:])
        s = ((c[:, 3:, 2:] - d.mean[:, None]) / d.std[:, None]).flatten(0, 1)
        assert (s.std(0) - 1).abs().max() < .03 and s.mean(0).abs().max() < .03 and .19 < float(d.std[0, 0]) < .2
        assert abs(float((c[:, 3:, 1] > 0).float().mean() - torch.sigmoid(d.side).mean())) < .02
        h = D.propose(d, D.KINDS, D.MEAN, z, u, .5)
        assert torch.allclose(h[:, 3:, 2:] - d.mean[:, None], .5 * (c[:, 3:, 2:] - d.mean[:, None]), atol=1e-5) and torch.equal(h[..., :2], c[..., :2])


def test_unused_numbers_do_not_count():
    """no way: nothing but the kind; one: nothing of the second via state."""
    e = env(256, 1)
    A, _ = D.d4(e)
    with torch.inference_mode():
        o = begin(e)
        c = D.propose(A.global_dist(o), D.KINDS, D.MEAN, *D.draws(256, D.KINDS, 0))
        X = lambda c: torch.stack([D.describe(e, c[:, i]) for i in range(D.K)], 1)
        a, r = X(c), torch.randn_like(c)
        none, one = c.clone(), c.clone()
        none[:, 0, 1:] = r[:, 0, 1:].sign() * r[:, 0, 1:].abs().clamp_min(.1)
        one[:, 1, 6:10] = r[:, 1, 6:10]
        assert torch.equal(X(none)[:, 0], a[:, 0]) and float(a[:, 0, 3:].abs().max()) == 0 and torch.equal(X(one)[:, 1], a[:, 1])
        for j in (2, 3, 4, 5, 10, 11, 12):                                   # what is used does count
            x = c.clone()
            x[:, 1, j] = x[:, 1, j].clamp(-.5, .5) + .3
            assert (X(x)[:, 1] - a[:, 1]).abs().amax(-1).gt(1e-4).float().mean() > .9, j
        torch.manual_seed(0)
        net, s = D.Evaluator(o['policy'].shape[1], o['via'].shape[1], a.shape[-1]).to(DEV), torch.cat((o['policy'], o['via']), -1)
        assert torch.equal(net(s, X(none))[:, 0], net(s, a)[:, 0]) and torch.equal(net(s, X(one))[:, 1], net(s, a)[:, 1])


def test_only_the_first_decision_is_taken_over():
    """The candidate D4 itself would take gives the episode of D4; a decision later on is never asked."""
    e = env(512, 1)
    A, C = D.d4(e)
    asked = [0, 0]

    def own(env_, o, d, start):
        asked[0] += int(start.sum())
        asked[1] += int((start & ~(env_.first & ~env_.was_held)).sum())
        c = D.propose(d, D.KINDS, D.MEAN, *D.draws(512, D.KINDS, 0))
        return c[torch.arange(512, device=DEV), d.pi[:, NONE:].argmax(-1)]
    R = []
    for fn in (D.acting(A, own), policy4(A)):
        e.gen.manual_seed(4), torch.manual_seed(0)
        with torch.inference_mode():
            R.append(FE.rollout(e, fn))
    assert asked[0] >= 512 and asked[1] == 0
    for q in ('discounted', 'time', 'depth_max', 'jerk_int', 'g_decisions', 'true_success'):
        assert (R[0][q] - R[1][q]).abs().max() <= 1e-3 * R[1][q].abs().max().clamp_min(1), q


def check_return(e, seed=11, exact=0.):
    A, C = D.d4(e)
    n = e.N // e.tiles
    g = torch.Generator(device=DEV).manual_seed(seed + 1)
    z, u = torch.randn(n, D.K, CONT, generator=g, device=DEV), torch.rand(n, D.K, generator=g, device=DEV)
    ch = D.Candidates(A, C, z, u)
    first = {}

    def once(*a):
        x = ch(*a)
        if not first:
            first.update({k: v.clone() for k, v in ch.seen.items()})
        return x
    e.gen.manual_seed(seed), torch.manual_seed(0)
    with torch.inference_mode():
        R = FE.rollout(e, D.acting(A, once))
        torch.manual_seed(0)                                                # the noise state is part of what Q(s, kind) sees
        X, info = D.gather(e, A, C, seed, -1, 400)
    by = lambda x: x.view(D.K, n).transpose(0, 1)
    o = X['place'].argsort()
    assert len(o) == n and info['unfinished_starts_left_out'] == 0 and abs(info['transitions_of_episodes'] / int(R['steps'].sum()) - 1) <= exact, (info, int(R['steps'].sum()))
    for q in ('policy', 'via', 'raw', 'decoded', 'q'):
        assert (X[q][o] - first[q].cpu()).abs().max() < 1e-4, q
    return R, X, o, by


def test_return():
    """The light collection gives the discounted return, success, statistics, turn and lowest speed of far_eval.rollout; waiting lanes add nothing."""
    e = env(128)
    R, X, o, by = check_return(e)
    assert (X['G'][o] - by(R['discounted'])).abs().max() < 2e-2, (X['G'][o] - by(R['discounted'])).abs().max()
    for q in ('depth_max', 'jerk_int', 'time', 'reason', 'v_at_hold'):
        assert (X[q][o] - by(R[q])).abs().max() <= 2e-3 * R[q].abs().max().clamp_min(1), q
    assert torch.equal(X['true_success'][o], by(R['true_success']))
    assert ((X['turn'][o] > 90) == (by(R['turn_grasp']) > 90)).float().mean() > .95      # directions from means of 0.1 s: diagnosis only
    G = sum(R[q] for q in R if q.startswith('d_'))
    assert (G - R['discounted']).abs().max() < 2e-2


def test_groups_follow_each_other():
    """New starts one after the other, each with 8 candidates of its own start, no start twice, budget kept."""
    e = env(64)
    A, C = D.d4(e)
    with torch.inference_mode():
        X, info = D.gather(e, A, C, 7, 150, 400, budget=250 * e.N)
    assert len(X['G']) > 100 and info['simulated'] <= 250 * e.N and info['largest_difference_between_blocks'] < 1e-4, info
    assert len(X['i_key'].unique()) == len(X['i_key']) and (X['raw'][..., 0] == torch.tensor(D.KINDS, dtype=torch.float)).all()
    assert (X['time'] > 0).all() and torch.isfinite(X['G']).all()


def test_loss_of_differences():
    """Centred errors against all pairs written out."""
    q, G = torch.randn(7, 8, dtype=torch.double), torch.randn(7, 8, dtype=torch.double)
    want = 0.
    for b in range(7):
        for i in range(8):
            for j in range(8):
                want += ((q[b, i] - q[b, j]) - (G[b, i] - G[b, j])) ** 2 if i != j else 0.
    want = want / (7 * 8 * 7)
    a = ((q - G) ** 2).mean()
    assert abs(D.loss_of(q, G, 0.) - a) < 1e-12 and abs(D.loss_of(q, G, 1.) - a - want) < 1e-12
    j = D.judge(torch.tensor([[1., 2., 0.], [0., 5., 9.]]), torch.tensor([[3., 1., 2.], [0., 1., 4.]]), torch.tensor([1, 1]))
    assert abs(j['regret'] - 1.) < 1e-6 and j['top1'] == .5 and abs(j['gain_over_Q_of_kind'] - 1.5) < 1e-6 and abs(j['room'] - 2.5) < 1e-6 and abs(j['share_of_room'] - .6) < 1e-3


def test_split_and_inputs():
    """No start and no table in two parts; the evaluator reads the observation before the decision and the candidate only; without the map no column of it has an effect."""
    place = torch.arange(D.SCENES).repeat(5)
    m = D.split(place)
    assert sum(x.long() for x in m).eq(1).all() and not set(place[m[0]].tolist()) & set(place[m[1]].tolist()) and not (set(place[m[0]].tolist()) | set(place[m[1]].tolist())) & set(place[m[2]].tolist())
    e = env(256, 1)
    A, _ = D.d4(e)
    with torch.inference_mode():
        o = begin(e)
        c = D.describe(e, D.propose(A.global_dist(o), D.KINDS, D.MEAN, *D.draws(256, D.KINDS, 0))[:, 2])[:, None]
        s = torch.cat((o['policy'], o['via']), -1)
        cols = D.map_columns(e.layout)
        torch.manual_seed(0)
        net = D.Evaluator(o['policy'].shape[1], o['via'].shape[1], c.shape[-1], cols, True).to(DEV)
        full = D.Evaluator(o['policy'].shape[1], o['via'].shape[1], c.shape[-1]).to(DEV)
        # the table is moved and turned: only columns of the map may change (the depth of the object under the outline is one of them)
        e.scene['centre'], e.scene['tyaw'], e.scene['top'] = e.scene['centre'] + .3, e.scene['tyaw'] + 1., e.scene['top'] + .1
        from map_provider import OracleMap
        e.map = OracleMap(e.scene['centre'], e.scene['tyaw'], e.scene['half'], e.scene['top'], e.scene['thick'])
        e.obj_depth = e.obj_depth + .05
        o2 = e.get_observations()
        ch = (o2['policy'] - o['policy']).abs().amax(0) > 1e-5
        assert ch.any() and set(ch.nonzero()[:, 0].tolist()) <= set(cols), set(ch.nonzero()[:, 0].tolist()) - set(cols)
        cv = ((o2['via'] - o['via']).abs().amax(0) > 1e-5).nonzero()[:, 0].tolist()
        rings = set(range(o['via'].shape[1])[D.RINGS])
        assert cv and set(cv) <= rings and len(rings) == 72
        s2 = torch.cat((o2['policy'], o2['via']), -1)
        assert torch.equal(net(s, c), net(s2, c)) and not torch.equal(full(s, c), full(s2, c))
        # simulator truth: the object is moved after the start
        e.back.obj_p = e.back.obj_p + .3
        o3 = e.get_observations()
        assert torch.equal(o3['via'], o2['via']) and torch.equal(o3['policy'], o2['policy'])


def test_batch_is_single():
    torch.manual_seed(0)
    n = D.Evaluator(20, 90, 25).to(DEV)
    s, c = torch.randn(50, 110, device=DEV), torch.randn(50, 8, 25, device=DEV)
    n.fit(s, torch.randn(50, 8, device=DEV) * 9 + 20)
    q = n(s, c)
    assert max(float((n(s[i:i + 1], c[i:i + 1, j:j + 1]) - q[i, j]).abs()) for i in range(0, 50, 7) for j in range(8)) < 1e-3


def test_the_evaluator_learns_to_choose():
    """Made-up returns that depend on the place of the via state relative to a feature of the start: found from data, on other starts than those learned from."""
    torch.manual_seed(1)
    n = 5 * D.SCENES
    s, c = torch.randn(n, 40, device=DEV), torch.randn(n, 8, 25, device=DEV)
    G = 20 + 5 * s[:, :1] - 3 * (c[..., 4] - s[:, 1:2]).square() + .5 * torch.randn(n, 8, device=DEV)
    X = dict(policy=s[:, :30], via=s[:, 30:], decoded=c, G=G, layout=[('v', 30)], s=s, place=torch.arange(D.SCENES, device=DEV).repeat(5))
    D_, m = X, D.split(X['place'])
    old, D.RINGS = D.RINGS, slice(0, 1)
    try:
        for a in (0., 1.):
            net, info = D.train_one(D_, m, a, False, 0, epochs=60, patience=15)
            with torch.no_grad():
                r = D.judge(net(s[m[2]], c[m[2]]), G[m[2]])
            print('     alpha', a, info['epoch'], r)
            assert r['spearman'] > .8 and r['regret'] < 1.5
    finally:
        D.RINGS = old


def physics():
    sim = D.Sim(256, D.K, D.SIZES)
    e = sim.env()
    R, X, o, by = check_return(e, 13, .01)
    d = (X['G'][o] - by(R['discounted'])).abs()
    print('light collection against rollout (PhysX does not repeat exactly): median', float(d.median()), '95 %', float(d.quantile(.95)), 'means', float(X['G'].mean()), float(R['discounted'].mean()), 'success', float(X['true_success'].mean()), float(R['true_success'].mean()), 'turn', float((X['turn'][o] - by(R['turn_grasp'])).abs().nanmedian()), 'lowest speed', float((X['v_min'][o] - by(R['v_min_grasp'])).abs().nanmedian()), flush=True)
    assert d.median() < .1 and abs(float(X['G'].mean() - R['discounted'].mean())) < .25 and abs(float(X['true_success'].mean() - R['true_success'].mean())) < .01
    B, k = D.run(sim, 21, lambda A, C: D.Candidates(A, C, *D.draws(256, D.KINDS, 1), same=True))
    G = D.G(B)
    print('same candidate in 8 lanes: starts differ by', max(k['differ'].values()), 'spread of the return, median', float((G.amax(1) - G.amin(1)).median()), 'best - mean', float((G.amax(1) - G.mean(1)).mean()), flush=True)
    assert max(k['differ'].values()) == 0 and max(k['obs'].values()) < 1e-3, k['obs']
    print('ok   physics\n1/1 physics tests passed', flush=True)
    FE.leave()


if __name__ == '__main__':
    if sys.argv[1:] == ['physics']:
        physics()
    T = [(k, f) for k, f in list(globals().items()) if k.startswith('test_') and (len(sys.argv) < 2 or sys.argv[1] in k)]
    bad = 0
    for k, f in T:
        try:
            f()
            print('ok  ', k, flush=True)
        except Exception as x:                                              # noqa: BLE001
            import traceback
            bad += 1
            print('FAIL', k, repr(x)[:500], traceback.format_exc().splitlines()[-4:], flush=True)
    print(f'{len(T) - bad}/{len(T)} tests passed')
