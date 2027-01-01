"""Truth and estimate are two things (estimate.py). `python -m ee_field_rl.tests.test_estimate` from src/; GPU, no simulator, no reserved starts needed (128 development starts)."""
import math

import torch

from ee_field_rl import config as F
from ee_field_rl import estimate as ES
from ee_field_rl import passage as A
from ee_field_rl import place as L
from ee_field_rl import trajectory as T
from ee_field_rl.field import Field
from ee_field_rl.train import observe

DEV, D = F.DEV, math.pi / 180
ACTOR, FORM = ES.load()
at = lambda P: P['grasp'][P['fine']]
one = lambda x: torch.full((128,), x, device=DEV)


def far(P, Q):
    n = min(P['R'][0].shape[1], Q['R'][0].shape[1])
    return max(float((x[:, :n] - y[:, :n]).abs().max()) for x, y in zip(P['R'], Q['R']))


def test_no_error_is_v8():
    for e in ('E0', 'E1', 'E3'):
        s, c, _ = A.load('n3', 25, 'V8', e)
        s = L.scene(e)
        est = ES.estimated(s, {})
        for w in ES.CASES:
            P = ES.case(ACTOR, FORM, s, est, {}, w)
            n = min(P['R'][0].shape[1], c['motion']['pref'].shape[1])
            assert torch.equal(P['fine'].cpu(), c['some']) and torch.equal(P['ticks'].cpu(), c['ticks']), (e, w)
            d = max(float((x[:, :n].cpu() - c['motion'][k][:, :n]).abs().max()) for x, k in zip(P['R'], ('pref', 'vref', 'aref', 'jref')))
            assert d < 5e-3, (e, w, d)


def test_what_is_read():
    """Which values of the scene do observation and curve read? Hidden ones and stale derived ones in none; they may be missing or not a number."""
    class Seen(dict):
        def __init__(self, *a):
            super().__init__(*a)
            self.read = set()

        def __getitem__(self, k):
            self.read.add(k)
            return super().__getitem__(k)
    import candidates as C
    s = L.scene('E1')
    o = Seen(s)
    observe(F.VARIANTS['V8'], o)
    assert o.read == {'obj', 'p0', 'v0', 'a0', 'region', 'tyaw', 'half', 'centre', 'top', 'd', 'h', 'v_max'}, o.read
    read, was = set(), C.tile

    def tile(q, i):
        z = Seen(was(q, i))
        read_.append(z)
        return z
    read_ = []
    C.tile = tile
    try:
        k, _, x = ACTOR.most_likely(observe(F.VARIANTS['V8'], s))
        P = T.plans(s, k, x, FORM)
        for z in read_:
            read |= z.read
        bad = s | {k_: torch.full_like(s[k_], float('nan')) for k_ in (*ES.HIDDEN, 'room', 'd', 'centre', 'tyaw', 'half')}
        assert far(P, T.plans(bad, k, x, FORM)) == 0
    finally:
        C.tile = was
    assert read == {'obj', 'v_max', 'low', 'h', 'ir_x', 'region', 'top', 'p0', 'v0', 'a0'}, read
    est = ES.estimated(s, dict(d=one(.004)))
    assert not set(ES.HIDDEN) & set(est) and torch.allclose(est['room'], s['room'] - .002) and est['ir_x'] == s['ir_x']
    p = torch.linspace(0, .5, 128, device=DEV)
    assert torch.equal(est['low'](p), s['low'](p))                           # the gripper alone


def test_object_moves_the_grasp():
    s, e = L.scene('E1'), dict(obj=torch.tensor([[.03, -.01]], device=DEV).expand(128, 2))
    est, P0 = ES.estimated(s, e), ES.case(ACTOR, FORM, s, s, {}, 'A')
    P = T.plans(est, P0['kind'], P0['x'], FORM)                              # the same numbers of the network: the grasp goes along, apart from the turn of the approach
    f = P['fine'] & P0['fine']
    yaw = T.wrap(P['grasp'] - P0['grasp'])[:, 3]
    r0, r = P0['grasp'][:, :2] - s['obj'][:, :2], P['grasp'][:, :2] - est['obj'][:, :2]
    assert float((r - L.turn(yaw, r0))[f].norm(dim=-1).max()) < 1e-5
    Q = ES.case(ACTOR, FORM, s, est, e, 'D')
    m = (Q['grasp'] - P0['grasp'])[Q['fine'] & P0['fine'] & (Q['kind'] == P0['kind']), :2]
    assert float((m.median(0).values - torch.tensor([.03, -.01], device=DEV)).abs().max()) < .006


def test_height_of_the_board():
    s = L.scene('E1')
    P0 = ES.case(ACTOR, FORM, s, s, {}, 'A')
    for x in (.01, -.01):
        P = T.plans(ES.estimated(s, dict(top=one(x))), P0['kind'], P0['x'], FORM)
        f = P['fine'] & P0['fine']
        assert int(f.sum()) > 110 and float(((P['grasp'] - P0['grasp'])[f, 2] - x).abs().max()) < 1e-3
        Q = ES.case(ACTOR, FORM, s, ES.estimated(s, dict(top=one(x))), {}, 'D')
        assert abs(float((Q['grasp'] - P0['grasp'])[Q['fine'] & P0['fine'], 2].median()) - x) < .003
    b = ES.judge(ES.case(ACTOR, FORM, s, ES.estimated(s, dict(top=one(-.025))), {}, 'D'), s, Field())
    assert float((b['board'] > 1)[b['fine']].float().mean()) > .9 and float(b['said'].mean()) < .1      # board believed 25 mm too low: into it, by the true board


def test_truth_alone_changes_nothing():
    s = L.scene('E1')
    est = ES.estimated(s, dict(obj=one(.004)[:, None].expand(128, 2), top=one(.003)))
    keep = {k: v.clone() for k, v in est.items() if torch.is_tensor(v)}
    P = ES.planned(ACTOR, FORM, est, est)
    for k, v in s.items():                                                   # the truth is overwritten in place: nothing of it may still be used
        if torch.is_tensor(v):
            v += .37
    Q = ES.planned(ACTOR, FORM, est, est)
    assert torch.equal(P['x'], Q['x']) and torch.equal(P['kind'], Q['kind']) and far(P, Q) == 0 and all(torch.equal(est[k], v) for k, v in keep.items())


def test_estimate_leaves_the_truth():
    s = L.scene('E1')
    keep = {k: v.clone() for k, v in s.items() if torch.is_tensor(v)}
    P = ES.case(ACTOR, FORM, s, ES.estimated(s, {}), {}, 'A')
    o = ES.judge(P, s, Field())
    for n, q in ES.errors(128).items():
        for x, e in list(q.items())[-1:]:
            est = ES.estimated(s, e)
            ES.judge(ES.case(ACTOR, FORM, s, est, e, 'D'), s, Field())
    assert all(torch.equal(s[k], v) for k, v in keep.items())
    o2 = ES.judge(P, s, Field())
    assert all(torch.equal(o[k], o2[k]) for k in o)


def test_localisation():
    """Off by turn and shift: the plan is made in the wrong frame and driven back. Starts where the gripper is, with its speed; only the exit, a command of the map, is missed. If the command were wrong in the same way, nothing at all would change."""
    s = L.scene('E1')
    e = dict(turn=one(3 * D), shift=torch.tensor([[.05, -.08]], device=DEV).expand(128, 2))
    est, E = ES.estimated(s, e), ES.frame(s, e)
    q = torch.rand(128, 7, 2, device=DEV)
    assert float((ES.back(ES.there(q, E), E) - q).abs().max()) < 5e-6
    assert torch.equal(est['region'], s['region']) and float((est['p0'][:, :2] - s['p0'][:, :2] - e["shift"]).abs().max()) < 5e-6
    P0, P = ES.case(ACTOR, FORM, s, s, {}, 'A'), ES.case(ACTOR, FORM, s, est, e, 'D')
    f = P['fine'] & P0['fine']
    for i, k in ((0, 'p0'), (1, 'v0')):                                      # the first tick, 10 ms after the start, follows from the true state
        a = s['p0'] + .01 * s['v0'] if k == 'p0' else s['v0'] + .01 * s['a0']
        assert float((P['R'][i][f, 0, :3] - a[f, :3]).abs().max()) < (2e-3 if k == 'p0' else 3e-2), (k, float((P['R'][i][f, 0, :3] - a[f, :3]).abs().max()))
    assert float((P['joined'] - P0['joined'])[f].abs().median()) < .1
    miss = (P['exit'] - s['region']).norm(dim=-1)
    want = (ES.back(s['region'], E) - s['region']).norm(dim=-1)
    assert float((miss - want).abs().max()) < 1e-4 and float(miss.median()) > .05      # turn and shift may cancel for single starts
    same = ES.driven(ES.planned(ACTOR, FORM, *[est | dict(region=ES.there(s['region'], E))] * 2), E, s)
    i = same['fine'] & P0['fine'] & (same['ticks'] - P0['ticks'] == 0)
    assert int(i.sum()) > 110 and float((same['R'][0][i, 50, :3] - P0['R'][0][i, 50, :3]).abs().max()) < 5e-3


def test_wrong_first_speed():
    """The plan starts with the believed speed; the way really driven has the true one at the start and is the plan after 0.5 s."""
    s = L.scene('E1')
    e = dict(v0=torch.tensor([[.1, 0., 0., 0.]], device=DEV).expand(128, 4))
    est = ES.estimated(s, e)
    P = ES.planned(ACTOR, FORM, est, est)
    Q, f = ES.driven(P, ES.frame(s, e), s), P['fine']
    assert abs(float((P['R'][1][f, 0, 0] - s['v0'][f, 0] - .01 * s['a0'][f, 0]).median()) - .1) < .01
    assert float((Q['R'][1][f, 0, :2] - s['v0'][f, :2] - .01 * s['a0'][f, :2]).abs().max()) < .03
    assert all(float((x - y)[f, 52:].abs().max()) < 1e-5 for x, y in zip(P['R'], Q['R']))


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f()
            print('ok', k, flush=True)
