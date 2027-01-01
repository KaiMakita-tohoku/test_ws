"""`python -m ee_field_rl.tests.test_loop` from src/; GPU, no simulator. 64 starts x 2 sets of errors."""
import math

import torch

from ee_field_rl import drive as DR
from ee_field_rl import loop as LO
from ee_field_rl import wrist as WR
from ee_field_rl.passage import DEV

D = math.pi / 180
W = LO.World(n=64, draws=2)
NONE = dict(pixel=0., jitter=0.)


def quiet():
    """The same world without any error of the sensors."""
    w = LO.World(n=64, draws=1)
    for k in ('sys', 'points', 'top_', 'floor', 'cam', 'noise', 'jit', 'radius_off'):
        setattr(w, k, 0 * getattr(w, k))
    return w


def test_truth_does_not_get_in():
    """The same measurements, another truth (object 30 mm, board 20 mm elsewhere, other mass, thickness, edge): the same way, bit by bit."""
    z, top = W.lidar()
    tape = []
    a, k = LO.drive(W.c, W.s, z, top, 'C', lambda P, t, j: tape.append(W.pictures(P, t, j, LO.SET)[0]) or tape[-1])
    s = W.s | dict(obj=W.s['obj'] + .03, top=W.s['top'] + .02, m=2 * W.s['m'], thick=2 * W.s['thick'], edge_n=-W.s['edge_n'])
    b, q = LO.drive(W.c, s, z, top, 'C', lambda P, t, j: tape[j - 1])
    assert all(torch.equal(x, y) for x, y in zip(a['R'], b['R'])) and torch.equal(k['aim'], q['aim'])
    none = {n: torch.full_like(v, torch.nan) if n in ('obj', 'top', 'm', 'thick', 'edge_n') else v for n, v in W.s.items()}      # not even read
    c, _ = LO.drive(W.c, none, z, top, 'C', lambda P, t, j: tape[j - 1])
    assert all(torch.equal(x, y) for x, y in zip(a['R'], c['R']))


def test_no_picture_from_the_future():
    P, k = LO.trial(W, 'C', latency=.1)
    for q, tau in zip(k['tape'], LO.TAUS):
        late = q['taken'] + .1 - (P['tg'] - tau)[:, None]
        assert float(late.max()) < 1e-4 and float(late[:, 0].min()) > -1 / 30 - 1e-4
        assert float((q['taken'][:, 0] - q['taken'][:, 1] - 1 / 30).abs().max()) < 1e-5


def test_looks_along_the_own_way():
    """The second look is along the way after the first correction, not along the first plan, and never along the one without error."""
    seen = []
    z, top = W.lidar()
    P, k = LO.drive(W.c, W.s, z, top, 'C', lambda P, t, j: seen.append(P) or W.pictures(P, t, j, LO.SET)[0])
    assert seen[0] is k['first'] and float((seen[1]['R'][0] - seen[0]['R'][0]).abs().max()) > .01
    later = (torch.arange(1, P['R'][0].shape[1] + 1, device=DEV) * .01)[None] <= P['tg'][:, None] - .5
    assert float(((P['R'][0] - seen[1]['R'][0]).abs().amax(-1) * later).max()) < 1e-6      # the second correction does not change what was driven before it


def test_box():
    """By hand, straight ahead; and the signs of the camera's errors."""
    p = torch.tensor([[[-.5 - WR.MOUNT['x'], 0., .65, 0., 0.]]], device=DEV)
    o, x = torch.zeros(1, 1, 2, device=DEV), lambda v: torch.tensor([v], device=DEV)
    b, ok = LO.box(p, o, x(.7), x(.04), x(.06))
    want = WR.FOCAL * math.tan(math.asin(.02 / .5))
    assert bool(ok) and abs(float(b[0, 0, 1]) - want) < .3 and abs(float(b[0, 0, 0]) + want) < .3
    e = {k: x(0.) for k in LO.CAMERA}
    m = lambda **q: float(LO.box(p, o, x(.7), x(.04), x(.06), e | {k: x(v) for k, v in q.items()})[0][0, 0, :2].mean())
    assert abs(m(yaw=D) - WR.FOCAL * D) < .6 and abs(m(beside=.002) - WR.FOCAL * .004) < .1      # camera turned or moved to the left: object further right


def test_without_errors_nothing_is_corrected():
    w = quiet()
    for way in 'LC':
        P, k = LO.trial(w, way, **NONE)
        f = P['fine']
        assert max(float(q['done'][f].abs().max()) for q in k['steps']) < 2e-4, way
    assert int(k['steps'][1]['cam'].sum()) > 20


def test_picture_finds_the_place():
    """LiDAR 15 mm wrong beside the line of sight, picture without error: what is left is small; the distance stays that of the LiDAR."""
    w = quiet()
    z, top = w.lidar()
    left = LO.across(w.c.P0)
    z = z + .015 * left
    P, k = LO.drive(w.c, w.s, z, top, 'C', lambda P, t, j: w.pictures(P, t, j, LO.SET | NONE)[0])
    both = k['steps'][1]['cam'] & P['fine']
    off = ((k['aim'] - w.s['obj'][:, :2]) * left).sum(1)[both].abs()
    assert float(off.median()) < .0015 and float(((z[0] - w.s['obj'][:, :2]) * left).sum(1).median()) > .0149


def test_doubt():
    """Half hidden, cut off or not found: LiDAR."""
    z, top = W.lidar()
    P, k = LO.trial(W, 'C', hidden=.35)
    assert pct(k['steps'][1]['cam']) < 3
    _, k = LO.trial(W, 'C', rate=0.)
    L, _ = LO.trial(W, 'L')
    Q, _ = LO.trial(W, 'C', rate=0.)
    assert not bool(k['steps'][0]['cam'].any()) and all(torch.equal(a, b) for a, b in zip(L['R'], Q['R']))
    q = W.pictures(P, P['tg'] - .5, 2, LO.SET)[0]
    _, _, i, why = LO.seen_by(P, LO.told(W.s, z[0], top), z[2], q | dict(box=q['box'] + torch.tensor([2000., 2000, 0, 0], device=DEV)))
    assert int((why == 0).sum()) == 0


pct = WR.pct


def test_same_errors_for_all_ways():
    a, b = LO.World(n=64, draws=2), LO.World(n=64, draws=2)
    assert torch.equal(a.lidar()[0], b.lidar()[0]) and torch.equal(a.lidar()[0], W.lidar()[0])
    (_, x), (_, y), (_, n) = LO.trial(a, 'L'), LO.trial(a, 'C'), LO.trial(a, '')
    assert torch.equal(x['first']['R'][0], y['first']['R'][0]) and torch.equal(x['first']['R'][0], n['first']['R'][0]) and torch.equal(x['top'], y['top'])


def test_fixed_errors_stay():
    """Only the mounting wrong: the three estimates are wrong by it times the effect of drive.py; drawn anew they are not related. And the size agrees with drive.py."""
    w = LO.World(n=64, draws=40)
    i = DR.NAMES.index('mount_y')
    sys = torch.zeros_like(w.sys)
    sys[..., i] = w.sys[..., i]
    keep = w.sys, w.points, w.radius_off
    w.sys, w.points, w.radius_off = sys, 0 * w.points, 0 * w.radius_off
    e = (w.lidar()[0] - w.s['obj'][None, :, :2]).norm(dim=-1)
    sd = .002 / 1.96
    assert float((e[2] - e[1]).abs().max()) < .002 and abs(float(e[2].square().mean().sqrt()) / sd - 1) < .1
    w.sys, w.points, w.radius_off = keep
    e = (w.lidar()[0] - w.s['obj'][None, :, :2])
    C, E, _, _, ok = w.way.at(1., 1. + LO.LAT_L, prior=LO.SIZE_KNOWN)
    want = (C + torch.einsum('nki,nkj,k->nij', E, E, DR.levels('usual').square())).diagonal(dim1=1, dim2=2).sum(1)
    have = e[1].double().square().sum(1).view(40, 64).mean(0)
    assert abs(float((have.mean() / want.mean()).sqrt()) - 1) < .06
    r = lambda x: float(torch.corrcoef(torch.stack((x[1, :, 0], x[2, :, 0])))[0, 1])
    v = LO.World(n=64, draws=40, redrawn=True)
    assert r(e) > .8 and abs(r(v.lidar()[0] - v.s['obj'][None, :, :2])) < .1


def test_limits_are_kept():
    P, k = LO.trial(W, 'C')
    f = P['fine']
    assert float(LO.peaks(P, W.s['v_max'])[f].max()) <= 1.0011
    Q, n = LO.corrected(k['first'], torch.full((128,), .1, device=DEV), .5, .05, .02, W.s['v_max'])
    assert bool(n['at_most'].all()) and float(n['done'].abs().max()) <= .02 + 1e-6


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f()
            print('ok', k, flush=True)
