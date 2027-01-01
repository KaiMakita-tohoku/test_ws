"""`python -m ee_field_rl.tests.test_height` from src/; GPU, no simulator. 64 starts x 2 sets of errors."""
import json
import math
import tempfile

import torch

from ee_field_rl import height as H
from ee_field_rl import lidar as LI
from ee_field_rl import loop as LO
from ee_field_rl import wrist as WR
from ee_field_rl.passage import DEV

D = math.pi / 180
W = H.World(n=64, draws=2)
MODE = H.MODES['D both']


def test_start_only_is_the_old_way():
    """Same heights, no new height: the way of loop.py bit by bit, also with three heights given."""
    z, top = W.lidar()
    sees = lambda P, t, j: W.pictures(P, t, j, LO.SET)[0]
    a, _ = LO.trial(W, 'C')
    b, k = LO.drive(W.c, W.s, z, torch.stack((top, top + .01, top - .01)), 'C', sees)
    assert all(torch.equal(x, y) for x, y in zip(a['R'], b['R'])) and torch.equal(k['know'], top)


def test_edge_info():
    """Against drawn points: the best fit of the upper end scatters as much as the information says."""
    sd, thick, n = .004, .03, 400
    g = torch.Generator(device=DEV).manual_seed(0)
    x = thick * torch.rand(1500, n, generator=g, device=DEV, dtype=torch.double) + sd * torch.randn(1500, n, generator=g, device=DEV, dtype=torch.double)
    a, b = torch.zeros(1500, 1, device=DEV, dtype=torch.double), torch.full((1500, 1), thick, device=DEV, dtype=torch.double)
    phi = H.DR.phi
    L = lambda a, b: (torch.log((phi((x - a) / sd) - phi((x - b) / sd)).clamp_min(1e-12)) - torch.log(b - a)).sum(1, keepdim=True)
    da = torch.linspace(-.002, .002, 21, device=DEV, dtype=torch.double)
    M = torch.stack([torch.stack([L(a + i, b + j) for j in da], 2) for i in da], 2)[:, 0]      # [trial, a, b]
    at = da[M.flatten(1).argmax(1) % 21]
    want = 1 / (n * float(H.edge_info(torch.tensor(sd, device=DEV), torch.tensor(thick, device=DEV)))) ** .5
    assert abs(float(at.std()) / want - 1) < .15 and abs(float(at.mean())) < .2 * want
    assert want > .7 * sd / n ** .5                                          # never better than if every point showed the end


def test_floor_cancels_the_tilt():
    """Drawn floor and board points of one look, the whole sensor tilted and lifted by unknown amounts: the height over the fitted plane does not feel it, and scatters as calculated."""
    g = torch.Generator(device=DEV).manual_seed(1)
    G, _, rate = H.floor_plane(.511)
    assert rate > 2e4
    C = torch.linalg.inv(G)
    at = torch.tensor([1., .8, -.9], device=DEV, dtype=torch.double)
    assert float(at @ C @ at) < .001 ** 2                                    # in 1 s the floor is known to better than 1 mm under the board
    xy = 3 * torch.rand(4000, 2, generator=g, device=DEV, dtype=torch.double) + .4
    A = torch.cat((torch.ones_like(xy[:, :1]), xy), 1)
    h = lambda tilt, up: (up + tilt * at[1]) + .25 - at @ torch.linalg.lstsq(A, (up + tilt * xy[:, :1])).solution[:, 0]
    assert abs(float(h(.02, .03) - h(0., 0.))) < 1e-9


def test_nothing_new_nothing_changes():
    """Estimates hold all earlier points: information never falls; where no point of the board comes in, the old estimate stays."""
    h = W.H
    t = lambda x: torch.full((64,), x, device=DEV)
    a, b = h.at(t(1.))[0], h.at(t(.5))[0]
    assert float((b - a).min()) >= 0
    was = h.info.clone()
    h.info[:, W.way.S < 2.3] = 0.
    tops, _ = W.heights()
    h.info[:] = was
    far = W.tg0 > 2.4
    same = (tops[1] - tops[2]).abs()
    assert float(same.max()) == 0. and bool(far.any())
    e = H.World(n=64, draws=60)
    got = (e.heights()[0][2] - e.s['top']).double()
    A, off = h.at(t(.5 + LO.LAT_L))
    want = (1 / A + (off * .01 / 1.96).square() + (.002 / 1.96) ** 2).mean().sqrt()
    assert abs(float(got.std() / want) - 1) < .08


def test_height_and_across_together():
    """Board 8 mm higher than believed at the start, known from 1.0 s on: the gripper goes over the real board with the margin, across as before, time, speed, angles stay, no jump, the shift stays to the end; the picture uses the height without the margin."""
    z, _ = W.lidar()
    t = W.s['top']
    used = []
    seen, LO.seen_by = LO.seen_by, lambda P, z_, *a: used.append(z_['top']) or seen(P, z_, *a)
    try:
        P, k = LO.drive(W.c, W.s, z, torch.stack((t - .008, t, t)), 'C', lambda P, t_, j: W.pictures(P, t_, j, LO.SET)[0], MODE)
    finally:
        LO.seen_by = seen
    assert torch.equal(used[0], t) and torch.equal(used[1], t)
    f, Q = P['fine'], k['first']
    (p, v), (p0, v0) = ([x[:, 0] for x in WR.at(R, R['tg'][:, None])] for R in (P, Q))
    full = f & ~k['steps'][0]['z_cut']
    assert float(full[f].float().mean()) > .95 and float((p - p0)[full][:, 2].sub(.008).abs().max()) < 2e-4
    assert torch.equal(P['tg'], Q['tg']) and float((v - v0)[f].abs().max()) < 2e-3 and float((p - p0)[f][:, 3:].abs().max()) == 0
    n, e = torch.arange(W.B, device=DEV), P['ticks'] - 1
    d = (P['R'][0] - Q['R'][0])[n, e]
    assert float(d[full][:, 2].sub(.008).abs().max()) < 1e-4 and float(d[f][:, :2].abs().max()) < 1e-3
    assert float(LO.peaks(P, W.s['v_max'])[f].max()) <= 1.0011
    on = torch.arange(2, P['R'][0].shape[1] + 1, device=DEV)[None] <= P['ticks'][:, None]
    for i, most in ((0, 5e-5), (1, 3e-3)):
        x = ((P['R'][i][:, 1:] - P['R'][i][:, :-1]) - .005 * (P['R'][i + 1][:, 1:] + P['R'][i + 1][:, :-1]))[..., 2].abs() * on
        assert float(x[f].max()) < most, (i, float(x[f].max()))


def test_three_dimensions():
    """The check in three dimensions: never above 1 because of the correction."""
    P, k = H.trial(W, 'C', 'D both')
    b, b0 = LO.both(P, W.s['v_max']), LO.both(k['first'], W.s['v_max'])
    assert float((b - b0.clamp_min(1.))[P['fine']].max()) < .0025
    p = W.c.P0
    assert float((LO.both(p, W.s0['v_max']) - LO.peaks(p, W.s0['v_max'])[:, :, :2].amax(2)).min()) > -1e-5


def test_truth_stays_outside():
    z, _ = W.lidar()
    top, tape = W.heights()[0], []
    a, _ = LO.drive(W.c, W.s, z, top, 'C', lambda P, t, j: tape.append(W.pictures(P, t, j, LO.SET)[0]) or tape[-1], MODE)
    none = {n: torch.full_like(v, torch.nan) if n in ('obj', 'top', 'm', 'thick', 'edge_n') else v for n, v in W.s.items()}
    b, _ = LO.drive(W.c, none, z, top, 'C', lambda P, t, j: tape[j - 1], MODE)
    assert all(torch.equal(x, y) for x, y in zip(a['R'], b['R']))


def test_measured_errors():
    f = tempfile.NamedTemporaryFile('w', suffix='.json')
    json.dump(dict(lidar=dict(mount_yaw=.05), camera=dict(beside=1.), set=dict(latency=.08)), f), f.flush()
    l, c, s, _ = H.measured(f.name)
    assert l['mount_yaw'] == .05 and l['mount_x'] == H.DR.GRADES['usual']['mount_x'] and c['beside'] == .001 and c['yaw'] == LO.CAM95['yaw'] and s['latency'] == .08
    g = tempfile.NamedTemporaryFile('w', suffix='.json')
    json.dump(dict(lidar=dict(yaw=1)), g), g.flush()
    try:
        H.measured(g.name)
    except AssertionError:
        return
    raise AssertionError('an unknown name went through')


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f()
            print('ok', k, flush=True)
