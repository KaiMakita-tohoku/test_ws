"""How often is the object grasped, by its diameter, pitch, direction of travel against the yaw, and speed? (rules: knowledge/tasks/ee_grasp_field.md, 3)

  python -m ee_grasp_field.field run GRIP D        -> cache/field_<GRIP>_<D>.pt        base grid for one diameter [mm], 16 common situations
  python -m ee_grasp_field.field edge GRIP D       -> cache/field_<GRIP>_<D>_edge.pt   32 more, independent ones where the border may lie
  python -m ee_grasp_field.field offset GRIP D     -> cache/offset_<GRIP>_<D>.pt       place beside the way and height
  python -m ee_grasp_field.field wide GRIP D       -> cache/wide_<GRIP>_<D>.pt         small and very wide objects
  python -m ee_grasp_field.field aim|aimed GRIP D  -> cache/{aim,aimed}_<GRIP>_<D>.pt  slanting ways with the TCP passing beside the object
  python -m ee_grasp_field.field report            -> results/field.json, cache/field_table.pt
al: direction of travel minus yaw of the gripper (> 0: travels to its left). Pitch > 0: fingers down. Roll 0. Objects: upright cylinders."""
import json
import math
import sys

import torch

from . import HERE
from . import sim as S
import gripper as G

DEV, D = S.DEV, math.pi / 180
DIAMETERS, PITCH, ALONG, SPEED = (30, 40, 50), (-15, -5, 0, 5, 10, 20, 30), (-60, -40, -20, 0, 20, 40, 60), (.25, .5, .75, 1., 1.25)
SAME, MORE = 16, 32
GRID = [(p, a, v) for p in PITCH for a in ALONG for v in SPEED]
SIDE, UP = tuple(-1 + .25 * k for k in range(9)), (-.010, -.005, 0., .005, .010, .015, .020, .030, .040)


def trial(grip, d, cells, n, seed, name, side=None, up=None, delay=1, side_mm=None):
    """cells [m, 3]: pitch, al [deg], speed; every cell in the same n situations (their heights, masses, frictions .. do not depend on the diameter). side: share of the free room, up [m]: fixed per cell instead of drawn. side_mm: aim beside the object, an error of up to a quarter of the free room is added."""
    m = len(cells)
    cfg = S.config(grip, m * n, delay=delay)
    s, q = S.situations(n, cfg, seed)
    s['d'] = torch.full((n,), d / 1000)
    rep = lambda x: x.repeat(m, *([1] * (x.dim() - 1)))
    b = S.backend(grip, cfg, {k: rep(s[k]) for k in ('half', 'thick', 'd', 'h', 'm')}, mu=rep(q['mu']))
    s, q = {k: rep(v).to(DEV) for k, v in s.items()}, {k: rep(v).to(DEV) for k, v in q.items()}
    c = torch.tensor(cells, device=DEV, dtype=torch.float32).repeat_interleave(n, 0)
    room = (G.opening(G.TRAVEL) / 2 - s['d'] / 2).clamp_min(0)
    fix = lambda v: torch.tensor(v, device=DEV, dtype=torch.float32).repeat_interleave(n)
    k = dict(th=c[:, 0] * D, al=c[:, 1] * D, v=c[:, 2], yaw=q['yaw'], up=q['up'] if up is None else fix(up), side=(fix(side_mm) / 1000 + .25 * room * q['side_']) if side_mm is not None else room * (.5 * q['side_'] if side is None else fix(side)))
    with torch.inference_mode():
        o, _ = S.passes(b, cfg, s, k)
    turn = lambda x: torch.atan2(torch.sin(x), torch.cos(x))
    torch.save({a: v.half() if v.dtype == torch.float32 and a not in ('tp', 'z0') else v for a, v in o.items()} | dict(cells=cells, n=n, seed=seed, grip=grip, diameter=d, pitch=c[:, 0].cpu(), al=c[:, 1].cpu(), speed=c[:, 2].cpu(), side=k['side'].cpu(), up_=k['up'].cpu(), h=s['h'].cpu(), m=s['m'].cpu(), mu=q['mu'].cpu(), depth=q['depth'].cpu(), yaw_to_edge=turn(q['yaw'] - s['edge'] - math.pi).cpu(), travel_to_edge=turn(q['yaw'] + k['al'] - s['edge'] - math.pi).cpu()), HERE / f'cache/{name}.pt')
    print('DONE', name, 'trials', len(c), 'success', round(float(o['success'].mean()), 3), {S.WHY[i]: int((o['why'] == i).sum()) for i in range(7)}, flush=True)
    S.leave()


def run(grip, d):
    trial(grip, int(d), GRID, SAME, 71, f'field_{grip}_{d}')


def rate(name):
    z = torch.load(HERE / f'cache/{name}.pt', weights_only=False)
    return z, z['success'].float().view(len(z['cells']), z['n'])


def edge(grip, d):
    """Cells that are neither all bad nor safely good."""
    z, r = rate(f'field_{grip}_{d}')
    p = r.mean(1).view(len(PITCH), len(ALONG), len(SPEED))
    near = torch.zeros_like(p, dtype=torch.bool)
    for ax in range(3):
        for s in (-1, 1):
            q = torch.roll(p, s, ax)
            i = [slice(None)] * 3
            i[ax] = 0 if s == 1 else -1
            q[tuple(i)] = 1.
            near |= q < .9
    use = ((p > .25) & (p < 1.)) | ((p == 1.) & near)
    trial(grip, int(d), [GRID[k] for k in use.flatten().nonzero()[:, 0].tolist()], MORE, 72, f'field_{grip}_{d}_edge')


OFF = [(p, a, v) for p in (0, 10) for a in (0, 20) for v in (.5, 1.)]


def offset(grip, d):
    cells = [(c, s, .0) for c in OFF for s in SIDE] + [(c, 0., u) for c in OFF for u in UP]
    trial(grip, int(d), [c[0] for c in cells], 32, 73, f'offset_{grip}_{d}', side=[c[1] for c in cells], up=[c[2] for c in cells])


def wide(grip, d):
    trial(grip, int(d), [(0, a, v) for a in ALONG for v in (.5, 1.)], 32, 74, f'wide_{grip}_{d}')


AIM = (0., 5., 10., 15., 20., 25., 30., 40.)                                # mm to the side to which the gripper travels
SLANT = tuple(a for a in ALONG if a)


def aim(grip, d):
    """Slanting ways: how far beside the object has the TCP to pass?"""
    cells = [(p, a, v, s) for p in (0, 10, 20) for a in SLANT for v in (.5, 1.) for s in AIM]
    trial(grip, int(d), [c[:3] for c in cells], SAME, 75, f'aim_{grip}_{d}', side_mm=[math.copysign(c[3], c[1]) for c in cells])


def best_aim(grip, d):
    """{|al|: mm}, from the trials of `aim` only."""
    z, r = rate(f'aim_{grip}_{d}')
    m = r.mean(1).view(3, len(SLANT), 2, len(AIM))
    return {a: AIM[int(m[:, [k for k, b in enumerate(SLANT) if abs(b) == a]].mean((0, 1, 2)).argmax())] for a in (20, 40, 60)}


def aimed(grip, d):
    b = best_aim(grip, d)
    cells = [c for c in GRID if c[1]]
    print('AIM', d, b, flush=True)
    trial(grip, int(d), cells, SAME, 76, f'aimed_{grip}_{d}', side_mm=[math.copysign(b[abs(c[1])], c[1]) for c in cells])


def aimed_edge(grip, d):
    """32 more, independent ones for the aimed cells between 60 % and 100 %."""
    z, r = rate(f'aimed_{grip}_{d}')
    p, b = r.mean(1), best_aim(grip, d)
    cells = [c for c, q in zip(z['cells'], p.tolist()) if q >= .6]
    trial(grip, int(d), cells, MORE, 77, f'aimed_{grip}_{d}_edge', side_mm=[math.copysign(b[abs(c[1])], c[1]) for c in cells])


if __name__ == '__main__':
    if sys.argv[1] == 'report':
        from .field_report import report
        report()
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
