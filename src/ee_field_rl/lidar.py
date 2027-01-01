"""What can the LiDAR of the base see of the board and the object, and how well could their places be known from that at best? Geometry only: no training, no physics, no estimator. Any outline (outline.py).

  mount    from the URDF: link origin and orientation; the optical axis is +Y of Livox_Mid360_Link (dome side of the mesh, generate_mjcf.py of the robot), 45 deg forwards and UP; optical origin 21 mm along it. Body level (slides 0.144 m): 0.511 m above the floor
  field    7 deg below to 52 deg above the plane across the axis, 360 deg around it, 200,000 points/s spread evenly over the solid angle (the real pattern is not even), range 2 cm (1 sd), angle 0.15 deg: as sold
  object   points on the side of the cylinder: in the field, not hidden by the board. Information of the points about centre (and radius) -> smallest possible error (Cramer-Rao), independent errors
  board    side of the board near the object: lower bound of the error of its height; share of the outline that is seen from the side, or only as the end of the underside
  NOT in it: errors that do not average out (range offset, mounting, time stamps, localisation), dark or shiny surfaces, mixed points at edges, legs of the table, the own arm. So: what is not enough here is not enough; what is enough here is only possible.

  python -m ee_field_rl.lidar see      -> results/lidar.json
  python -m ee_field_rl.lidar figure   -> results/figures/lidar.png"""
import json
import math
import sys
import xml.etree.ElementTree as ET

import torch

from . import config as F
from . import outline as O
from .passage import DEV, q3

D, URDF = math.pi / 180, '/home/makita/test_ws/src/urdf_zentai/urdf/urdf_zentai.urdf'
LOW, HIGH, RATE, S_RANGE, S_ANGLE, TOP_OF_HOUSING = -7 * D, 52 * D, 2e5, .02, .15 * D, .021
DENSITY = RATE / (2 * math.pi * (math.sin(HIGH) - math.sin(LOW)))            # points per second and steradian
DIST, BEAR, HEAD = (.6, .8, 1., 1.5, 2., 3.), (0, 45, 90, 135, 180), (0, 20, 45, 90, 120)
NEED = dict(strict=.002, usual=.005, loose=.010, height=.005)                # m, 95 %: ee_field_estimate.md, chapter 5


def pose(link, file=URDF):
    """4 x 4 of a link in base_link, all joints at 0."""
    J, T = {j.find('child').get('link'): j for j in ET.parse(file).getroot().findall('joint')}, torch.eye(4, dtype=torch.double)
    while link in J:
        o = J[link].find('origin')
        r, p, y = (float(v) for v in o.get('rpy').split())
        c, s = math.cos, math.sin
        t = lambda m: torch.tensor(m, dtype=torch.double)
        A = torch.eye(4, dtype=torch.double)
        A[:3, :3] = t([[c(y), -s(y), 0], [s(y), c(y), 0], [0, 0, 1]]) @ t([[c(p), 0, s(p)], [0, 1, 0], [-s(p), 0, c(p)]]) @ t([[1, 0, 0], [0, c(r), -s(r)], [0, s(r), c(r)]])
        A[:3, 3] = t([float(v) for v in o.get('xyz').split()])
        T, link = A @ T, J[link].find('parent').get('link')
    return T


def mount():
    """-> optical origin [3], axis [3] in base_link."""
    T = pose('Livox_Mid360_Link')
    return T[:3, 3] + TOP_OF_HOUSING * T[:3, 1], T[:3, 1]


def in_field(u, heading, tilt=0.):
    """u [N, .., 3] unit directions in the world, heading of the base [N], tilt of the body [rad] (> 0: front down)."""
    a = math.pi / 4 - tilt
    h = heading.view(-1, *([1] * (u.dim() - 2)))
    e = torch.asin((math.cos(a) * (u[..., 0] * torch.cos(h) + u[..., 1] * torch.sin(h)) + math.sin(a) * u[..., 2]).clamp(-1, 1))
    return (e >= LOW) & (e <= HIGH)


def hidden(o, top, thick, eye, q):
    """Does the board lie between eye [N, 3] (below it) and points q [N, P, 3] above it? Where the line passes the upper and the lower face, in and between (shapes that are not convex: 9 heights)."""
    out = torch.zeros(q.shape[:2], dtype=torch.bool, device=q.device)
    for k in torch.linspace(0, 1, 9).tolist():
        z = (top - k * thick)[:, None]
        t = (z - eye[:, None, 2]) / (q[..., 2] - eye[:, None, 2]).clamp_min(1e-6)
        x = eye[:, None, :2] + t[..., None] * (q[..., :2] - eye[:, None, :2])
        out |= (o.sdf(x) < -1e-5) & (t < 1) & (t > 0) & (q[..., 2] > z)
    return out


def object_(s, o, eye, heading, tilt=0., n=61, m=31):
    """-> points per second [N], share of the height that is seen in the middle [N], information matrix for (x, y, radius) per second [N, 3, 3]."""
    R, N = s['d'] / 2, len(s['top'])
    r = eye[:, :2] - s['obj'][:, :2]
    b = torch.atan2(r[:, 1], r[:, 0])
    th = (torch.arange(n, device=DEV) + .5) / n * math.pi - math.pi / 2
    z = (torch.arange(m, device=DEV) + .5) / m
    a = b[:, None] + th[None]
    nrm = torch.stack((torch.cos(a), torch.sin(a)), -1)[:, :, None].expand(N, n, m, 2).flatten(1, 2)
    q = torch.cat((s['obj'][:, None, :2] + R[:, None, None] * nrm, (s['top'][:, None] + s['h'][:, None] * z[None])[:, None].expand(N, n, m).flatten(1)[..., None]), -1)
    w = q - eye[:, None]
    L = w.norm(dim=-1)
    u = w / L[..., None]
    face = -(u[..., :2] * nrm).sum(-1)
    see = (face > 0) & in_field(u, heading, tilt) & ~hidden(o, s['top'], s['thick'], eye, q)
    rate = DENSITY * face.clamp_min(0) / L.square() * (R * math.pi / n * s['h'] / m)[:, None] * see
    var = (face * S_RANGE).square() + (1 - face.square()).clamp_min(0) * (L * S_ANGLE).square()      # of the distance to the surface
    g = torch.cat((nrm, torch.ones_like(nrm[..., :1])), -1)
    I = torch.einsum('np,npi,npj->nij', rate / var, g, g)
    mid = see.view(N, n, m)[:, n // 2].float().mean(1)
    return rate.sum(1), mid, I


def spread(I, radius_known=True, prior=.01):
    """Smallest 95 % radius of the centre [m] after the time in which I was gathered: sqrt(5.99 x mean of the two variances) (exact when they are equal). radius unknown: only known to `prior` before."""
    I = I.double()
    A = I[:, :2, :2] if radius_known else I + torch.diag(torch.tensor([0, 0, prior ** -2], dtype=torch.double, device=I.device))
    ok = torch.linalg.eigvalsh(A)[:, 0] > 1.
    C = torch.linalg.inv(torch.where(ok[:, None, None], A, torch.eye(A.shape[-1], dtype=torch.double, device=I.device)))
    return torch.where(ok, (5.99 * (C[:, 0, 0] + C[:, 1, 1]) / 2).sqrt(), torch.inf)


def board(s, o, eye, heading, tilt=0., near=.3, n=240):
    """-> share of the outline whose side is seen, share whose lower edge is seen (the end of the underside included), points per second on the side within `near` of the object, smallest 95 % error of the height from them per sqrt(second), look up to the edge at the object [deg]"""
    N = len(s['top'])
    t = (torch.arange(n, device=DEV) + .5) / n
    way = t[None] * o.len.sum(1, keepdim=True)
    k = (torch.searchsorted(o.at[:, 1:].contiguous(), way.contiguous())).clamp_max(o.a.shape[1] - 1)
    i = torch.arange(N, device=DEV)[:, None]
    x = o.a[i, k] + ((way - o.at[i, k]) / o.len[i, k].clamp_min(1e-9))[..., None] * o.e[i, k]
    nrm = o.n[i, k]
    zl = s['top'] - s['thick']
    f = lambda z: torch.cat((x, z[:, None, None].expand(N, n, 1)), -1)
    w = f(s['top'] - s['thick'] / 2) - eye[:, None]
    L = w.norm(dim=-1)
    u = w / L[..., None]
    face = -(u[..., :2] * nrm).sum(-1)
    block = torch.zeros(N, n, dtype=torch.bool, device=DEV)                  # another part of the board in front of this piece of the side: only when it is not convex
    for c in torch.linspace(.05, .98, 24).tolist():
        q = eye[:, None, :2] + c * (x - eye[:, None, :2])
        h = eye[:, None, 2] + c * w[..., 2]
        block |= (o.sdf(q) < -1e-4) & (h > zl[:, None]) & (h < s['top'][:, None])
    side = (face > .05) & in_field(u, heading, tilt) & ~block
    wl = f(zl) - eye[:, None]
    ul = wl / wl.norm(dim=-1, keepdim=True)
    low = in_field(ul, heading, tilt) & ~block
    rate = DENSITY * face.clamp_min(0) / L.square() * (o.len.sum(1) / n * s['thick'])[:, None] * side * ((x - s['obj'][:, None, :2]).norm(dim=-1) < near)
    var = (u[..., 2] * S_RANGE).square() + (L * S_ANGLE).square()
    info = (rate / var).sum(1)
    e = o.nearest(s['obj'][:, None, :2])['point'][:, 0] - eye[:, :2]
    return side.float().mean(1), low.float().mean(1), rate.sum(1), torch.where(info > 0, 1.96 / info.clamp_min(1e-9).sqrt(), torch.inf), torch.atan2(s['top'] - eye[:, 2], e.norm(dim=-1)) / D, torch.asin(ul[..., 2].abs().clamp(0, 1)) / D


def place(s, dist, bear, head):
    """Sensor `dist` from the object, at the angle `bear` [deg] from the outward normal of its edge; the base looks `head` [deg] beside the object (to the left)."""
    n = torch.atan2(s['edge_n'][:, 1], s['edge_n'][:, 0]) + bear * D
    z = float(mount()[0][2])
    eye = torch.cat((s['obj'][:, :2] + dist * torch.stack((torch.cos(n), torch.sin(n)), 1), torch.full_like(s['top'], z)[:, None]), 1)
    return eye, n + math.pi + head * D


def look(s, o, dist, bear, head, tilt=0.):
    eye, h = place(s, dist, bear, head)
    free = o.sdf(eye[:, None, :2])[:, 0] > .05                               # a sensor under the board is no case of this table
    pts, mid, I = object_(s, o, eye, h, tilt)
    side, low, edge, height, up, graze = board(s, o, eye, h, tilt)
    return dict(free=free, points=pts, seen=mid, I=I, side=side, low=low, edge=edge, height=height, up=up, graze=graze.median(1).values)


def after(s, o, bear, head, v=1., start=3., stop=.8, tilt=0., steps=45):
    """Everything gathered on a straight way of the base towards the object, perfectly registered. -> seconds, 95 % radius of the centre (diameter known, unknown), height"""
    dt, I, H = (start - stop) / v / steps, 0., 0.
    for k in range(steps):
        r = look(s, o, start - (k + .5) * v * dt, bear, head, tilt)
        ok = r['free'].float()
        I, H = I + r['I'] * (dt * ok)[:, None, None], H + torch.where(torch.isfinite(r['height']), 1 / r['height'].clamp_min(1e-9).square(), 0.) * dt * ok
    return (start - stop) / v, spread(I), spread(I, False), torch.where(H > 0, H.clamp_min(1e-12).rsqrt(), torch.inf)


def see(n=512):
    from .estimate import scene
    origin, axis = mount()
    out = dict(note=__doc__.split('\n\n')[0], sensor=dict(optical_origin_m=origin.tolist(), axis=axis.tolist(), level_slides_m=.1442, camera_origin_m=pose('Camera_Link')[:3, 3].tolist()), need_mm={k: 1000 * v for k, v in NEED.items()}, starts=n, places={}, way={}, tilt={})
    share = lambda x, m: round(100 * float(x[m].float().mean()), 1) if bool(m.any()) else None
    for e in ('E1', 'E3b', 'E0'):
        import candidates as C
        s = C.tile(scene(e), torch.arange(n, device=DEV))
        o = O.rectangle(s)
        T = out['places'][e] = {}
        for b in BEAR:
            for h in HEAD:
                for d in DIST:
                    r = look(s, o, d, b, h)
                    f = r['free']
                    if float(f.float().mean()) < .2:
                        continue
                    T[f'bearing {b}, heading {h}, {d} m'] = dict(starts=int(f.sum()), object_seen=share(r['points'] > 1, f), height_seen=q3(r['seen'][f], 2), points_per_s=q3(r['points'][f], 1), centre_95_mm_after_1_s=q3(1000 * spread(r['I'])[f].clamp_max(9.), 2), side_of_the_outline=share(r['side'], f), lower_edge=share(r['low'], f), grazing_deg=round(float(r['graze'][f].median()), 1), edge_seen=share(r['edge'] > 1, f), look_up_deg=q3(r['up'][f], 1), height_95_mm_after_1_s=q3(1000 * r['height'][f].clamp_max(9.), 2))
        W = out['way'][e] = {}
        for b in BEAR:
            for h in HEAD:
                sec, a, u, z = after(s, o, b, h)
                W[f'bearing {b}, heading {h}'] = dict(seconds=round(sec, 2), centre_95_mm=q3(1000 * a.clamp_max(9.), 2), centre_95_mm_diameter_unknown=q3(1000 * u.clamp_max(9.), 2), **{f'within_{k}': share((a if k != 'height' else z) <= x, torch.ones_like(a, dtype=torch.bool)) for k, x in NEED.items()}, height_95_mm=q3(1000 * z.clamp_max(9.), 2))
                print(e, b, h, W[f'bearing {b}, heading {h}'], flush=True)
        for tilt in (-10, -5, 5, 10):
            out['tilt'].setdefault(e, {})[str(tilt)] = {f'{d} m': share(look(s, o, d, 0, 0, tilt * D)['points'] > 1, torch.ones(n, dtype=torch.bool, device=DEV)) for d in DIST}
    json.dump(out, open(F.RESULTS / 'lidar.json', 'w'), indent=1)
    print({k: v for k, v in out['sensor'].items()}), print(out['tilt'])


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
