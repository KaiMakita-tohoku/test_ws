"""The RGB camera that is on the gripper: what does it see on the stored ways of V8, how well does it correct the place of the object, and how can the way be mended late? Geometry only: no pictures, no detector, no physics; V8, its curve and the robot description stay as they are.

  camera   from the robot description: Camera_Link on Gripper_Base_Link, lens taken to be 5 mm in front of the link origin (front of the housing; approximation of the description), looks along the gripper, 1280 x 720, 55 deg diagonal -> 1,411 px. Real lens: not measured
  object   upright cylinder that stands; visible = in the picture and not behind the meshes of the gripper (fingers open). A picture is GOOD if both sides of the cylinder can be seen at the same height over at least a third of its height
  pictures 30 a second, phase drawn for every start; the 100 Hz of the plans are not pictures
  one camera gives a direction, never a distance

  python -m ee_field_rl.wrist sight    -> results/wrist_sight.json     what is seen, when, why not; other mountings
  python -m ee_field_rl.wrist fix      -> results/wrist_fix.json       place of the object from pictures: ways A .. D, pixel errors, delay
  python -m ee_field_rl.wrist mend     -> results/wrist_mend.json      late corrections of the way: A .. D
  python -m ee_field_rl.wrist chain    -> results/wrist_chain.json     LiDAR, camera and correction together
  python -m ee_field_rl.wrist wide     -> results/wrist_wide.json      half width that the picture would need
  python -m ee_field_rl.wrist figure   -> results/figures/wrist.png"""
import json
import math
import sys
import time

import torch

from . import config as F
from . import drive as DR
from . import estimate as ES
from . import final as FI
from . import lidar as LI
from . import need as ND
from . import trajectory as T
from .passage import DEV

D = math.pi / 180
W_, H_, HZ = 1280, 720, 30.
FOCAL = math.hypot(W_, H_) / 2 / math.tan(27.5 * D)
MOUNT = dict(x=-.0836, z=.070, down=0.)                                      # m before / above the TCP in the frame of the gripper, deg
TIMES = (1., .75, .5, .3, .2)                                                # s before the grasp
PIXELS, DELAYS, WITHIN = (1, 2, 3, 5, 10), (0, 10, 20, 33, 50, 100), (2, 4, 5, 7.5, 10)
CAM = dict(good=dict(pixel=1, yaw=.1, beside=1, clock=2), usual=dict(pixel=3, yaw=.3, beside=2, clock=5), rough=dict(pixel=5, yaw=.5, beside=5, clock=10))      # 95 %: px, deg, mm, ms; guesses
NEED_FRAME, SETTLE, KEEP = 1 / 3, .05, .25                                   # share of the height; s before the grasp at which the correction is complete, s after it until which it is kept
REASONS = ('good', 'beside the picture', 'above or below the picture', 'behind the gripper', 'too near or behind the camera')
save = lambda n, o: json.dump(o, open(F.RESULTS / f'wrist_{n}.json', 'w'), indent=1)
pct = lambda m: 100 * float(m.double().mean())


# ------------------------------------------------------------------ the gripper in the picture
def meshes(links=None):
    """{link: triangles [M, 3, 3]} in the frame of the gripper (TCP, x forward, y left, z up), fingers open."""
    import xml.etree.ElementTree as ET

    import gripper as G
    import numpy as np
    import trimesh
    r = ET.parse(LI.URDF).getroot()
    J = {j.find('child').get('link'): j for j in r.findall('joint')}
    links = links or ('Gripper_Base_Link', 'Gripper_Rotate_Link', 'Finger_1_Link', 'Finger_1_Linear_Guide_Block_Link', 'IR_Break_Sensor_1_Link', 'Finger_2_Link', 'Finger_2_Linear_Guide_Block_Link', 'IR_Break_Sensor_2_Link', 'Gripper_Motor_Link', 'Gripper_Rail_Link')
    base = LI.pose('Gripper_Base_Link').inverse().numpy()
    out = {}
    for l in r.findall('link'):
        n = l.get('name')
        if n not in links:
            continue
        M = LI.pose(n).numpy().copy()
        up = n
        while up in J and not up.startswith('Finger_1_Link') and not up.startswith('Finger_2_Link') and up != 'Gripper_Base_Link':
            up = J[up].find('parent').get('link')
        if up in ('Finger_1_Link', 'Finger_2_Link'):
            M[:3, 3] += LI.pose(up).numpy()[:3, :3] @ np.array([0, -1, 0]) * G.TRAVEL
        v = l.find('visual')
        o = v.find('origin')
        x, a = (([float(q) for q in o.get(k, '0 0 0').split()] if o is not None else [0., 0., 0.]) for k in ('xyz', 'rpy'))
        V = trimesh.transformations.euler_matrix(*a, 'sxyz')
        V[:3, 3] = x
        name = v.find('geometry/mesh').get('filename').split('/')[-1]
        m = trimesh.load(str(LI.URDF).split('/urdf/urdf_zentai')[0] + '/meshes/' + name)
        q = trimesh.transform_points(m.vertices, base @ M @ V)
        q = np.stack((q[:, 0] - .1076, -q[:, 1], -q[:, 2]), 1)
        out[n] = torch.tensor(q[m.faces], dtype=torch.float32, device=DEV)
    return out


def to_camera(q, mount=None):
    """Points [.., 3] in the frame of the gripper -> forward, left, up of the camera."""
    m = mount or MOUNT
    x, z, b = q[..., 0] - m['x'], q[..., 2] - m['z'], m['down'] * D
    return torch.stack((math.cos(b) * x - math.sin(b) * z, q[..., 1], math.sin(b) * x + math.cos(b) * z), -1)


def mask(tri, mount=None, nu=160, nv=90):
    """Depth of the gripper in the picture [nv, nu], inf where it is free."""
    t = to_camera(tri, mount)
    t = t[(t[..., 0] > .002).any(-1)]
    u = (torch.arange(nu, device=DEV) + .5) / nu * W_ - W_ / 2
    v = (torch.arange(nv, device=DEV) + .5) / nv * H_ - H_ / 2
    V, U = torch.meshgrid(v, u, indexing='ij')
    d = torch.stack((torch.ones_like(U), -U / FOCAL, -V / FOCAL), -1).flatten(0, 1)      # u to the right, v down
    a, e1, e2 = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    out = []
    for q in d.split(1200):
        p = torch.linalg.cross(q[:, None].expand(-1, len(t), -1), e2[None].expand(len(q), -1, -1))
        det = (p * e1).sum(-1)
        det = torch.where(det.abs() < 1e-12, torch.full_like(det, 1e-12), det)
        s = -a[None]
        b1 = (s * p).sum(-1) / det
        r = torch.linalg.cross(s.expand(len(q), -1, -1), e1[None].expand(len(q), -1, -1))
        b2 = (r * q[:, None]).sum(-1) / det
        w = (r * e2).sum(-1) / det
        ok = (b1 >= 0) & (b2 >= 0) & (b1 + b2 <= 1) & (w > .002)
        out.append(torch.where(ok, w, torch.inf).amin(1))
    return torch.cat(out).view(nv, nu)


# ------------------------------------------------------------------ what a picture shows
def at(P, t):
    """Pose and speed of the plan at the times t [N, K] (s since the start), between the 100 Hz samples -> p, v [N, K, 5]"""
    x = (t / .01 - 1).clamp_min(0)
    i = x.floor().long().clamp_max(P['R'][0].shape[1] - 2)
    w = (x - i).clamp(0, 1)[..., None]
    f = lambda R: R.gather(1, i[..., None].expand(-1, -1, 5)) * (1 - w) + R.gather(1, i[..., None].expand(-1, -1, 5) + 1) * w
    return f(P['R'][0]), f(P['R'][1])


def into_gripper(p, q):
    """World points q [N, K, .., 3] in the frame of the gripper at the poses p [N, K, 5]."""
    sh = (*p.shape[:2], *([1] * (q.dim() - 3)))
    d = q - p[..., :3].view(*sh, 3)
    c, s, cp, sp = (x.view(sh) for x in (p[..., 3].cos(), p[..., 3].sin(), p[..., 4].cos(), p[..., 4].sin()))
    a, l = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]
    return torch.stack((cp * a - sp * d[..., 2], l, sp * a + cp * d[..., 2]), -1)


def eye_of(p, mount=None):
    """Lens in the world [N, K, 3]."""
    m = mount or MOUNT
    c, s, cp, sp = p[..., 3].cos(), p[..., 3].sin(), p[..., 4].cos(), p[..., 4].sin()
    a = cp * m['x'] + sp * m['z']
    return p[..., :3] + torch.stack((c * a, s * a, -sp * m['x'] + cp * m['z']), -1)


def picture(p, s, M, mount=None, nh=12, na=9):
    """p [N, K, 5] -> dict [N, K]."""
    N, K = p.shape[:2]
    e, R = eye_of(p, mount), (s['d'] / 2)[:, None]
    r = s['obj'][:, None, :2] - e[..., :2]
    rho, b = r.norm(dim=-1).clamp_min(1e-3), torch.atan2(r[..., 1], r[..., 0])
    g = torch.asin((R / rho).clamp_max(.999))
    z = s['top'][:, None] + s['h'][:, None] * (torch.arange(nh, device=DEV) + .5) / nh      # [N, nh]
    side = lambda a: torch.cat((s['obj'][:, None, None, :2] + R[..., None, None] * torch.stack((a.cos(), a.sin()), -1)[:, :, None].expand(N, K, nh, 2), z[:, None, :, None].expand(N, K, nh, 1)), -1)
    lft, rgt = side(b + math.pi / 2 + g), side(b - math.pi / 2 - g)          # where the lines of sight touch the cylinder: 90 deg + g from the direction to its axis
    an = b[..., None] + math.pi + (torch.arange(na, device=DEV) + .5 - na / 2) / na * (math.pi - 2 * g[..., None])
    face = torch.stack([side(an[..., i]) for i in range(na)], 3).flatten(2, 3)
    th = torch.arange(16, device=DEV) / 16 * 2 * math.pi
    rim = torch.cat((s['obj'][:, None, None, :2] + R[..., None, None] * torch.stack((th.cos(), th.sin()), -1)[None, None], (s['top'] + s['h'])[:, None, None, None].expand(N, 1, 16, 1)), -1).expand(N, K, 16, 3)
    low = torch.cat((s['obj'][:, None, None, :2] + R[..., None, None] * torch.stack(((b[..., None] + math.pi + (th - math.pi) / 2).cos(), (b[..., None] + math.pi + (th - math.pi) / 2).sin()), -1), s['top'][:, None, None, None].expand(N, K, 16, 1)), -1)
    q = torch.cat((lft, rgt, face, rim, low), 2)
    c = to_camera(into_gripper(p, q), mount)
    x = c[..., 0]
    ahead = x > .03
    u, v = -FOCAL * c[..., 1] / x.clamp_min(.03), -FOCAL * c[..., 2] / x.clamp_min(.03)
    wide, high = ahead & (u.abs() < W_ / 2), ahead & (v.abs() < H_ / 2)
    nv, nu = M.shape
    iu, iv = ((u + W_ / 2) / W_ * nu).long().clamp(0, nu - 1), ((v + H_ / 2) / H_ * nv).long().clamp(0, nv - 1)
    inp = wide & high
    clear = inp & ~(M[iv, iu] < x)
    above = (e[..., 2] > (s['top'] + s['h'])[:, None])[..., None]
    L, Q, fa = slice(0, nh), slice(nh, 2 * nh), slice(2 * nh, 2 * nh + nh * na)
    both = lambda m: (m[..., L] & m[..., Q]).float().mean(-1) >= NEED_FRAME
    good = both(clear)
    why = torch.where(good, 0, torch.where(~ahead[..., :2 * nh].all(-1), 4, torch.where(~both(wide), 1, torch.where(~both(inp), 2, 3))))
    vis = clear[..., fa]
    lo, hi = (lambda y, m, w: torch.where(m, y, w))(u, clear, 1e9).amin(-1), torch.where(clear, u, -1e9).amax(-1)
    ax = torch.cat((s['obj'][:, None, :2].expand(N, K, 2), (s['top'] + s['h'] / 2)[:, None, None].expand(N, K, 1)), -1)[:, :, None]
    ca = to_camera(into_gripper(p, ax), mount)[:, :, 0]
    ua = -FOCAL * ca[..., 1] / ca[..., 0].clamp_min(.03)
    mid = (u[..., L] + u[..., Q])[..., nh // 2] / 2
    return dict(good=good, why=why, any_part=(vis.float().mean(-1) > .05), everything=clear[..., :2 * nh].all(-1) & clear[..., 2 * nh + nh * na + 16:].all(-1) & (clear[..., 2 * nh + nh * na:2 * nh + nh * na + 16].all(-1) | ~above[..., 0]),
                hidden_by_the_gripper=(inp & ~clear)[..., fa].float().sum(-1) / inp[..., fa].float().sum(-1).clamp_min(1), width=u.amax(-1) - u.amin(-1), height=v.amax(-1) - v.amin(-1), rho=rho, los=b, eye=e, u=ua, middle_of_the_sides=mid - ua, middle_of_the_box=(lo + hi) / 2 - ua, above=e[..., 2] - s['top'][:, None])


def frames(P, s, M, seed=5, last=1.6, mount=None, part=512):
    """All pictures of the last 1.6 s, oldest first. -> dict [N, K], with t (s before the grasp, < 0 ..)"""
    N, K = len(s['top']), round(last * HZ)
    ph = torch.rand(N, generator=torch.Generator().manual_seed(seed)).to(DEV) / HZ
    t = -(torch.arange(K, device=DEV).flip(0)[None] / HZ + ph[:, None])
    out = []
    for i in torch.arange(N, device=DEV).split(part):
        q = {k: x[i] if torch.is_tensor(x) and x.dim() and len(x) == N else x for k, x in s.items()}
        p, v = at({'R': [x[i] for x in P['R'][:2]]}, P['tg'][i, None] + t[i])
        out.append(picture(p, q, M, mount) | dict(p=p, v=v))
    o = {k: torch.cat([x[k] for x in out]) for k in out[0]} | dict(t=t)
    early = P['tg'][:, None] + t < .01                                       # before the start: no picture
    o['good'], o['any_part'], o['everything'] = (o[k] & ~early for k in ('good', 'any_part', 'everything'))
    return o | dict(early=early)


def sides(c):
    """Groups of the starts."""
    from main5 import side_of
    P, s, f = c.P0, c.s, c.P0['fine']
    al, pi = P['alpha'].abs() / D, P['grasp'][:, 4] / D
    v = at(P, P['tg'][:, None])[1][:, 0, :2].norm(dim=-1)
    sd = side_of(s).to(DEV)
    b = lambda n, x, e: {f'{n} {a} .. {z}': f & (x >= a) & (x < z) for a, z in zip(e, e[1:])}
    return {'all': f} | b('alpha', al, (0, 15, 30, 45, 51)) | b('pitch', pi, (0, 13, 17, 31)) | b('speed', v, (0, .95, 1.15, 9)) | b('diameter', 1000 * s['d'], (30, 35, 40, 45, 51)) | {f'start {k}': f & (sd == i) for i, k in enumerate(('front', 'side', 'behind'))}


def seen(o, m):
    """One group: shares in %, unit: start."""
    g, t = o['good'][m], o['t'][m]
    q = lambda x: [float(v) for v in x.double().quantile(torch.tensor([.1, .5, .9], device=DEV, dtype=torch.double))] if len(x) else None
    run = torch.zeros(len(g), device=DEV)
    best = run.clone()
    for k in range(g.shape[1]):
        run = torch.where(g[:, k], run + 1, 0.)
        best = torch.maximum(best, run)
    any_ = g.any(1)
    last = torch.where(g, -t, 9.).amin(1)
    r = dict(motions=int(m.sum()), pictures_good=q(g.float().sum(1)), longest_run_s=q(best / HZ), last_good_s_before=q(last[any_]), **{f'a_good_one_{a}_s_before_or_earlier': pct((g & (t <= -a)).any(1)) for a in TIMES}, **{f'a_good_one_between_1_and_{a}_s': pct((g & (t <= -a) & (t >= -1.)).any(1)) for a in (.5, .3)})
    return r


def sight():
    c, tri = ND.Case(), torch.cat(list(meshes().values()))
    M = mask(tri)
    o = frames(c.P0, c.s, M)
    G = sides(c)
    f = G['all']
    out = dict(note=__doc__, camera=dict(focal_px=FOCAL, half_width_deg=math.atan(W_ / 2 / FOCAL) / D, half_height_deg=math.atan(H_ / 2 / FOCAL) / D, mount=MOUNT, gripper_covers_of_the_picture=pct(torch.isfinite(M)), rows_covered_from_below=[pct(torch.isfinite(M[i])) for i in range(0, 90, 10)]), groups={k: seen(o, m) for k, m in G.items()}, moments={}, places={})
    for a in (1.5, *TIMES, .1):
        i = (o['t'] + a).abs().argmin(1)
        n = torch.arange(len(i), device=DEV)
        g = lambda k: o[k][n, i][f]
        w = g('good')
        vis = {k: [float(x) for x in g(k)[w].quantile(torch.tensor([.1, .5, .9], device=DEV))] for k in ('width', 'height', 'rho', 'hidden_by_the_gripper')} if bool(w.any()) else {}
        mm = lambda k: [float(x) for x in (1000 * g(k).abs() / FOCAL * g('rho'))[w].quantile(torch.tensor([.5, .95], device=DEV))] if bool(w.any()) else None
        e, e2 = (at(c.P0, c.P0['tg'][:, None] - a + q)[0] for q in (0., .001))
        du = (picture(e2, c.s, M)['u'] - picture(e, c.s, M)['u']).abs()[:, 0][f]
        out['moments'][str(a)] = dict(good=pct(w), some_part=pct(g('any_part')), everything=pct(g('everything')), why={r: pct(g('why') == j) for j, r in enumerate(REASONS)}, of_the_good_ones=vis, middle_of_the_two_sides_against_the_axis_mm=mm('middle_of_the_sides'), middle_of_the_visible_box_against_the_axis_mm=mm('middle_of_the_box'), picture_moves_px_per_ms=[float(x) for x in du[w].quantile(torch.tensor([.5, .95], device=DEV))] if bool(w.any()) else None)
        print(a, FI.shown(out['moments'][str(a)], 1), flush=True)
    for e in ('E1', 'E2', 'E3b', 'E0'):
        k = c if e == 'E1' else ND.Case(e)
        out['places'][e] = seen(o if e == 'E1' else frames(k.P0, k.s, M), k.P0['fine'])
    for k, v in out['groups'].items():
        print(k, FI.shown(v, 2))
    print({k: round(v['a_good_one_0.5_s_before_or_earlier'], 1) for k, v in out['places'].items()}, out['camera'])
    out['mountings'] = mountings(c, tri)
    save('sight', out)


def mountings(c, tri):
    """Other angles and places of the same camera. apart: smallest distance between the housing and the other parts of the gripper and the wrist [mm] (0.0: they touch or overlap; that of today is the reference)."""
    import trimesh
    near = torch.cat([x for x in meshes().values()] + [meshes(('Wrist_Twist_Link',))['Wrist_Twist_Link']])
    cam = meshes(('Camera_Link',))['Camera_Link']
    world = trimesh.Trimesh(near.cpu().numpy().reshape(-1, 3), torch.arange(3 * len(near)).view(-1, 3).numpy(), process=False)
    pc, _ = trimesh.sample.sample_surface(trimesh.Trimesh(cam.cpu().numpy().reshape(-1, 3), torch.arange(3 * len(cam)).view(-1, 3).numpy(), process=False), 1200, seed=0)
    pc = torch.tensor(pc, dtype=torch.float32, device=DEV)
    wp, _ = trimesh.sample.sample_surface(world, 60000, seed=0)
    wp = torch.tensor(wp, dtype=torch.float32, device=DEV)
    G = sides(c)
    out = {}
    for name, m in {**{f'down {b}': dict(MOUNT, down=float(b)) for b in (0, 5, 10, 15, 20, 30)}, **{f'down {b}, {n}': dict(MOUNT, down=float(b), **k) for b in (0, 10, 20) for n, k in {'30 mm higher': dict(z=.1), '60 mm higher': dict(z=.13), '50 mm back': dict(x=-.1336), '100 mm back': dict(x=-.1836), '30 mm forward': dict(x=-.0536)}.items()}}.items():
        b = m['down'] * D
        r = pc - torch.tensor([MOUNT['x'], 0, MOUNT['z']], device=DEV)
        q = torch.stack((math.cos(b) * r[:, 0] + math.sin(b) * r[:, 2] + m['x'], r[:, 1], -math.sin(b) * r[:, 0] + math.cos(b) * r[:, 2] + m['z']), 1)
        apart = 1000 * float(torch.cdist(q, wp).amin())
        M = mask(tri, m)
        o = frames(c.P0, c.s, M, mount=m)
        out[name] = dict(apart_mm=apart, lowest_point_above_the_tcp_mm=1000 * float(q[:, 2].amin()), covered=pct(torch.isfinite(M)), **{k: {a: pct((o['good'] & (o['t'] <= -a) & (o['t'] >= -1.))[G[k]].any(1)) for a in (.5, .3, .2)} for k in ('all', 'alpha 0 .. 15', 'alpha 15 .. 30', 'alpha 30 .. 45', 'alpha 45 .. 51')})
        print(name, FI.shown(out[name], 1), flush=True)
    return out


# ------------------------------------------------------------------ place of the object
def choose(o, tau, delay=0.):
    """Last good picture that is there tau seconds before the grasp (taken `delay` earlier), not older than 0.25 s more. -> index, is there one"""
    ok = o['good'] & (o['t'] <= -tau - delay) & (o['t'] >= -tau - delay - .25)
    i = torch.where(ok, torch.arange(ok.shape[1], device=DEV)[None], -1).amax(1)
    return i.clamp_min(0), i >= 0


def look_of(o, i):
    n = torch.arange(len(i), device=DEV)
    r = torch.stack((o['los'][n, i].cos(), o['los'][n, i].sin()), 1)
    return r, ND.left(r), o['rho'][n, i], o['u'][n, i], o['above'][n, i], o['v'][n, i], o['eye'][n, i], o['p'][n, i]


def carried(P, s, t, late):
    """Object seen at t, but the pose of the gripper `late` s later is used: error of the place in the world [N, 2]."""
    p, q = (at(P, (P['tg'] + x)[:, None])[0] for x in (t, t + late))
    b = torch.cat((s['obj'][:, :2], (s['top'] + s['h'] / 2)[:, None]), 1)[:, None]
    l = into_gripper(p, b)[:, 0]
    q = q[:, 0]
    c, z, cp, sp = q[:, 3].cos(), q[:, 3].sin(), q[:, 4].cos(), q[:, 4].sin()
    a = cp * l[:, 0] + sp * l[:, 2]
    return torch.stack((q[:, 0] + c * a - z * l[:, 1], q[:, 1] + z * a + c * l[:, 1]), 1) - s['obj'][:, :2]


def unit_effects(c, o, i):
    """Error of the place across the line of sight by one px, one deg of the camera, one mm beside, one ms of the clock [m], and the line of sight."""
    r, n, rho, u, ab, v, eye, p = look_of(o, i)
    px = 1 / (FOCAL * (1 + (u / FOCAL).square()))
    k = torch.arange(len(i), device=DEV)
    clock = (carried(c.P0, c.s, o['t'][k, i], .001) * n).sum(1)
    return r, n, rho, ab, dict(pixel=rho * px, yaw=rho * D, beside=.001 * torch.ones_like(rho), clock=clock)


def lidar_errors(tau, grade='usual', way='B', v=1., n=256):
    """Draws nothing: covariance [n, 2, 2] of the place from the LiDAR at the given time before the grasp, in world axes, for the first n starts."""
    key = (way, n)
    if key not in _ways:
        s, c = DR.starts(n)
        _ways[key] = (DR.Way(way, s), c)
    w, c = _ways[key]
    C, E, hz, ez, ok = w.at(v, tau)
    S = C + torch.einsum('nki,nkj,k->nij', E, E, DR.levels(grade).square())
    u = torch.stack((c.way['travel']['travel'], c.way['travel']['left']), 1).double()
    S = torch.einsum('nai,nij,nbj->nab', u, S, u)                            # along, across the travel
    h = (hz.square() + (ez.square() * DR.levels(grade).square()).sum(1)).sqrt()
    return torch.where(ok[:, None, None], S, torch.eye(2, device=DEV, dtype=torch.double) * .1 ** 2), torch.where(torch.isfinite(h), h, .01)


_ways = {}


def like(S, N):
    return S[torch.arange(N, device=DEV) % len(S)]


def drawn(S, g, draws):
    """Normal errors [draws, N, 2] with the covariances S [N, 2, 2]."""
    L = torch.linalg.cholesky(S + 1e-12 * torch.eye(2, device=DEV, dtype=S.dtype))
    return torch.einsum('nij,dnj->dni', L, torch.randn(draws, len(S), 2, generator=g, device=DEV, dtype=S.dtype)).float()


def shares(x, ok, f):
    """|x| [draws, N] in m against the needs: of all allowed plans (without a picture: not reached) and of those with one."""
    y = 1000 * x.abs()
    q = y[:, f & ok].flatten().double()
    if q.numel() < 20:
        return dict(with_a_picture=pct((ok & f)[f]))
    step = max(len(q) // 1000000, 1)
    return dict(with_a_picture=pct(ok[f]), of_all={str(a): 100 * float(((y <= a) & ok)[:, f].double().mean()) for a in WITHIN}, of_the_seen={str(a): 100 * float((q <= a).double().mean()) for a in WITHIN}, error_50_90_95_99_mm=[float(v) for v in q[::step].quantile(torch.tensor([.5, .9, .95, .99], device=DEV, dtype=torch.double))])


def measured(c, o, tau, delay, grade, g, draws, how='B', top=.005):
    """Error of the place [draws, N, 2] (along, across the travel) known tau before the grasp. A LiDAR alone | B direction from the picture, distance from the LiDAR | C distance from the height of the board: the lower edge of the object on a plane that is wrong by `top` (95 %) | D directions of all good pictures of the last 0.7 s, no distance from elsewhere | BD: those with the LiDAR"""
    N, f = len(c.s['top']), c.P0['fine']
    W = torch.stack((c.way['travel']['travel'], c.way['travel']['left']), 1)  # [N, 2, 2]
    S = like(lidar_errors(tau + delay)[0], N)
    eL = drawn(S, g, draws)
    if how == 'A':
        return eL, torch.ones(N, dtype=torch.bool, device=DEV)
    i, ok = choose(o, tau, delay)
    r, n, rho, ab, U = unit_effects(c, o, i)
    sd = {k: x / 1.96 for k, x in CAM[grade].items()}
    z = {k: torch.randn(draws, N, generator=g, device=DEV) * x for k, x in sd.items()}
    world = lambda e: torch.einsum('dna,nai->dni', e, W)
    back = lambda e: torch.einsum('dni,nai->dna', e, W)
    if how in 'BC':
        side = sum(z[k] * U[k][None] for k in z)
        if how == 'B':
            along = (world(eL) * r[None]).sum(-1)
        else:
            tan = (ab / (rho - c.s['d'] / 2).clamp_min(.02)).clamp_min(.02)
            dz = torch.randn(draws, N, generator=g, device=DEV) * top / 1.96
            dv = torch.randn(draws, N, generator=g, device=DEV) * ((sd['pixel'] / FOCAL) ** 2 + (sd['yaw'] * D) ** 2) ** .5
            along = dz / tan + dv * rho * (tan + 1 / tan)
        return back(along[..., None] * r[None] + side[..., None] * n[None]), ok
    w = o['good'] & (o['t'] <= -tau - delay) & (o['t'] >= -tau - delay - .7)
    A, B = torch.zeros(N, 2, 2, device=DEV, dtype=torch.double), torch.zeros(draws, N, 2, device=DEV, dtype=torch.double)
    for k in range(w.shape[1]):
        if not bool(w[:, k].any()):
            continue
        _, n_, rho_, _, U_ = unit_effects(c, o, torch.full((N,), k, device=DEV))
        q = w[:, k] / (rho_ / FOCAL * max(sd['pixel'], .2)).square()
        e = sum(z[h] * U_[h][None] for h in ('yaw', 'beside', 'clock')) + torch.randn(draws, N, generator=g, device=DEV) * sd['pixel'] * U_['pixel'][None]
        A += (q[:, None, None] * n_[:, :, None] * n_[:, None]).double()
        B += (e * q)[..., None].double() * n_[None].double()
    if how == 'BD':
        Wd = W.double()
        Q = torch.linalg.inv(torch.einsum('nai,nab,nbj->nij', Wd, S, Wd))
        A, B = A + Q, B + torch.einsum('nij,dnj->dni', Q, world(eL).double())
    good = torch.linalg.eigvalsh(A)[:, 0] > 1.
    X = torch.einsum('nij,dnj->dni', torch.linalg.inv(torch.where(good[:, None, None], A, torch.eye(2, device=DEV, dtype=torch.double))), B)
    return back(X.float()), good & w.any(1)


def fix(draws=16):
    c = ND.Case()
    M = mask(torch.cat(list(meshes().values())))
    o, f, N = frames(c.P0, c.s, M), c.P0['fine'], len(c.s['top'])
    left = c.way['travel']['left']
    g = torch.Generator(device=DEV).manual_seed(17)
    G = sides(c)
    out = dict(note=measured.__doc__, lidar='way B, 1 m/s, errors `usual` of drive.py', grades_95=CAM, pixels={}, delay={}, ways={}, by_alpha={}, directions={})
    for tau in TIMES:
        i, ok = choose(o, tau)
        r, n, rho, ab, U = unit_effects(c, o, i)
        k = (n * left).sum(1)
        m = f & ok
        out['directions'][str(tau)] = dict(picture_sideways_against_across_the_travel_deg=[float(x) for x in (torch.acos(k.abs().clamp_max(1)) / D)[m].quantile(torch.tensor([.5, .95], device=DEV))], gripper_left_against_across_the_travel_deg=[float(x) for x in (c.P0['alpha'].abs() / D)[m].quantile(torch.tensor([.5, .95], device=DEV))], along_the_edge_against_across_the_travel_deg=[float(x) for x in (torch.acos((c.way['edge']['along'] * left).sum(1).abs().clamp_max(1)) / D)[m].quantile(torch.tensor([.5, .95], device=DEV))], depression_to_the_lower_edge_deg=[float(x) for x in (torch.atan(ab / rho) / D)[m].quantile(torch.tensor([.1, .5, .9], device=DEV))])
        out['pixels'][str(tau)] = {str(x): shares((x * U['pixel'] * k)[None], ok, f) for x in PIXELS} | dict(one_px_mm=[float(x) for x in (1000 * U['pixel'])[m].quantile(torch.tensor([.5, .95], device=DEV))], one_deg_mm=float((1000 * U['yaw'])[m].median()), one_ms_mm=[float(x) for x in (1000 * (U['clock'] * k).abs())[m].quantile(torch.tensor([.5, .95], device=DEV))])
    for L in DELAYS:
        r = out['delay'][str(L)] = {}
        for tau in (.5, .3):
            i, ok = choose(o, tau, .001 * L)
            t = o['t'][torch.arange(N, device=DEV), i]
            e = lambda late: (carried(c.P0, c.s, t, late) * left).sum(1)[None]
            r[str(tau)] = dict(pose_of_the_moment_of_use=shares(e(-tau - t), ok, f), pose_of_the_picture={f'clock wrong by {q} ms': shares(e(.001 * q), ok, f) for q in (0, 2, 5, 10)}, carried_on_to_now_besides_mm=1000 * .01 * .001 * L * 1.1)
    for tau in TIMES:
        out['ways'][str(tau)], out['by_alpha'][str(tau)] = {}, {}
        for gr in CAM:
            q = out['ways'][str(tau)][gr] = {}
            for h in ('A', 'B', 'C', 'D', 'BD'):
                e, ok = measured(c, o, tau, .05, gr, g, draws, h)
                q[h] = dict(across=shares(e[..., 1], ok, f), along=shares(e[..., 0], ok, f))
                if gr == 'usual' and h == 'B':
                    out['by_alpha'][str(tau)] = {a: shares(e[..., 1], ok, m) for a, m in G.items() if a.startswith('alpha')}
        print(tau, {gr: {h: [round(v['across']['with_a_picture'])] + [round(v['across'].get('of_the_seen', {}).get(str(a), 0)) for a in (4, 5, 10)] + [round(v['along'].get('error_50_90_95_99_mm', [0, 0, 0])[2], 1)] for h, v in q.items()} for gr, q in out['ways'][str(tau)].items()}, flush=True)
    save('fix', out)
    print(FI.shown(out['pixels']['0.5'], 1)), print(FI.shown(out['directions'], 1))
    print({L: {t: [round(x['pose_of_the_moment_of_use'].get('error_50_90_95_99_mm', [0] * 4)[j], 1) for j in (0, 2)] + [round(x['pose_of_the_picture']['clock wrong by 5 ms'].get('error_50_90_95_99_mm', [0] * 4)[2], 1)] for t, x in r.items()} for L, r in out['delay'].items()})


# ------------------------------------------------------------------ the way
def blend(t, a, b):
    """0 -> 1 between a and b (s) without jumps of speed and acceleration: value and three derivatives."""
    T_ = (b - a).clamp_min(1e-3)
    x = ((t - a) / T_).clamp(0, 1)
    on = (t > a) & (t < b)
    return x ** 3 * (10 - 15 * x + 6 * x * x), on * 30 * x * x * (1 - x) ** 2 / T_, on * 60 * x * (1 - x) * (1 - 2 * x) / T_ ** 2, on * 60 * (1 - 6 * x + 6 * x * x) / T_ ** 3


def over(P, move, tau, until=SETTLE):
    """D: the shift `move` [N, 2] laid over the way: begins tau before the grasp, is whole 0.05 s before it, kept until 0.25 s after it, gone again within at most 1 s and before the exit."""
    L = P['R'][0].shape[1]
    t = (torch.arange(1, L + 1, device=DEV) * .01)[None]
    tg, end = P['tg'][:, None], P['ticks'][:, None] * .01
    a = blend(t, tg - tau, tg - until)
    b0 = tg + KEEP
    b = blend(t, b0, torch.minimum(b0 + 1., torch.maximum(end - .02, b0 + .2)))
    on = (t <= end)[..., None]
    return dict(P, R=[torch.cat((R[..., :2] + (x - y)[..., None] * move[:, None] * on, R[..., 2:]), -1) for R, x, y in zip(P['R'], a, b)])


def rebuilt(P, move, tau):
    """C: a new curve of 5th degree with the same numbers of the network, from the state tau before the grasp to the old state at the grasp, shifted; the same time. After the grasp the old way, the shift leaves as in over() (the way out has more than one piece; one single piece would be another way)."""
    import motion as M
    n, L = torch.arange(len(move), device=DEV), P['R'][0].shape[1]
    ig = (P['tg'] / .01).round().long().clamp(2, L) - 1
    i0 = (ig - round(tau / .01)).clamp_min(0)
    s0, sg = ([x[n, i] for x in P['R'][:3]] for i in (i0, ig))
    sg[0] = sg[0] + torch.nn.functional.pad(move, (0, 3))
    k, T_ = torch.arange(L, device=DEV)[None], (ig - i0) * .01
    q = M.poly(M.quintic(*s0, *sg, T_), ((k - i0[:, None]) * .01).clamp(min=0.).minimum(T_[:, None]))
    m = ((k > i0[:, None]) & (k <= ig[:, None]))[..., None] & (torch.arange(5, device=DEV) < 4)      # the pitch stays as it was
    later = (k > ig[:, None])[..., None]
    return dict(P, R=[torch.where(m, y, torch.where(later, z, x)) for x, y, z in zip(P['R'], q, over(P, move, tau)['R'])])


def again(c, P, told, tau):
    """B: V8 is asked again, from the state tau before the grasp, with the estimate `told`."""
    import train5 as T5
    n, L = torch.arange(len(P['tg']), device=DEV), P['R'][0].shape[1]
    i0 = ((P['tg'] - tau) / .01).round().long().clamp(1, L) - 1
    p, v, a = (x[n, i0] for x in P['R'][:3])
    q = T5.ready({k: x for k, x in told.items() if torch.is_tensor(x) and k != 'room'} | dict(p0=p[:, :4], v0=v[:, :4], a0=a[:, :4]))
    Q = ES.planned(c.actor, c.form, q, q)
    N = len(n)
    L2 = int((i0 + 1 + Q['ticks']).max())
    k = torch.arange(L2, device=DEV)[None]
    R = []
    for x, y in zip(P['R'], Q['R']):
        X, Y = (torch.nn.functional.pad(z, (0, 0, 0, max(L2 - z.shape[1], 0))) for z in (x, y))
        j = (k - i0[:, None] - 1).clamp(0, L2 - 1)
        R.append(torch.where((k <= i0[:, None])[..., None], X[:, :L2], Y.gather(1, j[..., None].expand(N, L2, 5))))
    base = (i0 + 1) * .01
    return dict(Q, R=R, ticks=i0 + 1 + Q['ticks'], tg=base + Q['tg'], fine=P['fine'] & Q['fine'], pitch_jump=p[:, 4].abs() / D), Q['tg']


def strain(P, v_max, since):
    """Largest share of the limits (speed, acceleration, jerk; all groups) from `since` [N] s on."""
    import motion as M
    t = (torch.arange(1, P['R'][0].shape[1] + 1, device=DEV) * .01)[None]
    on = (t >= since[:, None]) & (t <= P['ticks'][:, None] * .01)
    lim = M.limits(v_max)
    return torch.stack([(M.groups(x) * on[..., None] / lim[:, i, None]).amax((1, 2)) for i, x in enumerate(P['R'][1:])], 1)


def mend():
    c = ND.Case()
    N, f, s = len(c.s['top']), c.P0['fine'], c.s
    left = c.way['travel']['left']
    sg = ((torch.randperm(N, generator=torch.Generator().manual_seed(23)) % 2) * 2. - 1).to(DEV)
    out = dict(note='The plan is made for an object that is believed `mm` beside its place (left and right alike); the whole error is known tau before the grasp. Geometry and function of the search, 2,048 starts', most={}, cases={}, seconds={})
    q3 = lambda x: [float(v) for v in x.double().quantile(torch.tensor([.05, .5, .95], device=DEV, dtype=torch.double))]
    hold = lambda P, w, k: (T.wrap(torch.atan2(*(at(P, P['tg'][:, None])[1][:, 0, j] for j in (1, 0))) - torch.atan2(*(at(w, w['tg'][:, None])[1][:, 0, j] for j in (1, 0)))) / D).abs()[k]
    for tau in TIMES:
        since = c.P0['tg'] - tau - .01
        was = strain(c.P0, s['v_max'], since).amax(1) <= 1.001
        ok = torch.zeros(N, device=DEV)
        alive = f & was
        for mm in [2.5 * i for i in range(1, 25)]:
            r = torch.maximum(strain(over(c.P0, .001 * mm * left, tau), s['v_max'], since).amax(1), strain(over(c.P0, -.001 * mm * left, tau), s['v_max'], since).amax(1)) <= 1.001
            alive = alive & r
            ok = torch.where(alive, mm, ok)
        out['most'][str(tau)] = dict(mm_5_50_95=q3(ok[f]), **{f'at_least_{x}_mm': pct(ok[f] >= x) for x in (5, 10, 15, 20)}, whole_plan_within_the_limits=pct(was[f]))
        for mm in (2, 5, 10, 15, 20):
            e = .001 * mm * sg[:, None] * left
            w = c.plan(dict(obj=e))
            g = f & w['fine']
            r = out['cases'][f'{mm} mm, {tau} s'] = {}
            told = ES.estimated(s, {})
            for k, P in dict(A=w, B=again(c, w, told, tau)[0], C=rebuilt(w, -e, tau), D=over(w, -e, tau)).items():
                o = c.judge(P)
                x = strain(P, s['v_max'], w['tg'] - tau - .01)
                miss = ((at(P, P['tg'][:, None])[0][:, 0, :2] - at(c.P0, c.P0['tg'][:, None])[0][:, 0, :2]) * left).sum(1)
                i = ((w['tg'] - tau) / .01).round().long()
                n = torch.arange(N, device=DEV)
                jump = (P['R'][0][n, i] - P['R'][0][n, i - 1] - .01 * P['R'][1][n, i - 1]).abs()
                r[k] = dict(grasp=100 * float(o['said'].mean()), against_no_error=FI.est(o['said'].double() - c.a['said'].double()), touched=pct(o['touched']), good_way=pct(o['good_way']), board_hit=pct(o['board'] > 1), allowed=pct(P['fine']), within_the_limits=pct((x.amax(1) <= 1.001)[g & P['fine']]), largest_share_of_the_limits=q3(x.amax(1)[g & P['fine']]), grasp_off_across_mm=q3((1000 * miss.abs())[g & P['fine']]),
                            turned_deg=q3(hold(P, w, g & P['fine'])), speed_change=q3((at(P, P['tg'][:, None])[1][:, 0, :2].norm(dim=-1) - at(w, w['tg'][:, None])[1][:, 0, :2].norm(dim=-1)).abs()[g & P['fine']]), grasp_later_s=q3((P['tg'] - w['tg'])[g & P['fine']]), jump_level_mm=1000 * float(jump[g & P['fine']][:, :3].amax()), pitch_jump_deg=q3(P['pitch_jump'][g & P['fine']]) if 'pitch_jump' in P else 0., jerk=float((P['R'][3][..., :2].square().sum(-1).sum(1) * .01)[g & P['fine']].median()))
            print(mm, tau, {k: [round(v[h][0] if isinstance(v[h], list) else v[h], 1) for h in ('grasp', 'touched', 'good_way', 'allowed', 'within_the_limits')] + [round(v['grasp_off_across_mm'][1], 1)] for k, v in r.items()}, flush=True)
    one = {k: x[:1] if torch.is_tensor(x) and x.dim() and len(x) == N else x for k, x in s.items()}
    import candidates as Cn
    from .train import observe
    k1 = ND.Case(s=Cn.tile(s, torch.zeros(1, dtype=torch.long, device=DEV)))
    for k, fn in dict(B=lambda: again(k1, k1.P0, ES.estimated(k1.s, {}), .5), C=lambda: rebuilt(k1.P0, .01 * left[:1], .5), D=lambda: over(k1.P0, .01 * left[:1], .5)).items():
        t = []
        for _ in range(25):
            torch.cuda.synchronize()
            a = time.time()
            fn()
            torch.cuda.synchronize()
            t.append(1000 * (time.time() - a))
        out['seconds'][k] = [float(x) for x in torch.tensor(t[5:]).quantile(torch.tensor([.5, .9]))]
    save('mend', out)
    print(FI.shown(out['most'], 1)), print('ms', out['seconds'])


MOST = {1.: .04, .75: .04, .5: .02, .3: .0025}                               # m: what 95 % of the plans can still be moved (wrist_mend.json)


def chain(draws=3, delay=.05):
    """REPLACED by loop.py: here the camera looks along the plan without error, the direction of the correction comes from it, and all errors are drawn anew at every look. Kept as it was run. From the first plan to the grasp. Plan: object from the LiDAR 3.6 s before the grasp (way B, 1 m/s, `usual`), board from it + 5 mm: height through the mounting or against the floor in the same points. Then over(), never more than MOST: LiDAR = place from the LiDAR again | picture = direction from the picture, distance from the LiDAR, nothing without a good picture | picture or LiDAR. Only across the travel. Delay 50 ms. Two times: the second correction starts when the first is complete (that one then ends 0.05 s before the second)."""
    c = ND.Case()
    M = mask(torch.cat(list(meshes().values())))
    N, f, s = len(c.s['top']), c.P0['fine'], c.s
    o, W = frames(c.P0, c.s, M), c.way['travel']
    g = torch.Generator(device=DEV).manual_seed(29)
    S0, h0 = lidar_errors(3.6)
    w_ = _ways[('B', 256)][0]
    _, _, hz, ez, _ = w_.at(1., 3.6)
    some = DR.levels('usual') * torch.tensor([k in ('range', 'clock') for k in DR.NAMES], device=DEV)
    hf = (hz.square() + (ez.square() * some.square()).sum(1) + (.002 / 1.96) ** 2).sqrt()
    G, J = sides(c), {}
    out = dict(note=chain.__doc__, most_mm={str(k): 1000 * v for k, v in MOST.items()}, board_sd_mm=dict(mounting=1000 * float(h0.median()), floor=1000 * float(hf.median())), rows={})
    L_, P_, PL = 'LiDAR', 'picture', 'picture or LiDAR'
    todo = [('mounting', 'usual', ()), ('mounting', 'usual', ((.5, PL),)), ('floor', 'usual', ())] + [('floor', gr, x) for gr, x in [('usual', ((a, h),)) for a in (1., .75, .5) for h in (L_, P_, PL)] + [('good', ((.75, PL),)), ('rough', ((.75, PL),)), ('usual', ((1., L_), (.5, P_))), ('usual', ((1., PL), (.5, PL))), ('usual', ((1., L_), (.5, L_)))]]
    for d in range(draws):
        e0 = drawn(like(S0, N), g, 1)[0].clamp(-.1, .1)
        n01 = torch.randn(N, generator=g, device=DEV, dtype=torch.double)
        tops = {k: (like(h[:, None, None], N)[:, 0, 0] * n01).float() + .005 for k, h in dict(mounting=h0, floor=hf).items()}
        first = {k: c.plan(dict(obj=e0[:, :1] * W['travel'] + e0[:, 1:] * W['left'], top=x)) for k, x in tops.items()}
        for k, x in tops.items():
            todo_ = [(k, None, None)] + [q for q in todo if q[0] == k]
            for _, gr, steps in todo_:
                name = f'board from the {k}, ' + ('no error of the object' if steps is None else 'no correction' if not steps else ', then '.join(f'{h} {a} s' for a, h in steps) + f' ({gr})')
                err, ok, lim = e0[:, 1].clone(), torch.ones(N, dtype=torch.bool, device=DEV), torch.ones(N, dtype=torch.bool, device=DEV)
                P = first[k]
                if steps is None:
                    P, err = c.plan(dict(top=x)), 0 * err
                for j, (tau, how) in enumerate(steps or ()):
                    e, ok = measured(c, o, tau, delay, gr, g, 1, 'A' if how == L_ else 'B')
                    new = e[0, :, 1]
                    if how == PL:
                        new = torch.where(ok, new, measured(c, o, tau, delay, gr, g, 1, 'A')[0][0, :, 1])
                        ok = torch.ones_like(ok)
                    move = torch.where(ok, new - err, 0.).clamp(-MOST[tau], MOST[tau])
                    until = .05 if j == len(steps) - 1 else steps[j + 1][0] + .0
                    P = over(P, move[:, None] * W['left'], tau, until)
                    err = err + move
                if steps:
                    lim = strain(P, s['v_max'], P['tg'] - steps[0][0] - .01).amax(1) <= 1.001
                r = c.judge(P)
                near = DR.near(r)
                J.setdefault(name, []).append(dict(said=r['said'].double() * ~near, touched=r['touched'] & f, near=near, off=err.abs() * 1000, fine=P['fine'], lim=lim, ok=ok))
    for name, q in J.items():
        y = {k: torch.stack([x[k] for x in q]) for k in q[0]}
        h = y['fine']
        r = out['rows'][name] = dict(corrected=pct(y['ok'][h]), expected_grasp=100 * float(y['said'].mean()), touched=pct(y['touched']), board_near_or_hit=pct(y['near']), within_the_limits=pct(y['lim'][h]), across={str(a): 100 * float((y['off'] <= a)[h].double().mean()) for a in (*WITHIN, 15)}, across_50_90_95_99_mm=[float(v) for v in y['off'][h].double().quantile(torch.tensor([.5, .9, .95, .99], device=DEV, dtype=torch.double))],
                                     by_alpha={k: dict(grasp=100 * float(y['said'][:, m].mean()), within_10=100 * float((y['off'] <= 10)[:, m].double().mean())) for k, m in G.items() if k.startswith('alpha')})
        print(name, FI.shown({k: v for k, v in r.items() if k != 'by_alpha'}, 1), [round(v['grasp']) for v in r['by_alpha'].values()], flush=True)
    save('chain', out)


def wide():
    """Half width of the picture that would be needed: both sides of the object inside, height not asked. Share of the plans, by half angle."""
    c = ND.Case()
    G, out = sides(c), {}
    for a in (1., .75, .5, .3):
        p = at(c.P0, c.P0['tg'][:, None] - a)[0]
        r = c.s['obj'][:, None, :2] - eye_of(p)[..., :2]
        x = ((T.wrap(torch.atan2(r[..., 1], r[..., 0]) - p[..., 3]).abs() + torch.asin((c.s['d'][:, None] / 2 / r.norm(dim=-1)).clamp_max(1))) / D)[:, 0]
        out[str(a)] = {k: {str(h): pct(x[m] <= h) for h in (24.4, 30, 35, 45, 60, 75, 90)} for k, m in G.items() if k == 'all' or k.startswith('alpha')}
        print(a, FI.shown(out[str(a)], 0))
    save('wide', out)


def figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#898781', 'axes.grid': True, 'grid.color': '#e1e0d9', 'grid.linewidth': .6, 'axes.axisbelow': True, 'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb'})
    get = lambda n: json.load(open(F.RESULTS / n))
    d, si, me, ch = get('drive.json'), get('wrist_sight.json'), get('wrist_mend.json'), get('wrist_chain.json')
    col, ink = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100'], '#52514e'
    fig, ax = plt.subplots(2, 2, figsize=(12.4, 8.4))
    a, x = ax[0, 0], [float(t) for t in DR.TAUS]
    for (w, v, n), k in zip((('B', '1.0', '縁と平行 1 m/s'), ('E', '1.0', '裏から回り込む 1 m/s'), ('D', '1.0', '円弧 1 m/s'), ('A', '1.0', '直進 1 m/s')), col):
        a.plot(x, [d['ways'][w][v][str(t)]['usual']['across']['within']['10'] for t in DR.TAUS], color=k, lw=2, marker='o', ms=5, label=n)
    a.axhline(95, color=ink, lw=1, ls=':'), a.text(3.55, 96, '必要 95 %', color=ink, va='bottom')
    a.set(xlim=(3.7, 0), ylim=(0, 104), xlabel='把持までの残り時間 [s]', ylabel='横方向の誤差が10 mm以内の割合 [%]', title='LiDARだけ（仮定した誤差の等級 usual）')
    a.legend(frameon=False, loc='lower right')
    a = ax[0, 1]
    for (k, n), c_ in zip((('alpha 0 .. 15', '|α| 0〜15°'), ('alpha 15 .. 30', '15〜30°'), ('alpha 30 .. 45', '30〜45°'), ('alpha 45 .. 51', '45〜50°')), col):
        a.plot(TIMES, [si['groups'][k][f'a_good_one_{t}_s_before_or_earlier'] for t in TIMES], color=c_, lw=2, marker='o', ms=5, label=n)
    a.set(xlim=(1.03, .15), ylim=(0, 104), xlabel='把持までの残り時間 [s]', ylabel='使える画像が1枚以上ある割合 [%]', title='手首カメラ（今の取り付け、30 fps）')
    a.legend(frameon=False, loc='lower center', ncol=4, columnspacing=1.2, handlelength=1.4)
    a = ax[1, 0]
    for t, c_ in zip((.75, .5, .3, .2), col):
        a.plot((2, 5, 10, 15, 20), [me['cases'][f'{m} mm, {t} s']['D']['within_the_limits'] for m in (2, 5, 10, 15, 20)], color=c_, lw=2, marker='o', ms=5, label=f'{t} 秒前に開始')
    a.axhline(95, color=ink, lw=1, ls=':')
    a.set(ylim=(-2, 104), xlabel='横方向の補正量 [mm]', ylabel='運動の上限を守る割合 [%]', title='補正曲線を足す方式（D）')
    a.legend(frameon=False, loc='center right')
    a = ax[1, 1]
    rows = [('board from the mounting, no correction', '補正なし、天板は取付角から'), ('board from the floor, no correction', '補正なし、天板は床基準'), ('board from the floor, LiDAR 0.75 s (usual)', 'LiDARで補正 0.75秒前'), ('board from the floor, picture 0.75 s (usual)', '画像だけで補正 0.75秒前'), ('board from the floor, picture or LiDAR 0.75 s (usual)', '画像、なければLiDAR 0.75秒前'), ('board from the floor, picture or LiDAR 1.0 s, then picture or LiDAR 0.5 s (usual)', '同 1.0秒前と0.5秒前の2回'), ('board from the floor, no error of the object', '対象物の誤差なし')]
    v = [ch['rows'][k]['expected_grasp'] for k, _ in rows]
    a.barh(range(len(rows)), v, color=col[0], height=.62), a.set_yticks(range(len(rows)), [n for _, n in rows]), a.invert_yaxis(), a.grid(axis='y', visible=False)
    for i, q in enumerate(v):
        a.text(q + 1, i, f'{q:.0f}', va='center', color='#0b0b0b')
    a.set(xlim=(0, 108), xlabel='幾何計算で見込まれる把持率 [%]（物理試行ではない）', title='最初の計画から把持まで')
    for q in ax.flat:
        q.title.set_fontsize(11), q.tick_params(colors=ink)
    fig.tight_layout(h_pad=2.2, w_pad=2)
    fig.savefig(F.RESULTS / 'figures' / 'wrist.png', dpi=140)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
