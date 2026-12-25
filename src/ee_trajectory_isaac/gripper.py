"""EE model (extraction from the URDF), IR beam, automatic closing.

TCP frame: origin at Gripper_Base_Link (0.1076, 0, 0), x = approach, y = left, z = up. The horizontal grasp turns
Gripper_Base_Link by 180 deg about x, so (x, y, z)_TCP = (x - 0.1076, -y, -z)_G.

`python gripper.py` writes assets/ee.usda and assets/ee_points.json from src/urdf_zentai (read only).
Articulation: world -> x -> y -> z -> yaw (virtual, axis through the TCP) -> ee_base -> finger_1, finger_2.
The joint coordinates (x, y, z, yaw) therefore ARE the TCP pose; Gripper_Base_Link is offset inside ee_base.
Finger_1 and Finger_2 are coupled by a PhysX mimic constraint (the real coupling is the crank Gripper_Rotate_Link
with two rods; the URDF has no such constraint, the MJCF has two tendons).
"""
import json
import math
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROBOT = HERE.parent / 'urdf_zentai'
USD = HERE / 'assets/ee.usda'
POINTS = HERE / 'assets/ee_points.json'

TCP_G = (0.1076, 0.0, 0.0)
TRAVEL = 0.034388                                   # per finger, URDF limit (q = 0 closed)
IR_X = 0.12 - TCP_G[0]                              # beam, TCP frame (URDF origins of IR_Break_Sensor_1/2)
IR_Y0 = 0.0016                                      # sensor face at q = 0 (mesh)
PAD_Y0 = 0.0015                                     # mean inner face near the TCP at q = 0 (mesh, 0.0007..0.0021)
FINGER_X = (0.0701 - TCP_G[0], 0.1451 - TCP_G[0])
BASE_PARTS = ('Gripper_Base_Link', 'Gripper_Motor_Link', 'Gripper_Rail_Link', 'Gripper_Rotate_Link', 'Camera_Link')
FINGERS = {k: (f'Finger_{k}_Link', f'Finger_{k}_Linear_Guide_Block_Link', f'IR_Break_Sensor_{k}_Link') for k in (1, 2)}
JOINTS = ('tcp_x', 'tcp_y', 'tcp_z', 'tcp_yaw', 'slide_1', 'slide_2')


def opening(q):
    """Distance between the finger pads near the TCP for the travel q of one finger."""
    return 2 * (q + PAD_Y0)


# ------------------------------------------------------------------ IR beam
def ir_segment(p, q):
    """Emitter and receiver [N, 3] (world) for the TCP state p [N, 4] and finger travel q [N, 2]."""
    c, s = torch.cos(p[:, 3]), torch.sin(p[:, 3])
    x = torch.full_like(c, IR_X)
    end = lambda y: torch.stack((p[:, 0] + c * x - s * y, p[:, 1] + s * x + c * y, p[:, 2]), -1)
    return end(-(IR_Y0 + q[:, 0])), end(IR_Y0 + q[:, 1])


def segment_cylinder(a, b, centre, axis, r, h):
    """Does the segment a-b [N, 3] meet the solid cylinder (centre [N, 3], unit axis [N, 3], radius r, height h)?"""
    d, m = b - a, a - centre
    dz, mz = (d * axis).sum(-1), (m * axis).sum(-1)
    dr, mr = d - dz[:, None] * axis, m - mz[:, None] * axis
    A, B, C = (dr * dr).sum(-1), (dr * mr).sum(-1), (mr * mr).sum(-1) - r * r
    disc = B * B - A * C
    sq = disc.clamp_min(0).sqrt()
    par = A < 1e-12                                                         # parallel to the axis
    A = A.clamp_min(1e-12)
    lo = torch.where(par, 0., (-B - sq) / A)
    hi = torch.where(par, 1., (-B + sq) / A)
    ok = torch.where(par, C <= 0, disc >= 0)
    flat = dz.abs() < 1e-9                                                  # perpendicular to the axis
    dz = torch.where(flat, 1e-9, dz)
    t1, t2 = (-h / 2 - mz) / dz, (h / 2 - mz) / dz
    lo = torch.where(flat, lo, torch.maximum(lo, torch.minimum(t1, t2)))
    hi = torch.where(flat, hi, torch.minimum(hi, torch.maximum(t1, t2)))
    ok &= ~flat | (mz.abs() <= h / 2)
    return ok & (lo.clamp_min(0) <= hi.clamp_max(1))


def segment_board(a, b, m):
    """Segment against the table board of an OracleMap (both ends are rotated into the table frame)."""
    from map_provider import to_local
    e = torch.stack((a, b), 1)
    l = torch.cat((to_local(e[..., :2], m.centre, m.yaw), e[..., 2:] - (m.top - m.thick / 2)[:, None, None]), -1)
    half = torch.cat((m.half, m.thick[:, None] / 2), -1)
    d = l[:, 1] - l[:, 0]
    d = torch.where(d.abs() < 1e-9, 1e-9, d)
    t1, t2 = (-half - l[:, 0]) / d, (half - l[:, 0]) / d
    return torch.minimum(t1, t2).amax(-1).clamp_min(0) <= torch.maximum(t1, t2).amin(-1).clamp_max(1)


# ------------------------------------------------------------------ automatic closing
class GripperControl:
    """OPEN -> (IR) -> CLOSING -> HOLDING, latched until the reset. HOLDING only means that the fingers stopped;
    it says nothing about a successful grasp. The policy never commands the gripper."""

    def __init__(self, cfg, N, device):
        self.cfg, self.N, self.device = cfg, N, device
        z = lambda dt=torch.long: torch.zeros(N, dtype=dt, device=device)
        self.state, self.since_ir, self.still = z(), z(), z()
        self.latched, self.cmd = z(torch.bool), torch.full((N,), TRAVEL, device=device)
        self.speed = torch.full((N,), cfg.close_speed, device=device)
        self.prev_q = self.cmd.clone()

    def reset(self, m):
        for x, v in ((self.state, 0), (self.since_ir, 0), (self.still, 0), (self.latched, False), (self.cmd, TRAVEL),
                     (self.prev_q, TRAVEL)):
            x.masked_fill_(m, v)

    def tick(self, ir, q):
        """ir [N] bool (sensor reading), q [N] mean finger travel -> finger target [N]."""
        c = self.cfg
        if c.ir_noise > 0:
            ir = ir ^ (torch.rand(self.N, device=self.device) < c.ir_noise)
        self.latched |= ir
        self.since_ir += self.latched.long()
        start = (self.state == 0) & (self.since_ir > c.ir_delay_ticks)
        closing = (self.state == 1)
        slow = (q - self.prev_q).abs() / c.tick < c.hold_speed
        self.still = torch.where(closing & slow, self.still + 1, 0)
        self.state = torch.where(start, 1, torch.where(closing & (self.still >= c.hold_ticks), 2, self.state))
        self.cmd = torch.where(self.state > 0, (self.cmd - self.speed * c.tick).clamp_min(0), self.cmd)
        self.prev_q = q.clone()
        return self.cmd


# ------------------------------------------------------------------ representative points
class GripperPoints:
    """Surface points of all EE parts (hull vertices of each part), finger points move with the travel."""

    def __init__(self, device):
        d = json.load(open(POINTS))
        f = lambda x: torch.tensor(x, dtype=torch.float32, device=device)
        self.p = f(d['ee_base'] + d['finger_1'] + d['finger_2'])
        n = [len(d[k]) for k in ('ee_base', 'finger_1', 'finger_2')]
        self.s1 = f([0.] * n[0] + [-1.] * n[1] + [0.] * n[2])               # finger_1 opens towards -y
        self.s2 = f([0.] * (n[0] + n[1]) + [1.] * n[2])

    def __call__(self, p, q):
        """TCP states p [M, 4], travel q [M, 2] -> world points [M, P, 3]."""
        y = self.p[:, 1] + self.s1 * q[:, :1] + self.s2 * q[:, 1:]
        c, s = torch.cos(p[:, 3:]), torch.sin(p[:, 3:])
        x = self.p[:, 0]
        return torch.stack((p[:, :1] + c * x - s * y, p[:, 1:2] + s * x + c * y, p[:, 2:3] + self.p[:, 2]), -1)


# ------------------------------------------------------------------ asset generation
def _extract():
    """-> {body: (parts [(name, trimesh in the TCP frame)], mass, com, inertia about the com)}"""
    import xml.etree.ElementTree as ET

    import numpy as np
    import trimesh
    from trimesh.transformations import euler_matrix, translation_matrix

    def tf(o):
        vec = lambda k: [float(x) for x in o.get(k, '0 0 0').split()]
        return translation_matrix(vec('xyz')) @ euler_matrix(*vec('rpy'), axes='sxyz')

    root = ET.parse(ROBOT / 'urdf/urdf_zentai.urdf').getroot()
    links = {l.get('name'): l for l in root.findall('link')}
    pose = {}

    def walk(link, M):
        pose[link] = M
        for j in root.findall('joint'):
            if j.find('parent').get('link') == link:
                walk(j.find('child').get('link'), M @ tf(j.find('origin')))

    G = np.diag([1., -1., -1., 1.])
    G[:3, 3] = -np.array(TCP_G)
    walk('Gripper_Base_Link', G)
    out = {}
    for body, names in (('ee_base', BASE_PARTS), ('finger_1', FINGERS[1]), ('finger_2', FINGERS[2])):
        parts, items = [], []
        for n in names:
            col, ine = links[n].find('collision'), links[n].find('inertial')
            mesh = trimesh.load(ROBOT / 'meshes' / col.find('geometry')[0].get('filename').split('/')[-1])
            mesh.apply_transform(pose[n] @ tf(col.find('origin')))
            parts.append((n, mesh))
            M = pose[n] @ tf(ine.find('origin'))
            i = {k: float(v) for k, v in ine.find('inertia').attrib.items()}
            I = np.array([[i['ixx'], i['ixy'], i['ixz']], [i['ixy'], i['iyy'], i['iyz']], [i['ixz'], i['iyz'], i['izz']]])
            items.append((float(ine.find('mass').get('value')), M[:3, 3], M[:3, :3] @ I @ M[:3, :3].T))
        m = sum(x[0] for x in items)
        com = sum(x[0] * x[1] for x in items) / m
        I = sum(I + mi * ((c - com) @ (c - com) * np.eye(3) - np.outer(c - com, c - com)) for mi, c, I in items)
        out[body] = (parts, m, com, I)
    return out


def _points(mesh, n):
    """Farthest-point subset of the convex-hull vertices."""
    import numpy as np
    v = np.asarray(mesh.convex_hull.vertices)
    pick = [int(np.argmax(np.linalg.norm(v - v.mean(0), axis=1)))]
    d = np.linalg.norm(v - v[pick[0]], axis=1)
    while len(pick) < min(n, len(v)):
        pick.append(int(d.argmax()))
        d = np.minimum(d, np.linalg.norm(v - v[pick[-1]], axis=1))
    return np.round(v[pick], 5).tolist()


def build(friction=0.8):
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    bodies = _extract()
    USD.parent.mkdir(exist_ok=True)
    count = {'Gripper_Base_Link': 32, 'Camera_Link': 12, 'Gripper_Motor_Link': 8, 'Gripper_Rail_Link': 8,
             'Gripper_Rotate_Link': 8}
    json.dump({b: [p for n, m in parts for p in _points(m, count.get(n, 24 if n.startswith('Finger') and 'Guide' not in n else 8))]
               for b, (parts, *_) in bodies.items()}, open(POINTS, 'w'))

    USD.unlink(missing_ok=True)
    st = Usd.Stage.CreateNew(str(USD))
    UsdGeom.SetStageUpAxis(st, 'Z')
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, '/ee').GetPrim()
    st.SetDefaultPrim(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    mat = UsdShade.Material.Define(st, '/ee/pad')
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(friction)
    pm.CreateDynamicFrictionAttr(friction)
    pm.CreateRestitutionAttr(0.)

    def body(name, mass, com=(0, 0, 0), I=None):
        prim = UsdGeom.Xform.Define(st, f'/ee/{name}').GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        api = UsdPhysics.MassAPI.Apply(prim)
        api.CreateMassAttr(float(mass))
        w, V = np.linalg.eigh(np.eye(3) * 1e-4 if I is None else I)
        if np.linalg.det(V) < 0:
            V[:, 0] *= -1
        api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, w)))
        q = Gf.Matrix3d(*V.T.flatten().tolist()).ExtractRotation().GetQuat()
        api.CreatePrincipalAxesAttr(Gf.Quatf(q))
        return prim

    for v in ('anchor', 'link_x', 'link_y', 'link_z'):                      # massless in reality: no collision, 50 g each
        body(v, 0.05)
    for name, (parts, m, com, I) in bodies.items():
        body(name, m, com, I)
        for n, mesh in parts:
            g = UsdGeom.Mesh.Define(st, f'/ee/{name}/{n}')
            g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(mesh.vertices, dtype=np.float32)))
            g.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(mesh.faces)))
            g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(mesh.faces, dtype=np.int32).flatten()))
            g.CreateSubdivisionSchemeAttr('none')
            col = (0.85, 0.45, 0.45) if n.startswith('Finger') else ((0.2, 0.2, 0.2) if 'IR' in n or 'Camera' in n else (0.75, 0.78, 0.85))
            g.CreateDisplayColorAttr([Gf.Vec3f(*col)])
            UsdPhysics.CollisionAPI.Apply(g.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr(
                'convexDecomposition' if n == 'Gripper_Base_Link' else 'convexHull')
            UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, 'physics')

    fix = UsdPhysics.FixedJoint.Define(st, '/ee/anchor/world_fix')
    fix.CreateBody1Rel().SetTargets(['/ee/anchor'])

    def joint(cls, name, parent, child, axis, lo=None, hi=None, flip=False):
        j = cls.Define(st, f'/ee/{child}/{name}')
        j.CreateBody0Rel().SetTargets([f'/ee/{parent}'])
        j.CreateBody1Rel().SetTargets([f'/ee/{child}'])
        j.CreateAxisAttr(axis)
        q = Gf.Quatf(0, 1, 0, 0) if flip else Gf.Quatf(1)                   # 180 deg about x: axis -y
        for a in (j.CreateLocalRot0Attr, j.CreateLocalRot1Attr):
            a(q)
        for a in (j.CreateLocalPos0Attr, j.CreateLocalPos1Attr):
            a(Gf.Vec3f(0))
        if lo is not None:
            j.CreateLowerLimitAttr(lo)
            j.CreateUpperLimitAttr(hi)
        kind = 'angular' if cls is UsdPhysics.RevoluteJoint else 'linear'
        UsdPhysics.DriveAPI.Apply(j.GetPrim(), kind).CreateTypeAttr('force')
        return j.GetPrim()

    P, R = UsdPhysics.PrismaticJoint, UsdPhysics.RevoluteJoint
    joint(P, 'tcp_x', 'anchor', 'link_x', 'X', -50., 50.)
    joint(P, 'tcp_y', 'link_x', 'link_y', 'Y', -50., 50.)
    joint(P, 'tcp_z', 'link_y', 'link_z', 'Z', -5., 5.)
    joint(R, 'tcp_yaw', 'link_z', 'ee_base', 'Z')
    f1 = joint(P, 'slide_1', 'ee_base', 'finger_1', 'Y', 0., TRAVEL, flip=True)
    f2 = joint(P, 'slide_2', 'ee_base', 'finger_2', 'Y', 0., TRAVEL)
    f2.AddAppliedSchema('PhysxMimicJointAPI:rotX')                          # q2 + gearing q1 + offset = 0
    f2.CreateRelationship('physxMimicJoint:rotX:referenceJoint').SetTargets([f1.GetPath()])
    f2.CreateAttribute('physxMimicJoint:rotX:gearing', Sdf.ValueTypeNames.Float).Set(-1.)
    f2.CreateAttribute('physxMimicJoint:rotX:offset', Sdf.ValueTypeNames.Float).Set(0.)
    st.GetRootLayer().Save()
    for b, (parts, m, com, I) in bodies.items():
        lo = np.min([x.bounds[0] for _, x in parts], 0)
        hi = np.max([x.bounds[1] for _, x in parts], 0)
        print(f'{b}: {m:.4f} kg, com {np.round(com, 4)}, box {np.round(lo, 4)} .. {np.round(hi, 4)} (TCP frame)')
    print('wrote', USD, POINTS)


if __name__ == '__main__':
    build()
