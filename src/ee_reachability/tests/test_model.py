"""python tests/test_model.py            against MuJoCo (forward kinematics, standing body, contacts), Pinocchio, finite differences, exact mesh distances"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ik  # noqa: E402
from collision import BODIES, FACES, PAIRS, PARTS, Shapes, table  # noqa: E402
from level import Level  # noqa: E402
from model import ARM, HERE, Robot, level, log3, tilt  # noqa: E402

DEV, OUT = 'cuda:0', {}
R = Robot(DEV, torch.float64)


def q_random(n, seed=0):
    return ik.seeds(R, n, seed)


def mj(name='urdf_zentai.xml'):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(R.dir / 'mujoco' / name))
    return mujoco, m, mujoco.MjData(m)


def put(mujoco, m, d, q, s, finger):
    v = dict(zip(ARM, q)) | {'Left_Slide_Unit': s[0], 'Right_Slide_Unit': s[1], 'Elbow_Motor_1': q[2] + q[3], 'Elbow_Motor_2': q[2] - q[3], 'Finger_1': finger, 'Finger_2': finger}
    for k, x in v.items():
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, k)]] = x


def test_forward_kinematics_mujoco():
    """All 61 links, slides, elbow motors and fingers included."""
    mujoco, m, d = mj()
    n = 200
    q, s = q_random(n), torch.rand(n, 2, device=DEV, dtype=torch.float64) * .252
    P = R.link_poses(q, s, finger=.02)
    tcp = R.arm(q)
    ep, er, et, skip = 0., 0., 0., {'Gripper_Rotate_Link', 'Left_Wheel_Link', 'Right_Wheel_Link'}
    names = [l for l in R.links if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, l) >= 0]
    assert len(names) >= 60, len(names)
    for i in range(n):
        put(mujoco, m, d, q[i].tolist(), s[i].tolist(), .02)
        mujoco.mj_kinematics(m, d)
        b = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, l) for l in names]
        X, M = d.xpos[b], d.xmat[b].reshape(-1, 3, 3)
        k = names.index('base_link')
        x, r = (X - X[k]) @ M[k], M[k].T @ M
        A = torch.stack([P[l][i] for l in names]).cpu().numpy()
        ep = max(ep, np.abs(A[:, :3, 3] - x).max())
        er = max(er, np.abs(A[:, :3, :3] - r).max())
        g = names.index('Gripper_Base_Link')
        et = max(et, np.abs(x[g] + r[g] @ np.array(R.set['tcp']['xyz']) - tcp[i, :3, 3].cpu().numpy()).max())
    from collision import BODIES as B_
    assert max(float((x - P[l]).abs().max()) for x, l in zip(R.bodies(q, s), B_.values())) < 1e-12      # short cut for the moving bodies
    OUT['fk_mujoco'] = dict(configurations=n, links=len(names), position_m=float(ep), rotation=float(er), tcp_m=float(et))
    assert ep < 1e-6 and er < 1e-6 and et < 1e-6, OUT


def test_forward_kinematics_pinocchio():
    import pinocchio as pin
    m = pin.buildModelFromUrdf(str(R.dir / 'urdf/urdf_zentai.urdf'))
    d, f = m.createData(), m.getFrameId('Gripper_Base_Link')
    q = q_random(200, 1)
    T = R.arm(q).cpu().numpy()
    e = 0.
    for i in range(len(q)):
        x = pin.neutral(m)
        for n, a in zip(ARM, q[i].tolist()):
            j = m.joints[m.getJointId(n)]
            x[j.idx_q:j.idx_q + j.nq] = [math.cos(a), math.sin(a)] if j.nq == 2 else [a]
        pin.framesForwardKinematics(m, d, x)
        o = d.oMf[f]
        e = max(e, np.abs(o.translation + o.rotation @ np.array(R.set['tcp']['xyz']) - T[i, :3, 3]).max(), np.abs(o.rotation - T[i, :3, :3]).max())
    OUT['fk_pinocchio'] = dict(configurations=200, largest=float(e))
    assert e < 1e-9


def test_jacobian():
    """Whole body: base (v, omega), arm, slides against differences of the forward kinematics in the world."""
    n = 2000
    q, s = q_random(n, 2), .02 + torch.rand(n, 2, device=DEV, dtype=torch.float64) * .2
    b = torch.rand(n, 3, device=DEV, dtype=torch.float64) * 6 - 3
    Jb, Ja, Js = R.jacobian(b, s, q)
    h = 1e-6
    dif = lambda A, B: torch.cat(((A - B)[:, :3, 3], log3(A[:, :3, :3] @ B[:, :3, :3].transpose(1, 2))), -1) / (2 * h)
    e = []
    for i in range(5):
        d = torch.zeros_like(q)
        d[:, i] = h
        e.append((dif(R.fk(b, s, q + d), R.fk(b, s, q - d)) - Ja[:, :, i]).abs().max())
    for i in range(2):
        d = torch.zeros_like(s)
        d[:, i] = h
        e.append((dif(R.fk(b, s + d, q), R.fk(b, s - d, q)) - Js[:, :, i]).abs().max())
    v = torch.stack((torch.cos(b[:, 2]), torch.sin(b[:, 2]), 0 * b[:, 2]), -1) * h
    w = torch.tensor([0., 0., h], device=DEV, dtype=torch.float64)
    e += [(dif(R.fk(b + x, s, q), R.fk(b - x, s, q)) - Jb[:, :, i]).abs().max() for i, x in enumerate((v, w))]
    OUT['jacobian_against_differences'] = [float(x) for x in e]
    assert max(e) < 1e-5, e


def test_standing_body():
    """Height, pitch and roll of the body for slide positions: MuJoCo with gravity and contact, held slides, at rest."""
    mujoco, m, d = mj('urdf_zentai_floating.xml')
    rows, worst = [], [0., 0., 0.]
    a = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'base_link')
    # the arm is folded over the middle so that the body rests on wheels and caster
    for s in ((.143, .143), (.11, .11), (.175, .175), (.12, .16), (.17, .13)):
        mujoco.mj_resetDataKeyframe(m, d, 0)
        for k, x in zip(('Left_Slide_Unit', 'Right_Slide_Unit'), s):
            d.ctrl[a[k]] = x
        d.ctrl[a['Shoulder_Bend']] = 0.
        for _ in range(int(3. / m.opt.timestep)):
            mujoco.mj_step(m, d)
        now = [d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, k)]] for k in ('Left_Slide_Unit', 'Right_Slide_Unit')]
        M = d.xmat[base].reshape(3, 3)
        sim = d.xpos[base][2], math.atan2(-M[2, 0], M[0, 0] if abs(M[1, 0]) < .1 else math.hypot(M[0, 0], M[1, 0])), math.atan2(M[2, 1], M[2, 2])
        h, p, r = (float(x) for x in R.attitude(R.t([now])))
        rows.append(dict(slides=[round(float(x), 4) for x in now], simulated=[round(float(sim[0]), 4), round(math.degrees(sim[1]), 2), round(math.degrees(sim[2]), 2)], formula=[round(h, 4), round(math.degrees(p), 2), round(math.degrees(r), 2)], speed=float(np.abs(d.qvel).max())))
        worst = [max(w, abs(x - y)) for w, x, y in zip(worst, sim, (h, p, r))]
    OUT['standing_height_pitch_roll'] = dict(rows=rows, largest_difference=[float(worst[0]), math.degrees(worst[1]), math.degrees(worst[2])])
    assert worst[0] < .004 and max(worst[1:]) < math.radians(.5), OUT['standing_height_pitch_roll']


def test_centre_of_mass_and_stability():
    """Centre of mass against MuJoCo; a robot whose arm hangs far out loses margin, the triangle is the one of the three supports."""
    mujoco, m, d = mj()
    n = 100
    q, s = q_random(n, 8), torch.rand(n, 2, device=DEV, dtype=torch.float64) * .252
    c, e = R.centre_of_mass(q, s), 0.
    k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'base_link')
    for i in range(n):
        put(mujoco, m, d, q[i].tolist(), s[i].tolist(), R.set['finger_open'])
        mujoco.mj_kinematics(m, d), mujoco.mj_comPos(m, d)
        e = max(e, np.abs((d.subtree_com[k] - d.xpos[k]) @ d.xmat[k].reshape(3, 3) - c[i].cpu().numpy()).max())
    a = R.stability(R.t([[.1442, .1442]] * 3), R.t([[0., 0., 0., 0., 0.], [0., 1.5, 1.5, 0., 0.], [math.pi / 2, 1.5, 1.5, 0., 0.]]))
    OUT['centre_of_mass_m'], OUT['stability_margin_m_level'] = float(e), dict(zip(('arm up', 'arm forward', 'arm to the side'), a.tolist()))
    assert e < 2e-3 and bool((a > 0).all()), (e, a)


def test_distances_against_meshes():
    """Grid + points against exact distances to the triangles (warp), random configurations, the pairs that matter."""
    import trimesh
    import warp as wp
    wp.init()
    S = Shapes(Robot(DEV))
    q = q_random(400, 5).float()
    P = S.poses(q)
    rd = Robot('cpu', torch.float64)
    P0 = rd.link_poses(torch.zeros(1, 5, dtype=torch.float64))
    from collision import MOVING, OPEN

    @wp.kernel
    def query(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.float32)):
        i = wp.tid()
        k = wp.mesh_query_point_sign_winding_number(mesh, x[i], 3.)
        d[i] = k.sign * wp.length(x[i] - wp.mesh_eval_position(mesh, k.face, k.u, k.v))
    parts = {}
    for name, base in BODIES.items():
        parts[name] = []
        for l in rd.links:
            k = l
            while k != 'base_link' and rd.up[k] not in MOVING:
                k = rd.joints[rd.up[k]]['parent']
            if k != base:
                continue
            for f, o in rd.meshes[l]:
                t = trimesh.load(rd.dir / 'meshes' / f)
                t = (t.convex_hull if l in OPEN else t).apply_transform((torch.linalg.inv(P0[base][0]) @ P0[l][0] @ o).numpy())
                parts[name].append((t, wp.Mesh(wp.array(t.vertices.astype(np.float32), dtype=wp.vec3, device=DEV), wp.array(t.faces.astype(np.int32).flatten(), dtype=wp.int32, device=DEV), support_winding_number=True)))
    res = {}
    for a, b in (('chassis', 'gripper'), ('slide_l', 'upper'), ('shoulder', 'gripper'), ('elbow', 'gripper')):
        mine, e = S.pair(P, a, b), []
        near = (mine.abs() < .08).nonzero()[:40, 0]
        for n in near.tolist():
            best = 9.
            for i, j in ((a, b), (b, a)):
                x = torch.tensor(np.concatenate([trimesh.sample.sample_surface(t, 6000, seed=1)[0] for t, _ in parts[i]]), device=DEV, dtype=torch.float32)
                T = torch.linalg.solve(P[j][n], P[i][n])
                x = wp.from_torch((x @ T[:3, :3].T + T[:3, 3]).contiguous(), dtype=wp.vec3)
                for _, w in parts[j]:
                    d = wp.zeros(len(x), dtype=wp.float32, device=DEV)
                    wp.launch(query, len(x), inputs=[w.id, x, d], device=DEV)
                    best = min(best, float(wp.to_torch(d).min()))
            e.append(float(mine[n]) - best)
        if e:
            res[f'{a}-{b}'] = dict(n=len(e), mean=round(float(np.mean(e)), 4), largest=round(float(np.abs(e).max()), 4))
    OUT['distance_grid_minus_mesh_m'] = res
    assert res and max(v['largest'] for v in res.values()) < .012, res


def test_contacts_against_mujoco():
    """MuJoCo uses convex hulls (three for the upper arm): whatever is free there is free here, up to the accuracy; how often the hulls see a collision that the real shapes do not have."""
    mujoco, m, d = mj()
    S = Shapes(Robot(DEV))
    n = 1500
    q = q_random(n, 7)
    mine = S.self_distance(q.float())
    root = {}
    from collision import MOVING
    for l in R.links:
        k = l
        while k != 'base_link' and R.up[k] not in MOVING:
            k = R.joints[R.up[k]]['parent']
        root[l] = {v: x for x, v in BODIES.items()}[k]
    hull = np.zeros(n, dtype=bool)
    for i in range(n):
        put(mujoco, m, d, q[i].tolist(), (0., 0.), R.set['finger_open'])
        mujoco.mj_forward(m, d)
        for c in d.contact[:d.ncon]:
            b = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) for g in (c.geom1, c.geom2)]
            if any(x not in root for x in b) or c.dist > 0:
                continue
            p = tuple(root[x] for x in b)
            hull[i] |= p in PAIRS or p[::-1] in PAIRS
    hull = torch.tensor(hull, device=DEV)
    a = mine < -.005
    OUT['self_collision_mujoco_hulls'] = dict(n=n, hulls=round(float(hull.float().mean()), 3), shapes=round(float((mine < 0).float().mean()), 3), only_shapes=round(float((a & ~hull).float().mean()), 4), only_hulls=round(float((hull & (mine > .005)).float().mean()), 3))
    assert float((a & ~hull).float().mean()) < .01, OUT['self_collision_mujoco_hulls']


def test_box_distance():
    """Tables: a robot far above, one whose gripper is put into the board."""
    r = Robot(DEV)
    S = Shapes(r)
    q = r.t([[0., .6, .6, 0., 0.]] * 2)
    s = r.t([[.1425, .1425]] * 2)
    W = r.stand(r.t([[0., 0., 0.]] * 2), s)
    p = (W @ r.arm(q))[:, :3, 3]
    top = torch.stack((p[0, 2] - .30, p[1, 2] + .01))
    d = S.box_distance(W, q, s, table(p[:, :2] + r.t([.2, 0.]), r.t([0., 0.]), r.t([[.6, .8]] * 2), top, legs=False), each=True)
    d, f = d
    i = list(PARTS).index('gripper')
    assert d[0, i] > .15 and d[1, i] < -.005 and FACES[f[0, i]] == 'top', (d, f)
    b = S.box_distance(W, q, s, table(p[:, :2] + r.t([.35, 0.]), r.t([0., 0.]), r.t([[.6, .8]] * 2), top, legs=False))
    # parts together = whole body; faces: the same robot against a board beside, above and a leg in front of it
    n = 300
    Q, s = ik.seeds(r, n, 4), r.t([[.1442, .1442]]).expand(n, 2)
    W = r.stand(torch.zeros(n, 3, device=DEV), s)
    x = table(r.t([[.9, 0.]]).expand(n, 2), torch.zeros(n, device=DEV), r.t([[.8, 1.2]]).expand(n, 2), torch.full((n,), .75, device=DEV))
    e, g = S.box_distance(W, Q, s, x, each=True)
    P, worst = S.poses(Q, s), 0.
    for k in range(0, n, 25):                                               # brute force: all points, all boxes
        best = {}
        for part, bs in S.part.items():
            for body, name in bs:
                y = S.points[name] @ (W[k] @ P[body][k])[:3, :3].T + (W[k] @ P[body][k])[:3, 3]
                for j in range(5):
                    z = ((y - x[0][k, j, :3, 3]) @ x[0][k, j, :3, :3]).abs() - x[1][k, j]
                    best[part] = min(best.get(part, 9.), float((z.clamp_min(0).norm(dim=-1) + z.amax(-1).clamp_max(0)).min()))
        for m, part in enumerate(PARTS):
            if best[part] < .05:
                worst = max(worst, abs(best[part] - float(e[k, m])))
            else:
                assert float(e[k, m]) >= best[part] - 1e-4
    OUT['table_distance_against_brute_force_m'] = worst
    assert worst < 1e-4 and {FACES[k] for k in g.unique().tolist()} == set(FACES), (worst, g.unique())


def test_ik():
    """Own poses are found again; limits kept; the tilt tolerance respected; different solutions counted."""
    r = Robot(DEV)
    q = ik.seeds(r, 3000, 11)
    q = q[r.valid(q)]
    T = r.arm(q)
    t, y = tilt(T[:, :3, :3])
    o = ik.solve(r, T[:, :3, 3], y, t, starts=64)
    found = o['ok'].any(1)
    k = o['ok'].float().argmax(1)
    b = o['q'][torch.arange(len(q)), k][found]
    U = r.arm(b)
    t2, y2 = tilt(U[:, :3, :3])
    assert bool(r.valid(b).all()) and (U[:, :3, 3] - T[found, :3, 3]).norm(dim=-1).max() < 1.1e-3 and bool((t2 <= t[found] + 6e-3).all())
    OUT['ik'] = dict(targets=len(q), starts=64, found=round(float(found.float().mean()), 4), share_of_starts=round(float(o['ok'].float().mean()), 3), solutions=round(float(ik.distinct(o['q'], o['ok'])[found].float().mean()), 2))
    assert found.float().mean() > .97, OUT['ik']


def test_level_closed_form():
    """Poses of both families are exactly level; the closed form gives them distance 0; a search with zero tolerance finds level poses only where the closed form allows them."""
    r = Robot(DEV)
    L = Level(r)
    n = 4000
    q = ik.seeds(r, n, 3)
    q = torch.cat((torch.stack((q[:, 0], q[:, 1], q[:, 1], q[:, 3], 0 * q[:, 0]), 1), torch.stack((q[:, 0], q[:, 1], q[:, 2], torch.sign(q[:, 3]) * math.pi / 2, q[:, 4]), 1)))
    T = r.arm(q)
    lev = torch.linalg.vecdot(T[:, :3, 0], r.t([0., 0., 1.]).expand(2 * n, 3)).abs()
    assert lev.max() < 1e-4                                                 # gripper axis horizontal in both families
    y = torch.atan2(T[:, 1, 0], T[:, 0, 0])
    A, B = L.distance(T[:, :3, 3], y)
    OUT['closed_form_level'] = dict(family_A_largest_m=float(A[:n].max()), family_B_largest_m=float(B[n:].max()), heights_of_A_in_base_link=[round(x, 4) for x in L.height_A()])
    assert A[:n].max() < 3e-3 and B[n:].max() < 3e-3
    g = torch.Generator(device=DEV).manual_seed(0)
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(3000, generator=g, device=DEV)
    p, y = L.shoulder + torch.stack((u(-.9, .9), u(-.9, .9), u(-.5, .5)), -1), u(-math.pi, math.pi)
    o = ik.solve(r, p, y, 0., starts=48, tol=(1e-3, .003, .002))
    ok = o['ok'].any(1)
    A, B = L.distance(p, y)
    d = torch.minimum(A, B)
    OUT['closed_form_level'].update(random_targets_found=int(ok.sum()), of=3000, their_largest_distance_m=float(d[ok].max()) if ok.any() else None)
    assert not ok.any() or d[ok].max() < .012


if __name__ == '__main__':
    bad = 0
    for k, v in list(globals().items()):
        if k.startswith('test_') and (len(sys.argv) < 2 or sys.argv[1] in k):
            try:
                v(), print('ok', k, flush=True)
            except AssertionError as e:
                bad += 1
                print('FAILED', k, str(e)[:700], flush=True)
    print(json.dumps(OUT, indent=1))
    if len(sys.argv) < 2 and not bad:
        json.dump(OUT, open(HERE / 'results/check.json', 'w'), indent=1)
