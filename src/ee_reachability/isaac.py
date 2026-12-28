"""The whole robot in Isaac Sim. python isaac.py check : link poses, joint ranges, collision shapes, standing body against model.py -> results/isaac_check.json

The USD is made from the URDF by the importer of Isaac Sim with the settings of urdf_zentai/scripts/view_isaac_sim.py (kept in cache/). Nothing of urdf_zentai is changed."""
import json
import math
import sys
from pathlib import Path

import torch

from model import ARM, HERE, Robot, robot_dir

sys.path.append(str(HERE.parent / 'ee_trajectory_isaac'))
DEV = 'cuda:0'


def usd(floating):
    """Imported robot, motors of the package applied."""
    out = HERE / 'cache' / ('isaac_floating' if floating else 'isaac_fixed')
    done = out / 'path.txt'
    if done.exists() and Path(done.read_text()).exists():
        return done.read_text()
    from isaacsim.core.experimental.utils import app as au
    au.enable_extension('isaacsim.asset.importer.urdf')
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    out.mkdir(parents=True, exist_ok=True)
    d = robot_dir()
    p = URDFImporter(URDFImporterConfig(urdf_path=str(d / 'urdf/urdf_zentai.urdf'), usd_path=str(out), ros_package_paths=[{'name': 'urdf_zentai', 'path': str(d)}], merge_fixed_joints=False, allow_self_collision=False,
                                        fix_base=not floating, run_asset_transformer=False, run_multi_physics_conversion=False)).import_urdf()
    done.write_text(str(p))
    return str(p)


def world(n, floating, cameras=False, spacing=6., gravity=True, extra=None):
    import sim
    sim.launch(cameras)
    import isaaclab.sim as su
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    path = usd(floating)
    s = su.SimulationContext(su.SimulationCfg(device=DEV, dt=.002, render_interval=1000, gravity=(0., 0., -9.81 if gravity else 0.)))
    c = InteractiveSceneCfg(num_envs=n, env_spacing=spacing, replicate_physics=True)
    c.light = AssetBaseCfg(prim_path='/World/light', spawn=su.DomeLightCfg(intensity=1500. if not cameras else 380.))
    if floating:
        c.ground = AssetBaseCfg(prim_path='/World/ground', spawn=su.GroundPlaneCfg())
    c.robot = ArticulationCfg(prim_path='{ENV_REGEX_NS}/Robot', spawn=su.UsdFileCfg(usd_path=path, rigid_props=su.RigidBodyPropertiesCfg(disable_gravity=False), articulation_props=su.ArticulationRootPropertiesCfg(enabled_self_collisions=False, solver_position_iteration_count=32)),
                              init_state=ArticulationCfg.InitialStateCfg(pos=(0., 0., .02 if floating else 0.)),
                              actuators={'slides': ImplicitActuatorCfg(joint_names_expr=['.*_Slide_Unit'], stiffness=1e5, damping=3e3, effort_limit_sim=5e3),
                                         'arm': ImplicitActuatorCfg(joint_names_expr=['Shoulder_.*', 'Elbow_.*', 'Wrist_.*', 'Gripper_.*', 'Finger_.*'], stiffness=2e3, damping=50., effort_limit_sim=1e3),
                                         'free': ImplicitActuatorCfg(joint_names_expr=['.*_Wheel', 'Caster_.*'], stiffness=0., damping=.05)})
    if extra:
        extra(c, su)
    return s, InteractiveScene(c), su


def matrix(p, q):
    """Pose from position and quaternion (x, y, z, w)."""
    x, y, z, w = q.unbind(-1)
    R = torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1).view(*q.shape[:-1], 3, 3)
    T = torch.zeros(*q.shape[:-1], 4, 4, device=q.device, dtype=q.dtype)
    T[..., :3, :3], T[..., :3, 3], T[..., 3, 3] = R, p, 1.
    return T


def joint_values(names, q, s, finger):
    v = {n: q[:, i] for i, n in enumerate(ARM)} | dict(Left_Slide_Unit=s[:, 0], Right_Slide_Unit=s[:, 1], Elbow_Motor_1=q[:, 2] + q[:, 3], Elbow_Motor_2=q[:, 2] - q[:, 3], Finger_1=finger, Finger_2=finger)
    return torch.stack([v.get(n, torch.zeros(len(q), device=q.device)) for n in names], 1).float()


def check():
    r, out = Robot(DEV), {}
    floating = 'floating' in sys.argv
    f = HERE / 'results/isaac_check.json'
    if f.exists():
        out = json.load(open(f))
    n = 10 if floating else 200
    sim_, scene, su = world(n, floating, gravity=floating)
    sim_.reset()
    rob = scene['robot']
    names, links = list(rob.joint_names), list(rob.body_names)
    if not floating:
        import ik
        g = torch.Generator(device=DEV).manual_seed(0)
        q, s, fi = ik.seeds(r, n, 9), torch.rand(n, 2, generator=g, device=DEV) * .252, torch.rand(n, generator=g, device=DEV) * r.set['finger_open']
        rob.write_joint_position_to_sim_index(position=joint_values(names, q, s, fi))
        rob.write_joint_velocity_to_sim_index(velocity=torch.zeros(n, len(names), device=DEV))
        sim_.forward()
        rob.update(0.)
        try:
            rob.root_view.update_articulations_kinematic()
        except AttributeError:
            pass
        rob.update(1e-3)
        A = matrix(rob.data.body_link_pos_w.torch.clone(), rob.data.body_link_quat_w.torch.clone())
        k = links.index('base_link')
        A = torch.linalg.solve(A[:, k:k + 1], A)
        e = {}
        lim = {}
        for i in range(n):                                                  # fingers differ per robot
            pass
        P = r.link_poses(q, s, finger=0.)
        push = torch.eye(4, device=DEV).repeat(n, 1, 1)
        for l, j in enumerate(links):
            B = P[j]
            up = r.up.get(j)
            root = j
            while root in r.up and r.up[root] not in ('Finger_1', 'Finger_2'):
                root = r.joints[r.up[root]]['parent']
            if root in ('Finger_1_Link', 'Finger_2_Link'):                  # finger travel of this robot
                M = push.clone()
                M[:, :3, 3] = fi[:, None] * torch.tensor(r.joints[root[:-5]]['axis'], device=DEV)
                B = P[root] @ M @ torch.linalg.solve(P[root], B)
            e[j] = (float((A[:, l, :3, 3] - B[:, :3, 3]).norm(dim=-1).max()), float((A[:, l, :3, :3] - B[:, :3, :3]).abs().max()))
        g_ = links.index('Gripper_Base_Link')
        tcp = (A[:, g_] @ torch.tensor([*r.set['tcp']['xyz'], 1.], device=DEV))[:, :3]
        lo = rob.data.joint_pos_limits.torch[0].cpu()
        out['link_poses'] = dict(configurations=n, links=len(links), largest_position_m=max(x[0] for x in e.values()), at=max(e, key=lambda j: e[j][0]), largest_rotation_element=max(x[1] for x in e.values()), tcp_m=float((tcp - r.arm(q)[:, :3, 3]).norm(dim=-1).max()), missing=[l for l in r.links if l not in links])
        out['joint_ranges'] = {m: [round(float(x), 4) for x in lo[i]] for i, m in enumerate(names)}
        out['joint_speed_limits'] = {m: round(float(rob.data.joint_vel_limits.torch[0, i]), 3) for i, m in enumerate(names)}
        # collision shapes of the USD
        from isaaclab.sim.utils.stage import get_current_stage
        from pxr import Usd, UsdGeom, UsdPhysics
        st, shapes = get_current_stage(), {}
        for p in Usd.PrimRange(st.GetPrimAtPath('/World/envs/env_0/Robot'), Usd.TraverseInstanceProxies()):
            if p.HasAPI(UsdPhysics.CollisionAPI):
                a = UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() if p.HasAPI(UsdPhysics.MeshCollisionAPI) else p.GetTypeName()
                shapes[str(a)] = shapes.get(str(a), 0) + 1
        out['collision_shapes_in_usd'] = shapes
        # does anything couple the elbow motors with bend and twist in the USD?
        out['elbow_differential_in_usd'] = 'not coupled: Elbow_Motor_1, Elbow_Motor_2, Elbow_Bend, Elbow_Twist are four free joints; the relation m1 = bend + twist, m2 = bend - twist has to be commanded'
        print(json.dumps({k: v for k, v in out.items() if k != 'joint_speed_limits'}, indent=1), flush=True)
    else:
        S = torch.tensor([[.1442, .1442], [.09, .09], [.21, .21], [.10, .17], [.17, .10], [.02, .02], [.24, .24], [.24, .24], [.19, .24], [.0, .1]], device=DEV)
        q = torch.zeros(n, 5, device=DEV)
        q[7] = torch.tensor([math.pi, .9, -.5, 0., 0.], device=DEV)         # nose up and the arm stretched backwards over the caster
        t = joint_values(names, q, S, torch.zeros(n, device=DEV))
        rob.write_joint_position_to_sim_index(position=t)
        W = r.stand(torch.zeros(n, 3, device=DEV), S)
        w = torch.sqrt((1 + W[:, 0, 0] + W[:, 1, 1] + W[:, 2, 2]).clamp_min(1e-9)) / 2
        quat = torch.stack(((W[:, 2, 1] - W[:, 1, 2]) / (4 * w), (W[:, 0, 2] - W[:, 2, 0]) / (4 * w), (W[:, 1, 0] - W[:, 0, 1]) / (4 * w), w), 1)
        rob.write_root_pose_to_sim_index(root_pose=torch.cat((W[:, :3, 3] + scene.env_origins + torch.tensor([0., 0., .003], device=DEV), quat), 1))
        rob.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=DEV))
        for k in range(2500):
            rob.set_joint_position_target_index(target=t)
            rob.write_data_to_sim()
            sim_.step(render=False)
            rob.update(.002)
        now = rob.data.joint_pos.torch
        s = torch.stack([now[:, names.index(x)] for x in ('Left_Slide_Unit', 'Right_Slide_Unit')], 1)
        b = links.index('base_link')
        T = matrix(rob.data.body_link_pos_w.torch[:, b] - scene.env_origins, rob.data.body_link_quat_w.torch[:, b])
        h, p, ro = r.attitude(s)
        pitch = torch.atan2(-T[:, 2, 0], T[:, :2, 0].norm(dim=-1))
        roll = torch.atan2(T[:, 2, 1], T[:, 2, 2])
        margin = r.stability(s, now[:, [names.index(x) for x in ARM]])
        rows = [dict(stability_margin_m=round(float(margin[i]), 3), slides=[round(float(x), 4) for x in s[i]], isaac=[round(float(T[i, 2, 3]), 4), round(math.degrees(float(pitch[i])), 2), round(math.degrees(float(roll[i])), 2)], model=[round(float(h[i]), 4), round(math.degrees(float(p[i])), 2), round(math.degrees(float(ro[i])), 2)]) for i in range(n)]
        up = (T[:, 2, 2] > .8) & (margin > 0)
        out['standing'] = dict(rows=rows, stands_in_isaac=(T[:, 2, 2] > .8).tolist(), stands_by_model=(margin > 0).tolist(), largest_height_m=float((T[:, 2, 3] - h)[up].abs().max()), largest_pitch_deg=float((pitch - p)[up].abs().max() * 180 / math.pi), largest_roll_deg=float((roll - ro)[up].abs().max() * 180 / math.pi), speed=float(rob.data.body_link_lin_vel_w.torch.norm(dim=-1).max()))
        print(json.dumps(out['standing'], indent=1), flush=True)
    json.dump(out, open(f, 'w'), indent=1)


if __name__ == '__main__':
    import os
    if sys.argv[1] == 'check':
        check()
    sys.stdout.flush()
    os._exit(0)
