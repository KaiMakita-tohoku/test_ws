"""PhysX backend with pitch: ee_trajectory_isaac/sim.py (same drive gains, solver, contact, friction, 200 Hz, self check, one simulator at a time) with the gripper of assets/ee5.usda and poses of five numbers (x, y, z, yaw, pitch).
A copy, not a change of the old file: number of joints, the definition of a hold (velocity of the object carried by a turning gripper) and full turns of the yaw joint handled here (far_env did it outside) are the only differences. The pitch drive has the gains of the yaw drive (provisional)."""
import math
import os

import torch

import pose
import gripper as G
from pose import HERE
from sim import launch  # noqa: F401  (the lock of the old module: one simulator at a time)

USD = HERE / 'assets/ee5.usda'
JOINTS = ('tcp_x', 'tcp_y', 'tcp_z', 'tcp_yaw', 'tcp_pitch', 'slide_1', 'slide_2')
D = 5

class PhysicsBackend5:
    can_resize = False

    def __init__(self, cfg, device='cuda:0', camera=None, given=None):
        launch(camera is not None)
        import isaaclab.sim as su
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import ContactSensorCfg
        from isaaclab_physx.physics import PhysxCfg

        self.cfg, self.device = cfg, torch.device(device)
        self._log('begin')                                                  # a start without a later line hung or crashed
        c, N = cfg, cfg.num_envs
        rand = c.flags()['rand_scene']
        gen = torch.Generator().manual_seed(c.seed + 77)
        f = lambda r, on=rand: r[0] + (r[1] - r[0]) * self._draw(N, gen) if on else torch.full((N,), sum(r) / 2)
        dims = dict(half=torch.stack((f(c.table_w), f(c.table_d)), -1) / 2, thick=f(c.table_t), d=f(c.obj_d), h=f(c.obj_h),
                    m=f(c.obj_m) if (rand or c.random_physics) else torch.full((N,), 0.1))
        dims = given or dims                                                # sizes and masses of recorded starts
        self.dims = {k: v.to(self.device) for k, v in dims.items()}

        phys = PhysxCfg(enable_external_forces_every_iteration=True, bounce_threshold_velocity=0.2,
                        gpu_max_rigid_patch_count=2 ** 19, gpu_found_lost_pairs_capacity=2 ** 22)
        self.dt = c.tick / c.substeps
        self.sim = su.SimulationContext(su.SimulationCfg(device=str(self.device), dt=self.dt, physics=phys, render_interval=1000,
                                                         physics_material=su.RigidBodyMaterialCfg(static_friction=c.friction, dynamic_friction=c.friction)))
        mat = su.RigidBodyMaterialCfg(static_friction=c.friction, dynamic_friction=c.friction, restitution=0.0)
        rob = ArticulationCfg(
            prim_path='{ENV_REGEX_NS}/EE',
            spawn=su.UsdFileCfg(usd_path=str(USD), activate_contact_sensors=True,
                                rigid_props=su.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=1.0, sleep_threshold=0.0, stabilization_threshold=0.0),
                                articulation_props=su.ArticulationRootPropertiesCfg(
                                    enabled_self_collisions=False, solver_position_iteration_count=c.solver_pos, solver_velocity_iteration_count=c.solver_vel,
                                    sleep_threshold=0.0, stabilization_threshold=0.0),
                                collision_props=su.CollisionPropertiesCfg(contact_offset=0.003, rest_offset=0.0)),
            init_state=ArticulationCfg.InitialStateCfg(joint_pos={'slide_.*': G.TRAVEL * 0.999, 'tcp_z': 1.5}),
            actuators={
                'xyz': ImplicitActuatorCfg(joint_names_expr=['tcp_x', 'tcp_y', 'tcp_z'], stiffness=c.ee_kp, damping=c.ee_kd, effort_limit_sim=c.ee_force),
                'yaw': ImplicitActuatorCfg(joint_names_expr=['tcp_yaw', 'tcp_pitch'], stiffness=c.yaw_kp, damping=c.yaw_kd, effort_limit_sim=c.yaw_torque),
                'fingers': ImplicitActuatorCfg(joint_names_expr=['slide_.*'], stiffness=c.finger_kp, damping=c.finger_kd,
                                               effort_limit_sim=c.grip_force)})
        cp = su.CollisionPropertiesCfg(contact_offset=0.003, rest_offset=0.0)
        scene = InteractiveSceneCfg(num_envs=N, env_spacing=getattr(c, 'env_spacing', 4.0), replicate_physics=c.replicate)      # both settings fail the self check now and then (README)
        scene.light = AssetBaseCfg(prim_path='/World/light', spawn=su.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 0.95)))
        scene.robot = rob
        scene.table = RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Table', spawn=su.CuboidCfg(
            size=(1.0, 1.0, 1.0), rigid_props=su.RigidBodyPropertiesCfg(kinematic_enabled=True), collision_props=cp, physics_material=mat,
            visual_material=su.PreviewSurfaceCfg(diffuse_color=(0.6, 0.45, 0.3))), init_state=RigidObjectCfg.InitialStateCfg(pos=(0, 0, 0.5)))
        scene.object = RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Object', spawn=su.CylinderCfg(
            radius=0.5, height=1.0, activate_contact_sensors=True, mass_props=su.MassPropertiesCfg(mass=0.1), collision_props=cp, physics_material=mat,
            rigid_props=su.RigidBodyPropertiesCfg(solver_position_iteration_count=c.solver_pos, solver_velocity_iteration_count=c.solver_vel, max_depenetration_velocity=1.0,
                                                     sleep_threshold=0.0, stabilization_threshold=0.0),       # no sleeping bodies
            visual_material=su.PreviewSurfaceCfg(diffuse_color=(0.1, 0.5, 0.9))), init_state=RigidObjectCfg.InitialStateCfg(pos=(0, 0, 1.2)))
        filt = ['{ENV_REGEX_NS}/Object', '{ENV_REGEX_NS}/Table']
        scene.c1 = ContactSensorCfg(prim_path='{ENV_REGEX_NS}/EE/finger_1', filter_prim_paths_expr=filt)
        scene.c2 = ContactSensorCfg(prim_path='{ENV_REGEX_NS}/EE/finger_2', filter_prim_paths_expr=filt)
        scene.c0 = ContactSensorCfg(prim_path='{ENV_REGEX_NS}/EE/ee_base', filter_prim_paths_expr=filt)
        self.scene = InteractiveScene(scene)
        self._scale()
        self.camera = camera(self) if camera else None
        self.sim.reset()
        s = self.scene
        self.robot, self.table, self.object = s['robot'], s['table'], s['object']
        self.sensors = [s['c0'], s['c1'], s['c2']]
        self.jid = self.robot.find_joints(list(JOINTS), preserve_order=True)[0]
        self.org = s.env_origins
        d = self.dims
        m, r, h = d['m'], d['d'] / 2, d['h']
        I = torch.zeros(N, 9, device=self.device)
        I[:, 0] = I[:, 4] = m * (3 * r * r + h * h) / 12
        I[:, 8] = m * r * r / 2
        self.object.set_masses_index(masses=m[:, None].float())
        self.object.set_inertias_index(inertias=I[:, None])
        self.ff = torch.tensor([0.534, 0.484, 0.434], device=self.device)                # moved mass per axis
        self.F = torch.zeros(N, 3, 2, device=self.device)                                 # body, [object, table] force norms
        self.effort = torch.zeros(N, D + 2, device=self.device)
        self.touch = self.contact_max = torch.zeros(N, device=self.device)
        self.touch_body = torch.zeros(N, 3, device=self.device)                           # base, finger 1, finger 2 on the object
        self.turns = torch.zeros(N, device=self.device)                                   # full turns taken off the yaw joint (_unwind); p always is the continuous yaw
        for _ in range(4):                      # poses written before the first steps do not reach the GPU broad phase
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.dt)
        self._read()
        self._self_check()

    def _draw(self, N, gen):
        """Uniform numbers for the sizes of tables and objects (hook of ee_trajectory_far/far_fast.py)."""
        return torch.rand(N, generator=gen)

    def _log(self, event, **kw):
        """Every start and every abnormal episode is kept in results/sim_events.jsonl."""
        import json
        import sys
        import time
        c = self.cfg
        row = dict(event=event, time=time.strftime('%F %T'), pid=os.getpid(), start=int(os.environ.get('EE_SIM_RESTARTS', 0)) + 1, command=' '.join(sys.argv)[-200:], seed=c.seed, num_envs=c.num_envs,
                   replicate_physics=c.replicate, dt=c.tick / c.substeps, solver=[c.solver_pos, c.solver_vel], contact_offset=0.003, rest_offset=0.0, **kw)
        path = os.environ.get('EE_SIM_EVENTS') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results/sim_events.jsonl')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, 'a').write(json.dumps(row) + '\n')

    def _self_check(self):
        """Isaac Sim 6.0.1 sometimes starts without contact between object and table: free fall, no error message, in all or
        only some environments (always 0..k), for the whole process; frequent while another simulator uses the GPU. Drop the objects on
        the tables; on failure restart the process (at most 5 times) instead of training on a broken scene."""
        import os
        import sys
        N, d = self.cfg.num_envs, self.dims
        ids = torch.arange(N, device=self.device)
        q = torch.tensor([[0., 0., 0., 1.]], device=self.device).expand(N, 4)
        at = lambda z: torch.cat((self.org + torch.stack((z * 0, z * 0, z), -1), q), -1)
        table = torch.full((N,), 0.8, device=self.device)
        rest = table + d['thick'] / 2 + d['h'] / 2
        self.table.write_root_pose_to_sim_index(root_pose=at(table), env_ids=ids)
        self.object.write_root_pose_to_sim_index(root_pose=at(rest + 0.002), env_ids=ids)
        self.object.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=self.device), env_ids=ids)
        p = torch.zeros(N, D, device=self.device)
        p[:, 0], p[:, 2] = -1.5, 1.5
        jp = torch.cat((p, torch.full((N, 2), G.TRAVEL * 0.999, device=self.device)), -1)
        self.robot.write_joint_position_to_sim_index(position=jp, joint_ids=self.jid)
        for _ in range(40):
            self.advance(p, p * 0, p * 0, torch.full((N,), G.TRAVEL, device=self.device))
        off = (self.obj_p[:, 2] - rest).abs() > 0.003
        bad, i = int(off.sum()), off.nonzero()[:8, 0]                       # details of the first 8, ids of all
        f = self.F[i] if bad else self.F[:0]
        tab = self.table.data.root_link_pos_w.torch - self.org
        self._log('self check', failed=bad, envs=off.nonzero()[:, 0].tolist(), object_pos=self.obj_p[i].tolist(), object_vel=self.obj_v[i].tolist(), expected_z=rest[i].tolist(), table_pos=tab[i].tolist(),
                  object_size=torch.stack((d['d'], d['h'], d['m']), 1)[i].tolist(), gripper_contact=f.tolist(), physics_steps=40 * self.cfg.substeps + 4)
        tries = int(os.environ.get('EE_SIM_RESTARTS', 0))
        if bad:
            print(f'SELF CHECK FAILED: {bad}/{N} objects fell through the table (start {tries + 1})', flush=True)
            if tries >= 5:
                os._exit(3)
            os.environ['EE_SIM_RESTARTS'] = str(tries + 1)
            os.execv(sys.executable, [sys.executable] + sys.argv)
        print(f'self check passed (start {tries + 1})', flush=True)

    def _scale(self):
        """Per-environment sizes of the unit box and the unit cylinder."""
        from pxr import Gf, Sdf
        from isaaclab.sim.utils.stage import get_current_stage
        st = get_current_stage()
        d = {k: v.cpu() for k, v in self.dims.items()}
        with Sdf.ChangeBlock():
            for i in range(self.cfg.num_envs):
                w = (2 * d['half'][i, 0], 2 * d['half'][i, 1], d['thick'][i])
                for name, sc in (('Table', w), ('Object', (d['d'][i], d['d'][i], d['h'][i]))):
                    p = st.GetRootLayer().GetPrimAtPath(f'/World/envs/env_{i}/{name}') or Sdf.CreatePrimInLayer(st.GetRootLayer(), f'/World/envs/env_{i}/{name}')
                    at = p.attributes.get('xformOp:scale') or Sdf.AttributeSpec(p, 'xformOp:scale', Sdf.ValueTypeNames.Double3)
                    at.default = Gf.Vec3d(*map(float, sc))

    def _read(self):
        r, o = self.robot.data, self.object.data
        jp, jv = r.joint_pos.torch[:, self.jid], r.joint_vel.torch[:, self.jid]
        self.p, self.v, self.q = jp[:, :D].clone(), jv[:, :D].clone(), jp[:, D:].clone()
        self.p[:, 3] += 2 * math.pi * self.turns
        self.obj_p = o.root_link_pos_w.torch - self.org
        x, y, z, w = o.root_link_quat_w.torch.unbind(-1)                                  # Isaac Lab 3: (x, y, z, w)
        self.obj_axis = torch.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), -1)
        self.obj_v = o.root_link_lin_vel_w.torch.clone()
        self.F = torch.stack([s.data.force_matrix_w.torch.reshape(self.cfg.num_envs, 2, 3).norm(dim=-1) for s in self.sensors], 1)
        self.contact = self.F[:, :, 1].amax(-1)

    def reset(self, m, p, v, s):
        ids = m.nonzero()[:, 0]
        if not len(ids):
            return
        zero6 = torch.zeros(len(ids), 6, device=self.device)
        yq = lambda a: torch.stack((torch.zeros_like(a), torch.zeros_like(a), torch.sin(a / 2), torch.cos(a / 2)), -1)
        tp = torch.cat((s['centre'], (s['top'] - s['thick'] / 2)[:, None]), -1)
        self.table.write_root_pose_to_sim_index(root_pose=torch.cat((tp + self.org, yq(s['tyaw'])), -1)[ids], env_ids=ids)
        op = s['obj'] + self.org
        op[:, 2] += 0.0005
        self.object.write_root_pose_to_sim_index(root_pose=torch.cat((op, yq(s['tyaw'] * 0)), -1)[ids], env_ids=ids)
        self.object.write_root_velocity_to_sim_index(root_velocity=zero6, env_ids=ids)
        q = torch.full((len(ids), 2), G.TRAVEL * 0.999, device=self.device)
        jp, jv = torch.cat((p[ids], q), -1), torch.cat((v[ids], q * 0), -1)
        self.robot.write_joint_position_to_sim_index(position=jp, joint_ids=self.jid, env_ids=ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=jv, joint_ids=self.jid, env_ids=ids)
        self.scene.reset(ids)
        self.p, self.v = torch.where(m[:, None], p, self.p), torch.where(m[:, None], v, self.v)
        self.q = torch.where(m[:, None], G.TRAVEL * 0.999, self.q)
        self.obj_p = torch.where(m[:, None], s['obj'], self.obj_p)
        self.obj_axis = torch.where(m[:, None], torch.tensor([0., 0., 1.], device=self.device), self.obj_axis)
        self.turns = self.turns * ~m
        self.contact = self.contact * ~m
        self.touch, self.contact_max = self.touch * ~m, self.contact_max * ~m
        self.touch_body = self.touch_body * ~m[:, None]

    def _unwind(self, p):
        """far_env._unwind: the yaw joint of PhysX wraps at +-2 pi and throws a gripper that has turned that far off its reference. Beyond 1.4 pi the joint is moved by full turns; the pose stays the same."""
        y = p[:, 3] - 2 * math.pi * self.turns
        m = y.abs() > 1.4 * math.pi
        if bool(m.any()):
            self.turns = torch.where(m, self.turns + y.sign(), self.turns)
            q = torch.cat((self.p, self.q), -1)
            q[:, 3] -= 2 * math.pi * self.turns
            ids = m.nonzero()[:, 0]
            self.robot.write_joint_position_to_sim_index(position=q[ids], joint_ids=self.jid, env_ids=ids)
        return torch.cat((p[:, :3], p[:, 3:4] - 2 * math.pi * self.turns[:, None], p[:, 4:]), -1)

    def advance(self, p, v, a, q_cmd):
        n = self.cfg.substeps
        p = self._unwind(p)
        touch, hit = torch.zeros_like(p[:, 0]), torch.zeros_like(p[:, 0])        # gripper on object / on table: maximum over the tick
        body = [torch.zeros_like(touch) for _ in self.sensors]
        for k in range(n):
            back = (n - 1 - k) * self.dt
            pos = torch.cat((p - v * back + a * back * back / 2, q_cmd[:, None].expand(-1, 2)), -1)
            vel = torch.cat((v - a * back, torch.zeros_like(pos[:, D:])), -1)
            self.effort[:, :3] = a[:, :3] * self.ff
            self.robot.set_joint_position_target_index(target=pos, joint_ids=self.jid)
            self.robot.set_joint_velocity_target_index(target=vel, joint_ids=self.jid)
            self.robot.set_joint_effort_target_index(target=self.effort, joint_ids=self.jid)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.dt)
            for i, s in enumerate(self.sensors):                            # every physics step: short impacts are missed otherwise
                f = s.data.force_matrix_w.torch.reshape(self.cfg.num_envs, 2, 3).norm(dim=-1)
                touch, hit = torch.maximum(touch, f[:, 0]), torch.maximum(hit, f[:, 1])
                body[i] = torch.maximum(body[i], f[:, 0])
        self._read()
        self.touch_body = torch.stack(body, -1)
        self.touch, self.contact_max = touch, hit                       # contact (last step of the tick) stays the success criterion

    def held(self):
        """Strict hold: both fingers press on the object, which sits between them and moves with the gripper."""
        d = self.obj_p - self.p[:, :3]
        rel = (pose.matrix(self.p[:, 3], self.p[:, 4]).transpose(1, 2) @ d[..., None])[..., 0]
        carried = self.v[:, :3] + torch.linalg.cross(pose.rate(self.p, self.v), d)
        slip = (self.obj_v - carried).norm(dim=-1)
        press = (self.F[:, 1, 0] > 0.3) & (self.F[:, 2, 0] > 0.3)
        return press & (rel[:, 0].abs() < 0.05) & (rel[:, 1].abs() < 0.03) & (rel[:, 2].abs() < 0.07) & (slip < 0.1)
