"""The whole robot in Isaac Sim, driven only by its motors. Nothing writes a pose, a joint or a speed after the first moment.

Source of every number: SPEC. `model`: URDF / MJCF of urdf_zentai or its motor data; `provisional`: in no file.
  wheels    velocity drive on both wheel joints, friction with the ground moves the base; there is no other force on the base
            the rolling surface is a ball of the tyre's radius in the middle of the wheel (one point of contact, as model.py counts); the hull of the CAD mesh is a polygon and slips
  slides    position drive (rack and pinion, 416 N)
  elbow     Elbow_Bend and Elbow_Twist are turned by two motors, m1 = bend + twist, m2 = bend - twist (belt 1:1). The USD does not know that. Written in bend and twist the two motors with gains kp, kd, inertia J are
            EXACTLY two separate drives with 2 kp, 2 kd, 2 J, and torque(bend) = t1 + t2, torque(twist) = t1 - t2, so |bend| + |twist| <= 2 * limit of one motor. The drive of each gets what the other one leaves (from the step before).
            The rotors (Elbow_Motor_1, 2) turn with it so that their mass is where it belongs
  caster    passive: rocker and two rollers about the x axis of the body; no friction with the ground, as in the MJCF (the URDF has no swivel)
Gravity of arm and slides is known to the controller (feed forward from the model of the simulator, inside the torque limit)."""
import json
import math

import torch

from . import HERE, REACH

ROUND = True                                                                # wheels roll on a ball of the radius of the tyre instead of the hull of its mesh
SHAPE, WIDTH = 'ball', .03                                                  # 'ball' or 'cylinder' (smooth, WIDTH wide): compared in wheels.py
CONTACTS = False                                                            # force sensors between wheels, caster and the ground
DEV, DT, SUB = 'cuda:0', .002, 5                                             # 500 Hz physics and drives, 100 Hz records
SPEC = {
    'wheel': dict(kd=20., limit=19.8, armature=.00905842278, friction=.51, speed=40.8, status='model', source='MJCF kv 20, 0.9 x 22 N m peak, AK80-9 V3 with gear 9'),
    'slide': dict(kp=20000., kd=300., limit=416., armature=2.1913228444444446, friction=12.5, speed=1.53, status='model', source='MJCF'),
    'shoulder': dict(kp=200., kd=20., limit=25., armature=.00788876224, friction=.75, speed=25., status='model', source='MJCF, AK80-8 peak'),
    'elbow_motor': dict(kp=200., kd=20., limit=29.2, armature=.0070170866999999994, friction=.8, speed=27.2, status='model', source='MJCF, AK70-9 V3 peak, each of two'),
    'wrist': dict(kp=200., kd=20., limit=7., armature=.0015733, friction=.1, speed=12.5, status='model', source='MJCF, AK45-10 V3 peak'),
    'finger': dict(kp=3000., kd=60., limit=15., status='provisional', source='as in all gripper simulations of this project (far_config); the crank is not modelled'),
    'ground': dict(friction=.8, status='model', source='MJCF default; real floor and tyre not measured'),
    'caster': dict(friction=0., status='model', source='MJCF'),
}
ARM = ('Shoulder_Revolve', 'Shoulder_Bend', 'Elbow_Bend', 'Elbow_Twist', 'Wrist_Twist')
SLIDES, WHEELS, FINGERS = ('Left_Slide_Unit', 'Right_Slide_Unit'), ('Left_Wheel', 'Right_Wheel'), ('Finger_1', 'Finger_2')
MOTORS = ('Elbow_Motor_1', 'Elbow_Motor_2')
CASTER = ('Caster_Roll', 'Caster_Left', 'Caster_Right')


def quaternion(R):
    """[N, 3, 3] -> x, y, z, w (any rotation)."""
    m = R.double()
    t = torch.stack((1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2], 1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]), 1)
    a = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1], m[:, 1, 0] + m[:, 0, 1], m[:, 2, 0] + m[:, 0, 2], m[:, 2, 1] + m[:, 1, 2]
    Q = torch.stack((torch.stack((t[:, 0], a[3], a[4], a[0]), 1), torch.stack((a[3], t[:, 1], a[5], a[1]), 1), torch.stack((a[4], a[5], t[:, 2], a[2]), 1), torch.stack((a[0], a[1], a[2], t[:, 3]), 1)), 1)
    q = Q[torch.arange(len(R), device=R.device), t.argmax(1)]
    return (q / q.norm(dim=1, keepdim=True)).float()


def isaac_path(usd, link):
    """Path of a link below the root of the robot."""
    from pxr import Usd
    st = Usd.Stage.Open(str(usd))
    root = st.GetDefaultPrim().GetPath()
    return next(str(p.GetPath().MakeRelativePath(root)) for p in Usd.PrimRange(st.GetDefaultPrim(), Usd.TraverseInstanceProxies()) if p.GetName() == link)


class World:
    """N robots; scenes: None or dict with centre, tyaw, half, top, thick, obj, d, h, m [N]. camera: hook(world) before the simulator starts."""

    def __init__(self, N, scenes=None, spacing=16., camera=None):
        import sys
        sys.path.append(str(HERE.parent / 'ee_trajectory_isaac'))
        import isaac
        import sim
        sim.launch(camera is not None)
        import isaaclab.sim as su
        from isaaclab.actuators import ImplicitActuatorCfg as Drive
        from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import ContactSensorCfg
        from isaaclab_physx.physics import PhysxCfg
        from model import Robot
        self.N, self.scenes, S = N, scenes, SPEC
        self.model = Robot(DEV)
        mat = lambda f: su.RigidBodyMaterialCfg(static_friction=f, dynamic_friction=f, restitution=0.)
        self.sim = su.SimulationContext(su.SimulationCfg(device=DEV, dt=DT, render_interval=1000, physics=PhysxCfg(enable_external_forces_every_iteration=True, bounce_threshold_velocity=.2, gpu_max_rigid_patch_count=2 ** 19, gpu_found_lost_pairs_capacity=2 ** 22), physics_material=mat(S['ground']['friction'])))
        c = InteractiveSceneCfg(num_envs=N, env_spacing=spacing, replicate_physics=False)
        c.light = AssetBaseCfg(prim_path='/World/light', spawn=su.DomeLightCfg(intensity=2200., color=(.9, .9, .95)))
        c.ground = AssetBaseCfg(prim_path='/World/ground', spawn=su.GroundPlaneCfg(size=(400., 400.), physics_material=mat(S['ground']['friction'])))
        two = lambda k, x=1.: dict(stiffness=x * S[k]['kp'], damping=x * S[k]['kd'], effort_limit_sim=x * S[k]['limit'], armature=x * S[k]['armature'], friction=x * S[k]['friction'])
        c.robot = ArticulationCfg(prim_path='{ENV_REGEX_NS}/Robot',
                                  spawn=su.UsdFileCfg(usd_path=isaac.usd(True), activate_contact_sensors=True, rigid_props=su.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1., sleep_threshold=0., stabilization_threshold=0.),
                                                      articulation_props=su.ArticulationRootPropertiesCfg(enabled_self_collisions=False, solver_position_iteration_count=32, solver_velocity_iteration_count=2, sleep_threshold=0., stabilization_threshold=0.),
                                                      collision_props=su.CollisionPropertiesCfg(contact_offset=.004, rest_offset=0.)),
                                  init_state=ArticulationCfg.InitialStateCfg(pos=(0., 0., .2)),
                                  actuators=dict(wheels=Drive(joint_names_expr=list(WHEELS), stiffness=0., damping=S['wheel']['kd'], effort_limit_sim=S['wheel']['limit'], armature=S['wheel']['armature'], friction=S['wheel']['friction']),
                                                 slides=Drive(joint_names_expr=list(SLIDES), **two('slide')), shoulder=Drive(joint_names_expr=['Shoulder_Revolve', 'Shoulder_Bend'], **two('shoulder')),
                                                 elbow=Drive(joint_names_expr=['Elbow_Bend', 'Elbow_Twist'], **two('elbow_motor', 2.)), wrist=Drive(joint_names_expr=['Wrist_Twist'], **two('wrist')),
                                                 rotors=Drive(joint_names_expr=list(MOTORS), stiffness=50., damping=1., effort_limit_sim=5.), crank=Drive(joint_names_expr=['Gripper_Robate'], stiffness=50., damping=1., effort_limit_sim=4.),
                                                 fingers=Drive(joint_names_expr=list(FINGERS), stiffness=S['finger']['kp'], damping=S['finger']['kd'], effort_limit_sim=S['finger']['limit']), caster=Drive(joint_names_expr=['Caster_.*'], stiffness=0., damping=0., armature=0., friction=0.)))
        if CONTACTS:
            for k, l in (('touch_l', 'Left_Wheel_Link'), ('touch_r', 'Right_Wheel_Link')):
                setattr(c, k, ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Robot/' + isaac_path(isaac.usd(True), l), update_period=0., history_length=0, track_friction_forces=True, max_contact_data_count_per_prim=16, filter_prim_paths_expr=['/World/ground/GroundPlane/CollisionPlane']))
        cp = su.CollisionPropertiesCfg(contact_offset=.003, rest_offset=0.)
        if scenes is not None:
            c.table = RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Table', spawn=su.CuboidCfg(size=(1., 1., 1.), rigid_props=su.RigidBodyPropertiesCfg(kinematic_enabled=True), collision_props=cp, physics_material=mat(.8), visual_material=su.PreviewSurfaceCfg(diffuse_color=(.6, .45, .3))), init_state=RigidObjectCfg.InitialStateCfg(pos=(0, 0, .5)))
            c.object = RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Object', spawn=su.CylinderCfg(radius=.5, height=1., activate_contact_sensors=True, mass_props=su.MassPropertiesCfg(mass=.1), collision_props=cp, physics_material=mat(.8),
                                      rigid_props=su.RigidBodyPropertiesCfg(solver_position_iteration_count=16, solver_velocity_iteration_count=2, max_depenetration_velocity=1., sleep_threshold=0., stabilization_threshold=0.), visual_material=su.PreviewSurfaceCfg(diffuse_color=(.1, .5, .9))), init_state=RigidObjectCfg.InitialStateCfg(pos=(0, 0, 1.2)))
        if camera:
            from isaaclab.sensors import TiledCameraCfg
            c.eye = TiledCameraCfg(prim_path='{ENV_REGEX_NS}/Eye', update_period=0., height=540, width=960, data_types=['rgb'], spawn=su.PinholeCameraCfg(focal_length=20., clipping_range=(.1, 60.)), offset=TiledCameraCfg.OffsetCfg(pos=(0., 0., 5.), convention='world'))
        self.scene = InteractiveScene(c)
        self._stage(su)
        self.camera = camera
        self.sim.reset()
        self.rob, self.org = self.scene['robot'], self.scene.env_origins
        self.names, self.links = list(self.rob.joint_names), list(self.rob.body_names)
        self.j = {n: i for i, n in enumerate(self.names)}
        J = lambda names: torch.tensor([self.j[n] for n in names], device=DEV)
        self.jw, self.js, self.ja, self.jm, self.jf, self.jc = J(WHEELS), J(SLIDES), J(ARM), J(MOTORS), J(FINGERS), J(CASTER)
        self.elbow = [self.j['Elbow_Bend'], self.j['Elbow_Twist']]
        self.sign = torch.tensor([float(self.model.joints[n]['axis'][1]) for n in WHEELS], device=DEV)       # a turn about +y rolls forwards
        self.kw = S['wheel']['kd']
        self.half_track, self.radius = float(self.model.axle0[0, 1]), float(self.model.wheel_r)
        self.g, self.b = self.links.index('Gripper_Base_Link'), self.links.index('base_link')
        self.tcp = torch.tensor(self.model.set['tcp']['xyz'], device=DEV)
        if scenes is not None:
            self.table, self.object = self.scene['table'], self.scene['object']
            m, r, h = (scenes[k].to(DEV).float() for k in ('m', 'd', 'h'))
            r = r / 2
            I = torch.zeros(N, 9, device=DEV)
            I[:, 0] = I[:, 4] = m * (3 * r * r + h * h) / 12
            I[:, 8] = m * r * r / 2
            self.object.set_masses_index(masses=m[:, None]), self.object.set_inertias_index(inertias=I[:, None])
        for _ in range(4):
            self.scene.write_data_to_sim(), self.sim.step(render=False), self.scene.update(DT)

    def _stage(self, su):
        """Sizes of tables and objects; caster rollers without friction."""
        from isaaclab.sim.utils.stage import get_current_stage
        from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
        st = get_current_stage()
        su.spawn_rigid_body_material('/World/slippery', su.RigidBodyMaterialCfg(static_friction=0., dynamic_friction=0., restitution=0., friction_combine_mode='min'))
        su.spawn_rigid_body_material('/World/tyre', su.RigidBodyMaterialCfg(static_friction=SPEC['ground']['friction'], dynamic_friction=SPEC['ground']['friction'], restitution=0.))
        self.found = dict(caster=0, wheels=0)
        for i in range(self.N):
            root, hubs = st.GetPrimAtPath(f'/World/envs/env_{i}/Robot'), []
            for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                if p.HasAPI(UsdPhysics.CollisionAPI):
                    at = str(p.GetPath())
                    if 'Caster_Left_Link' in at or 'Caster_Right_Link' in at or 'Caster_' in at:
                        UsdShade.MaterialBindingAPI.Apply(p).Bind(UsdShade.Material(st.GetPrimAtPath('/World/slippery')), UsdShade.Tokens.strongerThanDescendants, 'physics')
                        self.found['caster'] += 1
                    if 'Wheel_Tire' in at and ROUND:                         # the hull of the mesh is a polygon: it hops and slips above 1 m/s (results/check_hull.json)
                        UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Set(False) if UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr() else UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)
                        self.found['wheels'] += 1
                if p.GetName() in ('Left_Wheel_Link', 'Right_Wheel_Link') and p.HasAPI(UsdPhysics.RigidBodyAPI) and ROUND:
                    hubs.append(str(p.GetPath()))
                    if CONTACTS:                                             # the spawner stops at the first body of the chain
                        PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
            for at in hubs:
                ball = (UsdGeom.Sphere if SHAPE == 'ball' else UsdGeom.Cylinder).Define(st, at + '/rolling_surface')
                ball.CreateRadiusAttr(float(self.model.wheel_r)), ball.CreatePurposeAttr('guide')
                if SHAPE != 'ball':
                    ball.CreateHeightAttr(WIDTH), ball.CreateAxisAttr('Y')
                UsdPhysics.CollisionAPI.Apply(ball.GetPrim())
                PhysxSchema.PhysxCollisionAPI.Apply(ball.GetPrim()).CreateContactOffsetAttr(.004)
                UsdShade.MaterialBindingAPI.Apply(ball.GetPrim()).Bind(UsdShade.Material(st.GetPrimAtPath('/World/tyre')), UsdShade.Tokens.strongerThanDescendants, 'physics')
                self.found['round'] = self.found.get('round', 0) + 1
            if self.scenes is not None:
                d = {k: v[i].cpu() for k, v in self.scenes.items()}
                for name, sc in (('Table', (2 * d['half'][0], 2 * d['half'][1], d['thick'])), ('Object', (d['d'], d['d'], d['h']))):
                    q = st.GetPrimAtPath(f'/World/envs/env_{i}/{name}')
                    q.CreateAttribute('xformOp:scale', Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*map(float, sc)))

    # ------------------------------------------------------------------ first moment
    def begin(self, y, dy):
        """The state of the search at its first moment: y, dy [N, 10] (axle place and heading | slides l, r | five joints) and their rates. The only time that anything is written."""
        r, N = self.model, self.N
        s, eps = y[:, 3:5].clamp(0, .252), 1e-3
        W, W1 = r.stand(y[:, :3], s), r.stand(y[:, :3] + eps * dy[:, :3], (y[:, 3:5] + eps * dy[:, 3:5]))
        root = torch.cat((W[:, :3, 3] + self.org, quaternion(W[:, :3, :3])), 1)
        root[:, 2] += 5e-4
        R = (W1[:, :3, :3] @ W[:, :3, :3].transpose(1, 2) - torch.eye(3, device=DEV)) / eps
        vel = torch.cat(((W1[:, :3, 3] - W[:, :3, 3]) / eps, torch.stack((R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]), 1) / 2), 1)
        q, v = torch.zeros(N, len(self.names), device=DEV), torch.zeros(N, len(self.names), device=DEV)
        for a, b in ((self.ja, slice(5, 10)), (self.js, slice(3, 5))):
            q[:, a], v[:, a] = y[:, b] if a is self.ja else s, dy[:, b]
        for w, z in ((q, y), (v, dy)):
            w[:, self.jm] = torch.stack((z[:, 7] + z[:, 8], z[:, 7] - z[:, 8]), 1)
        q[:, self.jf] = r.set['finger_open'] * .999
        fw = dy[:, 0] * torch.cos(y[:, 2]) + dy[:, 1] * torch.sin(y[:, 2])
        v[:, self.jw] = self.wheel(fw, dy[:, 2])
        _, _, roll = r.attitude(s)
        q[:, self.jc[0]] = roll * float(-r.joints['Caster_Roll']['axis'][0]) * -1.      # the rocker stays flat on the ground: turns back by the roll of the body
        self.q0 = q
        self.rob.write_root_link_pose_to_sim_index(root_pose=root) if hasattr(self.rob, 'write_root_link_pose_to_sim_index') else self.rob.write_root_pose_to_sim_index(root_pose=root)
        self.rob.write_joint_position_to_sim_index(position=q), self.rob.write_joint_velocity_to_sim_index(velocity=v)
        (self.rob.write_root_link_velocity_to_sim_index if hasattr(self.rob, 'write_root_link_velocity_to_sim_index') else self.rob.write_root_velocity_to_sim_index)(root_velocity=vel)
        if self.scenes is not None:
            c = {k: x.to(DEV).float() for k, x in self.scenes.items()}
            yaw = lambda a: torch.stack((0 * a, 0 * a, torch.sin(a / 2), torch.cos(a / 2)), 1)
            self.table.write_root_pose_to_sim_index(root_pose=torch.cat((torch.cat((c['centre'], (c['top'] - c['thick'] / 2)[:, None]), 1) + self.org, yaw(c['tyaw'])), 1))
            o = c['obj'] + self.org
            o[:, 2] += 5e-4
            self.object.write_root_pose_to_sim_index(root_pose=torch.cat((o, yaw(0 * c['tyaw'])), 1)), self.object.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=DEV))
        self.scene.reset()
        self.last = torch.zeros(N, 2, device=DEV)                               # torque of bend, twist in the step before
        self.scene.update(0.)

    def wheel(self, v, w):
        """Speed forwards and turning -> joint speeds of the left and the right wheel."""
        return torch.stack((v - w * self.half_track, v + w * self.half_track), 1) / self.radius * self.sign

    # ------------------------------------------------------------------ what is true now
    def state(self):
        from isaac import matrix
        d = self.rob.data
        P, Q = d.body_link_pos_w.torch, d.body_link_quat_w.torch
        q, v = d.joint_pos.torch, d.joint_vel.torch
        B, H = matrix(P[:, self.b] - self.org, Q[:, self.b]), matrix(P[:, self.g] - self.org, Q[:, self.g])
        s = q[:, self.js]
        axle = (self.model.axle0[None].to(DEV) + s[:, :, None] * self.model.axle1[None].to(DEV)).mean(1).float()
        at = (B[:, :3, :3] @ axle[..., None])[..., 0] + B[:, :3, 3]
        lv, av = d.body_link_lin_vel_w.torch[:, self.b], d.body_link_ang_vel_w.torch[:, self.b]
        yaw = torch.atan2(B[:, 1, 0], B[:, 0, 0])
        va = lv + torch.linalg.cross(av, at - B[:, :3, 3])
        fw, side = torch.cos(yaw) * va[:, 0] + torch.sin(yaw) * va[:, 1], -torch.sin(yaw) * va[:, 0] + torch.cos(yaw) * va[:, 1]
        tcp = (H[:, :3, :3] @ self.tcp) + H[:, :3, 3]
        gl, ga = d.body_link_lin_vel_w.torch[:, self.g], d.body_link_ang_vel_w.torch[:, self.g]
        tv = gl + torch.linalg.cross(ga, tcp - H[:, :3, 3])
        return dict(base=torch.stack((at[:, 0], at[:, 1], yaw), 1), v=fw, side=side, w=av[:, 2].clone(), B=B, H=H, tcp=tcp, tcp_v=tv, tcp_w=ga, tcp_yaw=torch.atan2(H[:, 1, 0], H[:, 0, 0]), slides=s.clone(), arm=q[:, self.ja].clone(), q=q.clone(), qd=v.clone(), up=B[:, 2, 2])

    # ------------------------------------------------------------------ one physics step
    def soft_wheels(self, kd):
        """Gain of the wheel drive (a setting of the controller, not of the motor; the limit of the torque stays)."""
        self.kw = kd
        self.rob.write_joint_damping_to_sim_index(damping=torch.full((self.N, 2), float(kd), device=DEV), joint_ids=[int(i) for i in self.jw])

    def drive(self, v, w, slides, dslides, arm, darm, finger, wheel_torque=None):
        """Targets: base speed and turning (wheels only), slides, arm, fingers. Gravity of arm and slides goes into the position target, so that the limit holds for all of the torque. -> torques asked for, before the limit, and after it."""
        S, N = SPEC, self.N
        tq = torch.zeros(N, len(self.names), device=DEV)
        g = self.gravity()
        q, qd = self.rob.data.joint_pos.torch, self.rob.data.joint_vel.torch
        kp = torch.tensor([S['shoulder']['kp']] * 2 + [2 * S['elbow_motor']['kp']] * 2 + [S['wrist']['kp']], device=DEV)
        kd = torch.tensor([S['shoulder']['kd']] * 2 + [2 * S['elbow_motor']['kd']] * 2 + [S['wrist']['kd']], device=DEV)
        ga, gs = g[:, self.ja], g[:, self.js]
        pos, vel = self.q0.clone(), torch.zeros_like(tq)
        pos[:, self.ja], vel[:, self.ja] = arm + ga / kp, darm
        pos[:, self.js], vel[:, self.js] = slides + gs / S['slide']['kp'], dslides
        vel[:, self.jw] = self.wheel(v, w) + (0. if wheel_torque is None else wheel_torque * self.sign / self.kw)
        pos[:, self.jm] = torch.stack((q[:, self.ja[2]] + q[:, self.ja[3]], q[:, self.ja[2]] - q[:, self.ja[3]]), 1)      # rotors go with the elbow
        vel[:, self.jm] = torch.stack((qd[:, self.ja[2]] + qd[:, self.ja[3]], qd[:, self.ja[2]] - qd[:, self.ja[3]]), 1)
        pos[:, self.jf] = finger[:, None]
        both = 2 * S['elbow_motor']['limit']
        lim = (both - self.last.abs().flip(1)).clamp_min(.5)
        self.rob.write_joint_effort_limit_to_sim_index(limits=lim, joint_ids=self.elbow)
        self.rob.set_joint_position_target_index(target=pos), self.rob.set_joint_velocity_target_index(target=vel)
        self.scene.write_data_to_sim(), self.sim.step(render=False), self.scene.update(DT)
        q, qd = self.rob.data.joint_pos.torch, self.rob.data.joint_vel.torch
        ask = torch.cat((self.kw * (vel[:, self.jw] - qd[:, self.jw]), S['slide']['kp'] * (pos[:, self.js] - q[:, self.js]) + S['slide']['kd'] * (vel[:, self.js] - qd[:, self.js]), kp * (pos[:, self.ja] - q[:, self.ja]) + kd * (vel[:, self.ja] - qd[:, self.ja])), 1)
        top = torch.cat((torch.full((N, 2), S['wheel']['limit'], device=DEV), torch.full((N, 2), S['slide']['limit'], device=DEV), torch.full((N, 2), S['shoulder']['limit'], device=DEV), lim, torch.full((N, 1), S['wrist']['limit'], device=DEV)), 1)
        got = ask.clamp(-top, top)
        self.last = got[:, 6:8]
        return ask, got

    def gravity(self):
        """Joint torques that hold arm and slides against gravity in the pose of now."""
        v = self.rob.root_view.get_gravity_compensation_forces()
        import warp as wp
        v = wp.to_torch(v) if not torch.is_tensor(v) else v
        return v.view(self.N, -1)[:, -len(self.names):]
