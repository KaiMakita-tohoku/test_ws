"""Settings (SI units: m, s, rad) and the robot dimensions taken from src/urdf_zentai.

Robot values were read from urdf/urdf_zentai.urdf and mujoco/urdf_zentai.xml (commit 6b8c54e, 2026-12-24);
see README.md "Robot model" for the full list, the URDF/MJCF differences and how each value was obtained.
"""
import json
import math
from dataclasses import asdict, dataclass, fields, replace

# ---------------------------------------------------------------- robot (gripper base frame G) ----
# G = Gripper_Base_Link: x = approach direction, y = finger travel, z = down in the horizontal grasp
# (at zero joint angles G's axes in base_link are x, -y, -z). Boxes are min/max corners of the collision
# meshes in G (MuJoCo mesh vertices), finger boxes at opening q (Finger_1/2 prismatic, 0..0.0344 m each;
# q = 0 closed, inner faces 0.0001 + q from the centre line).
FINGER_X = (0.0701, 0.1451)          # Finger_1/2_Link, along the approach axis
FINGER_Y_INNER0 = 0.0001             # inner face at q = 0
FINGER_THICK = 0.025                 # inner to outer face
FINGER_Z = (-0.03, 0.03)
FINGER_TRAVEL = 0.0344               # per finger (MJCF range; URDF 0.034388)
GRIPPER_BASE_BOX = ((0.0, -0.0775, -0.085), (0.0671, 0.0775, 0.04))     # Gripper_Base_Link (incl. rail)
CAMERA_BOX = ((-0.0005, -0.0589, -0.105), (0.0235, 0.0276, -0.055))       # Camera_Link housing
WRIST_BOX = ((-0.349, -0.04, -0.0425), (0.0, 0.04, 0.04))                 # Wrist_Twist_Link (forearm)
TCP_G = (0.1076, 0.0, 0.0)           # grasp centre: middle of the finger pads (x 0.0701..0.1451), between them
IR_BEAM_X = 0.12                     # IR_Break_Sensor_1/2 origins (x 0.12 in G), beam across the fingers
# wrist camera (Logitech C270): MJCF camera 'c270' at Camera_Link + 0.005 x, i.e. (0.024, 0, -0.07) in G,
# looking along +x of G, image up = -z of G (world up); 1280x720, fovy 28.634 deg (55 deg diagonal)
CAMERA_POS_G = (0.024, 0.0, -0.07)
CAMERA_SIZE = (1280, 720)
CAMERA_FOVY = math.radians(28.6341114772959)


@dataclass(frozen=True)
class Config:
    # --- run ---
    device: str = 'auto'
    num_envs: int = 4096
    seed: int = 0
    # --- method: 'A' acceleration, 'B' quintic to a terminal state, 'C' jerk sequence ---
    method: str = 'C'
    jerk_segments: int = 5
    b_mode: str = 'full'             # B0 'full' 12-D; B1 'zero_acc' 8-D (terminal a = 0); B2 'dynamic' (ranges from the
                                     # current state and limits); B3 'residual' (terminal state of a feasible reference)
    c_mode: str = 'seq'              # C1/C2 'seq' (jerk_segments x 4); C0 'single' (one jerk per policy period, 4-D,
                                     # predicted tail by a linear braking law, see trajectory.py)
    # --- receding horizon ---
    horizon: float = 1.0
    replan: float = 0.1
    sample_dt: float = 0.02
    max_time: float = 15.0
    # --- limits (horizontal = norm of x, y) ---
    v_h: float = 0.5
    v_z: float = 0.3
    a_h: float = 1.0
    a_z: float = 0.6
    j_h: float = 5.0
    j_z: float = 3.0
    w_yaw: float = math.radians(90)
    al_yaw: float = math.radians(180)
    j_yaw: float = math.radians(720)
    lam_mode: str = 'group'          # 'group': one blending factor per group (h, z, yaw); 'common': one for all (v1, v2)
    brake_tau: float = 0.5           # fallback: decelerate with a = -v / tau (within the limits)
    # --- grasp orientation (roll, pitch of G about the yaw frame; default = horizontal grasp, G z down) ---
    roll: float = math.pi
    pitch: float = 0.0
    opening: float = FINGER_TRAVEL   # finger opening per side during the approach (m)
    wrist_length: float = 0.10       # length of the forearm behind G counted in the gripper outline
    # --- curriculum (stage -> scene flags in STAGE_FLAGS; a flag set here overrides the stage) ---
    stage: str = '1'
    stages: tuple = ('1', '2a', '2b', '2c', '2d', '3a', '3b', '3c', '4')
    yaw_goal: bool = None            # yaw condition and yaw term of the potential
    yaw_hold: bool = None            # yaw goal = start yaw (Stage 1 from v5)
    stage1_yaw_hold: bool = True     # False: Stage 1 without a yaw goal (v1-v4 runs)
    init_vel: bool = None            # S1: non-zero initial velocity (modes below)
    init_acc: bool = None            # non-zero initial acceleration
    pass_share: float = None         # S2: share of pass-through goals
    table: bool = None
    edge_start_share: float = None   # S3: share of starts near the approach edge (moving along / into the table)
    depart: bool = None              # S4: keep running depart_time after a pass, success at its end
    random_table: bool = None
    yaw_fixed_without_goal: bool = True   # lanes without a yaw goal: yaw lam = 0 (yaw brakes to a stop; v3 run: False)
    rehearsal: float = 0.25          # share of lanes that get a scene of an earlier stage (training; evaluation uses 0)
    promote_success: float = 0.95
    promote_excess: float = 0.05     # stage >= 3: share of episodes exceeding the allowed depth
    promote_streak: int = 2
    # --- scene ---
    workspace: tuple = (-3.0, 3.0, -3.0, 3.0, 0.3, 1.4)   # x, y, z bounds (scenes reach about 2.3 m); leaving them ends the episode
    start_distance: tuple = (0.4, 1.2)
    table_size: tuple = (1.0, 0.8)   # width, depth in stage 3
    table_height: float = 0.75       # stage 3
    table_width_range: tuple = (0.6, 1.5)    # stage 4
    table_depth_range: tuple = (0.5, 1.2)
    table_height_range: tuple = (0.65, 0.9)
    table_shapes: tuple = ('rect',)
    object_width: tuple = (0.03, 0.06)
    object_height: tuple = (0.10, 0.16)
    target_depth: tuple = (0.03, 0.20)
    edge_margin: float = 0.10        # object at least this far from the corners along the edge
    start_clearance: float = 0.05    # every gripper point at least this far outside the table at start
    start_height: tuple = (-0.05, 0.30)      # start TCP height relative to the table top
    init_vel_frac: tuple = (0.2, 0.6)        # initial horizontal speed as a fraction of v_h
    init_acc_frac: float = 0.5               # initial |a| per group up to this fraction of the limit
    vel_modes: tuple = ('toward', 'ortho', 'away', 'inward', 'edge')   # inward / edge need a table
    edge_start_offset: tuple = (0.25, 0.8)   # S3: along the edge from the object (m)
    edge_start_out: tuple = (0.06, 0.30)     # S3: TCP outside the edge (m)
    edge_start_height: tuple = (0.06, 0.20)  # S3: TCP above the top (the gripper can pass over the table)
    pass_speeds: tuple = (0.1, 0.2, 0.3)
    pass_dirs: tuple = ('edge', 'leave')     # with a table: along the edge / out of the table
    pass_dirs_free: tuple = ('forward', 'lateral', 'backward')   # without a table, relative to the goal yaw
    depart_time: tuple = (0.5, 1.0)
    # --- success ---
    pos_tol: float = 0.02
    yaw_tol: float = math.radians(5)
    stop_speed: float = 0.05
    stop_yaw_rate: float = 0.1
    pass_speed_tol: float = 0.05     # | |v| - v_goal |
    pass_dir_tol: float = math.radians(20)   # angle between v and the goal velocity
    # --- table penetration ---
    depth_mode: str = 'sdf'          # 'sdf' or 'edge' (inward normal of the approach edge)
    depth_margin: float = 0.05
    depth_ref: float = 0.1
    # --- observation ---
    table_obs: str = 'oracle'        # 'oracle' (true rectangle) or 'none'; 'lidar' is an interface only
    camera_obs: bool = False
    object_bias: float = 0.0         # per-episode offset of the known object position (uniform +-, m)
    history_points: int = 4
    # --- reward ---
    w_progress: float = 5.0
    w_goal: float = 20.0
    w_in: float = 2.0
    w_jerk: float = 1.0              # reward check v2 + Stage 1 sweep (results/reward_check_v2, wsweep_*; spec 0.1)
    w_time: float = 0.3              # reward check v2 (spec initial 0.1)
    w_failure: float = 10.0
    l_ref: float = 1.0
    pass_vel_tau: float = 1.0        # pass lanes: potential includes tau * |v - goal velocity| (reward check v4; v1-v5: 0)
    lambda_yaw: float = 1.0          # reward check v3 (largest value with still > through the table; v1, v2: 0.5)
    progress_gamma: float = 1.0      # r_progress = g*phi(s') - phi(s); 1.0: zero when staying (not strictly the
                                     # discounted potential-based shaping for gamma = 0.99, see README)
    j_lin_ref: float = 5.0
    j_yaw_ref: float = math.radians(720)
    aux_prediction: bool = False     # P1/C2: auxiliary evaluation of the predicted part after the executed period
    aux_weight: float = 1.0
    # --- PPO ---
    rollout_steps: int = 128
    minibatch: int = 16384
    epochs: int = 4
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    max_grad_norm: float = 0.5
    entropy: float = 0.0
    value_coef: float = 0.5
    hidden: tuple = (256, 256)
    init_log_std: float = -0.5
    total_transitions: int = 10_000_000
    eval_every: int = 2_000_000
    eval_episodes: int = 1024
    eval_seed: int = 10_000

    # derived
    @property
    def samples(self):
        return round(self.horizon / self.sample_dt)

    @property
    def executed(self):
        return round(self.replan / self.sample_dt)

    @property
    def max_steps(self):
        return round(self.max_time / self.replan)

    @property
    def action_dim(self):
        if self.method == 'A' or (self.method == 'C' and self.c_mode == 'single'):
            return 4
        if self.method == 'B':
            return 8 if self.b_mode == 'zero_acc' else 12
        return 4 * self.jerk_segments

    def flags(self):
        """Scene flags of the stage, with the explicitly set ones taking precedence."""
        f = dict(STAGE_FLAGS[self.stage])
        if not self.stage1_yaw_hold and f['yaw_hold']:
            f.update(yaw_goal=False, yaw_hold=False)
        for k in f:
            if getattr(self, k) is not None:
                f[k] = getattr(self, k)
        return f

    def check(self):
        assert self.method in ('A', 'B', 'C')
        assert self.stage in STAGE_FLAGS and set(self.stages) <= set(STAGE_FLAGS)
        assert self.lam_mode in ('group', 'common')
        assert self.b_mode in ('full', 'zero_acc', 'dynamic', 'residual') and self.c_mode in ('seq', 'single')
        assert set(self.vel_modes) <= {'toward', 'ortho', 'away', 'inward', 'edge'}
        assert set(self.pass_dirs) <= {'edge', 'leave'} and set(self.pass_dirs_free) <= {'forward', 'lateral', 'backward'}
        assert self.depth_mode in ('sdf', 'edge')
        assert self.table_obs in ('oracle', 'none'), 'lidar table observation: interface only (sensors.py)'
        for a, b in ((self.horizon, self.sample_dt), (self.replan, self.sample_dt), (self.max_time, self.replan)):
            assert abs(a / b - round(a / b)) < 1e-9
        assert self.samples % self.jerk_segments == 0
        assert 0 <= self.opening <= FINGER_TRAVEL
        assert set(self.table_shapes) <= {'rect'}, 'only rectangles are implemented'
        return self

    def to_json(self):
        return json.dumps(asdict(self), indent=1)

    @staticmethod
    def load(path=None, **override):
        data = json.load(open(path)) if path else {}
        if path:                                  # runs of earlier versions: keep their behaviour
            data.setdefault('lam_mode', 'common')
            data.setdefault('rehearsal', 0.0)
            data.setdefault('lambda_yaw', 0.5)
            data.setdefault('yaw_fixed_without_goal', False)
            data.setdefault('stage1_yaw_hold', False)
            data.setdefault('pass_vel_tau', 0.0)
        data.update(override)
        names = {f.name for f in fields(Config)}
        assert not set(data) - names, f'unknown settings {set(data) - names}'
        data = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
        return Config(**data).check()


_F = dict(yaw_goal=True, yaw_hold=True, init_vel=False, init_acc=False, pass_share=0.0, table=False, edge_start_share=0.0,
          depart=False, random_table=False)
STAGE_FLAGS = {}
for _name, _add in (('1', {}), ('2a', dict(yaw_hold=False)), ('2b', dict(init_vel=True)), ('2c', dict(init_acc=True)),
                    ('2d', dict(pass_share=0.75)), ('3a', dict(table=True)), ('3b', dict(edge_start_share=0.5)),
                    ('3c', dict(depart=True)), ('4', dict(random_table=True))):
    _F = {**_F, **_add}
    STAGE_FLAGS[_name] = dict(_F)


def with_stage(cfg, stage):
    return replace(cfg, stage=stage)
