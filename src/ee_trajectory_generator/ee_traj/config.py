"""All settings of the EE trajectory generator in one dataclass (SI units: m, s, rad)."""
import json
from dataclasses import asdict, dataclass, field, fields, replace


@dataclass(frozen=True)
class Config:
    # --- run ---
    device: str = 'auto'            # 'auto' | 'cuda' | 'cpu'
    num_envs: int = 4096
    seed: int = 0
    # --- receding horizon ---
    horizon: float = 1.0            # length of each generated trajectory
    replan: float = 0.1             # policy period; the first `replan` seconds are executed
    sample_dt: float = 0.02         # trajectory sampling period
    max_time: float = 10.0          # episode limit (truncation)
    # --- motion limits (shared by every representation) ---
    v_max: float = 0.5              # translational speed, norm
    w_max: float = 1.5              # angular speed
    a_max: float = 1.0              # translational acceleration, norm
    alpha_max: float = 3.0          # angular acceleration
    # --- representation: 'A' velocity command, 'B' waypoints, 'C' cubic Bezier ---
    action_mode: str = 'C'
    waypoints: int = 5              # B: number of waypoints spread evenly over the horizon
    # --- curriculum stage (1 position, 2 pose, 3 pose + obstacles) ---
    stage: int = 1
    # --- scene ---
    arena: float = 2.0              # start and goal are drawn in [-arena, arena]^2
    bound: float = 3.5              # |x| or |y| beyond this ends the episode (out_of_bounds)
    goal_distance: tuple = (0.5, 2.0)
    pos_tol: float = 0.05
    yaw_tol: float = 0.15
    # --- gripper (EE frame: x = approach direction, origin = palm front centre) ---
    opening: float = 0.09
    finger_length: float = 0.07
    finger_thickness: float = 0.005
    palm_depth: float = 0.03
    # --- obstacles (EE collides with them) and tables (EE passes above them) ---
    obstacles: tuple = (1, 4)       # number per episode in stage 3 (inclusive)
    obstacle_size: tuple = (0.08, 0.40)
    obstacle_shapes: tuple = ('rect', 'square', 'circle', 'trapezoid')
    obstacle_on_path: float = 1.0   # probability that the first obstacle is placed near the start-goal segment
    tables: int = 1
    table_size: tuple = (0.6, 1.4)
    table_shapes: tuple = ('rect', 'square', 'circle', 'ellipse', 'trapezoid', 'L')
    object_size: float = 0.04
    spawn_clearance: float = 0.05   # obstacles keep this clearance from the gripper at start and goal
    spawn_candidates: int = 16
    polygon_vertices: int = 12      # vertices of round shapes; every part is padded to this many
    collision_substeps: int = 4     # collision checks per sample interval (linear interpolation)
    # --- obstacle observation: 32 EE-centred sectors (min distance per sector, sees obstacles only) ---
    # sensor 'ee': legacy virtual rays cast from the EE origin. Not available on the robot (the EE carries no
    #   LiDAR); kept only so that the earlier runs reproduce.
    # sensor 'base': the points the base-mounted LiDAR sees (line of sight from the base, occlusion included),
    #   transformed into the EE frame with the known base-EE relative pose and binned into the same sectors.
    sensor: str = 'ee'
    rays: int = 32                  # EE-centred sectors (= rays for 'ee')
    ray_range: float = 1.0          # sector range around the EE
    obs_noise: float = 0.0          # std of range noise (m), evaluation of robustness
    # --- mobile base ('base' sensor), from src/urdf_zentai (base_link frame: x forward, origin = turning centre) ---
    # unicycle that follows the EE: the shoulder (arm base) keeps base_distance from the EE.
    base_shoulder: float = -0.22    # shoulder (Arm_Base_Link) x; the arm reaches 0.04..0.77 m from it horizontally
    base_distance: float = 0.5      # desired horizontal EE distance from the shoulder
    base_reach: tuple = (0.32, 0.75)  # reachable: in front of the chassis front (0.10 = 0.32 from the shoulder)
    base_v_max: float = 0.6
    base_w_max: float = 1.5
    base_a_max: float = 1.0
    base_alpha_max: float = 3.0
    base_k_v: float = 3.0           # v = k_v (distance - base_distance) cos(bearing)
    base_k_w: float = 3.0           # w = k_w bearing (bearing of the EE seen from the base origin)
    base_init_yaw: float = 0.5      # initial base heading: start-to-goal direction + U(-x, x); the shoulder starts
                                    # base_distance behind the EE (the EE yaw is free: shoulder and wrist turn fully)
    base_footprint: tuple = (-0.552, 0.098, 0.341)  # chassis + wheels: x from rear to front, half width
    # obstacle avoidance of the base with its own LiDAR (user decision 2026-12-24 "1"), once per policy step
    # (= the 10 Hz scan): the base heads for the free direction nearest to the EE (no scan point in a corridor
    # of its width + margin over base_avoid_look ahead), brakes to stop short of points in front of it and limits
    # its yaw rate so that the body's swing does not reach points alongside it (current scan + short-term map).
    # Forward only (the LiDAR does not see behind). Not an episode end: base_collision / base_stuck are reported.
    base_avoid: bool = True
    base_avoid_margin: float = 0.05
    base_avoid_look: float = 1.2
    base_memory: int = 8            # scans kept as a short-term map (odometry), every 2nd ray; 0 = current scan only
    # the EE trajectory must keep the whole body feasible (user decision 2026-12-24): the episode ends with
    # r_collision when the base footprint touches an obstacle or the EE leaves base_reach from the shoulder
    base_terminate: bool = True
    # obstacles around the base for the policy: per base sector (from the footprint centre), the distance from the
    # footprint to the nearest scan point of the current scan + short-term map (base_obs_range = nothing); 0 = off
    base_obs_sectors: int = 16
    base_obs_range: float = 1.0
    # Livox MID-360 on the chassis front (x 0.090, height 0.511), pitched 45 deg: the band -7..52 deg covers the
    # front down to the floor; behind it sees only above 27..37 deg and the chassis (up to 0.77 m) blocks it.
    # In the plane: rays over the front `lidar_fov`, from the mount point.
    lidar_offset: float = 0.090
    lidar_rays: int = 180
    lidar_fov: float = 4.1887902047863905   # 240 deg (bearing +-120 deg: world elevation from +5.5 deg)
    lidar_min_range: float = 0.1
    lidar_range: float = 4.0
    # wrist camera (Logitech C270 on Gripper_Base_Link, looking along the approach axis, RGB only, no depth):
    # bounding box of the target object, when it is in the field and in line of sight: visible flag, centre
    # (tan(bearing) / tan(fov/2)) and width (object_size / distance / tan(fov/2)), as a detector would give.
    camera: bool = False
    camera_fov: float = 0.8517      # horizontal (55 deg diagonal, 16:9 -> 48.8 deg)
    camera_range: float = 1.5       # detection limit assumed for the detector
    camera_offset: float = 0.0      # camera x in the EE frame (0.024 ahead and 0.07 above the gripper base)
    camera_noise: float = 0.0       # std of the box centre and width (normalised image units)
    object_noise: float = 0.0       # std of a per-episode offset of the known object position (m)
    # --- tracking error of a future whole-body controller (off for training) ---
    track_pos_noise: float = 0.0    # std per policy step (m)
    track_yaw_noise: float = 0.0    # std per policy step (rad)
    # --- reward ---
    w_progress: float = 1.0
    yaw_weight: float = 0.2         # m per rad in the progress distance (stage >= 2)
    r_success: float = 10.0
    r_collision: float = -10.0
    r_time: float = -0.01
    aux_prediction: bool = False    # auxiliary penalty on the whole predicted trajectory
    w_aux_collision: float = 1.0    # times the fraction of colliding predicted samples
    w_aux_violation: float = 1.0    # times the mean raw-to-feasible deviation / (v_max * horizon)
    # --- PPO ---
    rollout_steps: int = 32
    epochs: int = 5
    minibatches: int = 8
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy: float = 0.003
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 256
    init_log_std: float = -0.5
    total_transitions: int = 2_000_000
    stages: tuple = ()              # curriculum: ((stage, transitions), ...); empty = `stage` only
    eval_every: int = 1_000_000
    eval_episodes: int = 1024
    eval_seed: int = 10_000
    compile_filter: bool = True     # torch.compile the feasibility filter (and the base LiDAR ray casting) on CUDA
                                    # (float rounding ~1e-6 differs)

    @property
    def samples(self):
        return round(self.horizon / self.sample_dt)

    @property
    def executed(self):
        return round(self.replan / self.sample_dt)

    @property
    def max_steps(self):
        return round(self.max_time / self.replan)

    def check(self):
        assert self.action_mode in ('A', 'B', 'C'), self.action_mode
        assert self.stage in (1, 2, 3), self.stage
        assert self.sensor in ('ee', 'base'), self.sensor
        for a, b in ((self.horizon, self.sample_dt), (self.replan, self.sample_dt), (self.max_time, self.replan)):
            assert abs(a / b - round(a / b)) < 1e-9, 'periods must be integer multiples'
        assert self.executed <= self.samples
        assert self.samples % self.waypoints == 0, 'waypoints must split the horizon samples evenly'
        assert min(self.v_max, self.w_max, self.a_max, self.alpha_max) > 0
        return self

    def to_json(self):
        return json.dumps(asdict(self), indent=1)

    @staticmethod
    def load(path=None, **override):
        data = {}
        if path:
            with open(path) as f:
                data = json.load(f)
        data.update(override)
        names = {f.name for f in fields(Config)}
        unknown = set(data) - names
        assert not unknown, f'unknown settings {unknown}'
        for k, v in data.items():
            if isinstance(v, list):
                data[k] = tuple(tuple(x) if isinstance(x, list) else x for x in v)
        return Config(**data).check()


def stage_config(cfg, stage):
    return replace(cfg, stage=stage)
