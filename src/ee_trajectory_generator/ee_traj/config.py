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
    # --- mobile base ('base' sensor): unicycle that follows the EE with a simple controller ---
    base_distance: float = 0.55     # desired EE distance from the base centre (arm reach)
    base_reach: tuple = (0.3, 0.8)  # EE distance range counted as reachable (metric only)
    base_v_max: float = 0.6
    base_w_max: float = 1.5
    base_a_max: float = 1.0
    base_alpha_max: float = 3.0
    base_k_v: float = 3.0           # v = k_v (distance - base_distance) cos(bearing)
    base_k_w: float = 3.0           # w = k_w bearing (bearing of the EE seen from the base)
    base_init_yaw: float = 0.5      # initial base heading: EE yaw + U(-x, x); the base starts base_distance behind
    base_length: float = 0.5        # footprint for the base collision metric (the base does not end episodes)
    base_width: float = 0.4
    lidar_offset: float = 0.2       # LiDAR position forward of the base centre
    lidar_rays: int = 180
    lidar_fov: float = 6.283185307179586
    lidar_range: float = 4.0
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
