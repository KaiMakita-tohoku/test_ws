"""Settings. SI units and radians everywhere; values marked (provisional) are not measured on the real robot."""
import json
import math
from dataclasses import asdict, dataclass, fields, replace

DEG = math.pi / 180


@dataclass(frozen=True)
class Config:
    # run
    mode: str = 'geometric'              # 'geometric' (torch only) | 'physics' (Isaac Lab / PhysX)
    method: str = 'D0'                   # 'D0' 6 actions | 'D05' 7 (+ approach speed at the waypoint) | 'D1' 11
    task: str = 'T0'                     # name of the scene condition (TASKS); only a label, the fields below decide
    stage: str = 'S1'                    # S1..S5 scene flags (STAGES); D1 (S6) and physics (S7) are set by method / mode
    num_envs: int = 2048
    seed: int = 0
    # timing
    tick: float = 0.01                   # EE command, IR and gripper control period (100 Hz)
    substeps: int = 2                    # physics steps per tick (200 Hz)
    solver_pos: int = 16                 # PhysX solver iterations
    solver_vel: int = 2
    replicate: bool = False              # the start self check fails now and then with both settings (README)
    replan_ticks: int = 10               # policy period 0.1 s
    max_time: float = 15.0
    # action ranges
    t_grasp: tuple = (0.2, 2.5)          # log scale
    t_exit: tuple = (0.3, 2.0)           # log scale
    t_close: tuple = (0.1, 0.8)          # first segment while CLOSING, log scale
    exit_xy: float = 0.4                 # exit displacement, each horizontal axis of the TCP frame
    exit_z: tuple = (-0.05, 0.25)
    vg_max: float = 0.2                  # D05: speed along the grasp yaw at the waypoint, 0..vg_max
    vg_xy: float = 0.4                   # D1: velocity at the grasp waypoint (grasp-yaw frame)
    vg_z: float = 0.1
    vg_yaw: float = 45 * DEG
    exit_yaw: float = 90 * DEG
    # motion limits (provisional; horizontal = norm of x, y)
    v_lim: tuple = (0.5, 0.3, 90 * DEG)  # horizontal, vertical, yaw
    a_lim: tuple = (1.0, 0.6, 180 * DEG)
    j_lim: tuple = (5.0, 3.0, 720 * DEG)
    stretch: tuple = tuple(round(50.0 ** (i / 31), 4) for i in range(32))   # duration factors tried by the constraint handling; 50 x 0.1 s = t_max (stage 1: 11 factors up to 17, too short while closing)
    on_infeasible: str = 'least'         # no duration keeps the limits: 'least' violating one (stages 1, 2) | 'keep' the rest of the previous plan of the policy, else brake
    eta_slack: float = None              # the planned grasp time may slip by at most this much per replanning [s], after the constraint handling (None: free, stages 1 - 3)
    t_max: float = 5.0                   # longest segment after stretching
    plan_samples: int = 24               # samples per segment for limits and predicted costs
    # gripper (provisional: speed, force, delay, noise)
    close_speed: float = 0.10            # m/s per finger
    grip_force: float = 15.0             # N per finger (motor: rated 1.3 Nm, about 17 N per finger at the 0.0375 m crank)
    finger_kp: float = 3000.0
    finger_kd: float = 60.0
    ir_delay_ticks: int = 1              # IR detection -> start of closing
    ir_noise: float = 0.0                # probability of flipping one IR reading
    hold_speed: float = 0.005            # finger speed below which closing counts as finished
    hold_ticks: int = 3
    open_tol: float = 0.006              # proxy hold: opening > known diameter - open_tol ...
    open_tol_hi: float = 0.010           # ... and < known diameter + open_tol_hi (a tilted object is wider; stage 1: 0.006; chosen in analyze.py grasp)
    table_proxy: str = 'reference'       # table interference from map + 'reference' pose | 'actual' pose (stage 1; misses contacts)
    # virtual EE drive (gravity compensated, not the dynamics of the real arm)
    ee_kp: float = 6000.0
    ee_kd: float = 200.0
    ee_force: float = 60.0
    yaw_kp: float = 200.0
    yaw_kd: float = 6.0
    yaw_torque: float = 8.0
    # scene
    table_w: tuple = (0.6, 1.5)
    table_d: tuple = (0.5, 1.2)
    table_h: tuple = (0.65, 0.90)
    table_t: tuple = (0.02, 0.05)
    obj_d: tuple = (0.03, 0.05)
    obj_h: tuple = (0.06, 0.10)
    obj_m: tuple = (0.05, 0.20)
    obj_edge: tuple = (0.03, 0.20)       # object centre to the nearest edge (at least radius + 5 mm)
    friction: float = 0.8                # object, fingers, table (provisional)
    random_physics: bool = False         # S8: mass, friction, closing speed
    grasp_h_min: float = 0.052           # TCP height above the top: gripper body reaches 0.041 below the TCP
    start_r: tuple = (0.30, 0.65)        # start distance TCP - object (horizontal)
    start_fan: float = 60 * DEG          # start bearing around the outward edge normal
    start_yaw: float = 60 * DEG          # start yaw error to the bearing of the object
    start_z: tuple = (0.07, 0.25)        # TCP above the top
    v0_frac: tuple = (0.2, 0.6)
    a0_frac: float = 0.5
    # explicit start distributions; None = stage 1 behaviour (v0_frac, a0_frac)
    v0_range: tuple = None               # horizontal speed [m/s]
    v0_dir: tuple = (0.0, 180.0)         # angle between the velocity and the direction to the object [deg], either side
    v0_z: float = 0.4                    # vertical speed, share of the limit (uniform, both signs)
    w0_range: tuple = (0.0, 0.0)         # yaw rate [deg/s], either sign
    a0_range: tuple = (0.0, 0.0)         # horizontal acceleration [m/s2], any direction
    alpha0_range: tuple = (0.0, 0.0)     # yaw acceleration [deg/s2], either sign
    obj_corner: float = 0.0              # share of objects placed near a table corner (both edges within obj_edge)
    # demanded exit: a disc outside the table that the object has to reach
    exit_mode: str = 'free'              # 'free' | 'region'
    exit_share: float = 1.0              # 'region': share of the episodes with a demand (mask 1), the others leave freely (mask 0)
    region_r: float = 0.12
    region_sdf: float = 0.25             # distance of the disc centre from the table outline
    region_fan: float = 75.0             # direction object -> centre around the outward edge normal [deg]
    obs_exit: bool = False               # append exit direction, position and mask to the observation (needed for 'region')
    # map / observation
    n_dirs: int = 36
    ray_max: float = 1.0
    acc_filter: float = 0.3              # low-pass gain of the acceleration estimated from velocities
    d_allow: float = 0.05                # allowed penetration beyond the object depth (provisional)
    d_ref: float = 0.05
    # reward
    w_progress: float = 5.0              # per 0.5 m of approach
    w_grasp: float = 3.0                 # once: proxy hold established
    w_lift: float = 3.0
    w_exit: float = 5.0
    w_success: float = 10.0
    w_fail: float = 10.0                 # table contact, empty closing, drop (proxy)
    w_excess: float = 8.0                # 2: 4 mm overruns practically free; 20: a deep but successful grasp ranks below standing still
    w_excess_lin: float = 0.0            # per second and d_ref of excess depth, on top of the quadratic term
    w_excess_peak: float = 0.0           # per d_ref of growth of the deepest excess so far in the episode
    w_jerk: float = 4.0                  # 1: braking first (twice the jerk) costs almost nothing; 8: slower motions start to pay off
    lam_yaw_jerk: float = 0.3
    w_time: float = 0.3
    w_limit: float = 2.0                 # per second while the executed reference breaks a motion limit (no duration kept them)
    w_pred: float = 0.1                  # predicted trajectory (time averages), on top of the executed part
    w_pred_hit: float = 2.0              # share of the predicted trajectory inside the table board (0.2 taught too little)
    # success
    lift: float = 0.05
    clear: float = 0.05
    hold_time: float = 0.5
    # PPO (RSL-RL)
    rollout: int = 64
    epochs: int = 4
    minibatches: int = 8
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    max_grad_norm: float = 0.5
    init_std: float = 0.6
    hidden: tuple = (256, 256, 128)

    @property
    def dt(self):
        return self.tick * self.replan_ticks

    @property
    def act_dim(self):
        return {'D0': 6, 'D05': 7, 'D1': 11}[self.method]

    @property
    def max_steps(self):
        return round(self.max_time / self.dt)

    def flags(self):
        return STAGES[self.stage]

    def save(self, path):
        json.dump(asdict(self), open(path, 'w'), indent=1)

    @staticmethod
    def load(path, **over):
        return make(**{**json.load(open(path)), **over})


# rand_start: position and yaw; v0, a0: non-zero initial velocity / acceleration; rand_scene: table and object
STAGES = {}
_f = dict(rand_start=False, v0=False, a0=False, rand_scene=False)
for _n, _k in (('S1', None), ('S2', 'rand_start'), ('S3', 'v0'), ('S4', 'a0'), ('S5', 'rand_scene')):
    if _k:
        _f = {**_f, _k: True}
    STAGES[_n] = _f


# scene conditions of stage 2; every entry sets all scene fields, so it can be applied on top of a stored config
_t = dict(stage='S5', v0_range=None, v0_dir=(0., 180.), v0_z=0.4, w0_range=(0., 36.), a0_range=(0., 0.5), alpha0_range=(0., 90.), obj_corner=0.0,
          exit_mode='free')
_fast, _spin = dict(v0_range=(0.3, 0.5)), dict(w0_range=(36., 80.), a0_range=(0.5, 0.9), alpha0_range=(90., 160.))
TASKS = {'T0': _t,                                                          # S5 of stage 1 (0.1-0.3 m/s, any direction)
         'T1': {**_t, **_fast, 'v0_dir': (0., 30.)},                        # faster, roughly towards the object
         'T2': {**_t, **_fast},                                             # faster, any direction
         'T3': {**_t, **_spin, 'v0_range': (0.1, 0.3)},                     # speed of T0, large yaw rate and accelerations
         'T4': {**_t, 'exit_mode': 'region'},
         'T5': {**_t, **_fast, **_spin, 'exit_mode': 'region'},
         'T6': {**_t, 'obj_corner': 1.0}}
TASKS['T5H'] = {**TASKS['T5'], 'v0_range': (0.4, 0.5), 'v0_dir': (30., 90.)}    # stage 3: part of T5 where the straight motion is weakest
TASKS = {k: {**v, 'task': k} for k, v in TASKS.items()}


def make(**kw):
    names = {f.name for f in fields(Config)}
    assert not set(kw) - names, f'unknown settings: {set(kw) - names}'
    kw = {k: tuple(v) if isinstance(v, list) else v for k, v in kw.items()}
    c = Config(**kw)
    assert c.mode in ('geometric', 'physics') and c.method in ('D0', 'D05', 'D1') and c.stage in STAGES
    assert c.exit_mode in ('free', 'region') and c.table_proxy in ('reference', 'actual') and c.on_infeasible in ('least', 'keep')
    return c


def run_info():
    """Commit, state of the working tree and command, stored next to every result."""
    import subprocess
    import sys
    import time
    from pathlib import Path
    git = lambda *a: subprocess.run(['git', *a], capture_output=True, text=True, cwd=Path(__file__).resolve().parent).stdout.strip()
    return dict(commit=git('rev-parse', 'HEAD'), uncommitted_code=bool(git('status', '--porcelain', '--', '*.py')), command=' '.join(sys.argv), time=time.strftime('%F %T'))


def parse_set(items):
    """['key=json', ...] -> dict."""
    out = {}
    for it in items or []:
        k, v = it.split('=', 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


__all__ = ['run_info', 'Config', 'STAGES', 'TASKS', 'make', 'parse_set', 'replace', 'DEG']
