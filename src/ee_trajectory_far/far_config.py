"""Settings of the long-range task. Physics, gripper and object settings are inherited from ee_trajectory_isaac (unchanged defaults).
SI units, radians. (provisional): not measured on the real robot."""
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ee_trajectory_isaac'))
os.environ.setdefault('EE_SIM_EVENTS', str(HERE / 'results/sim_events.jsonl'))
import config as _near  # noqa: E402
from config import Config, parse_set  # noqa: E402

DEG = math.pi / 180


@dataclass(frozen=True)
class Far(Config):
    mode: str = 'physics'
    method: str = 'D2A'
    task: str = 'L0'
    stage: str = 'S5'                    # only read by the PhysX backend: random table and object sizes
    num_envs: int = 4096
    env_spacing: float = 4.0             # neighbours overlap, collisions between environments are filtered (tests: physics)
    max_time: float = 15.0
    # start: around the object, TCP outside the table outline
    r0: tuple = (1.0, 2.0)               # horizontal distance TCP - object
    fan0: float = 30.0                   # start direction within +- fan0 of the outward normal of the nearest edge [deg]; 180: all around
    yaw0: float = 60.0                   # start yaw relative to the bearing of the object [deg]
    start_z: tuple = (0.07, 0.35)
    start_depth: float = -0.02           # largest depth of any gripper point inside the table outline at the start (< 0: this far outside); > 0: shallow starts above the table
    start_gap: float = 0.01              # room between gripper and object at the start
    v0: float = 0.0                      # start speed up to this share of the speed limit of the lane, any direction
    a0: float = 0.0                      # start acceleration, share of the limit
    w0: float = 0.0                      # start yaw rate, share of the limit
    depart: str = 'any'                  # start velocity 'any': any direction (F0) | 'front': along the gripper, also the first movement from rest (F1). Free afterwards
    depart_v: float = 0.2                # F1: slower starts move forwards along the start yaw until ..
    depart_d: float = 0.03               # .. this far away from the start
    mix: tuple = (0.0, 0.0)              # training only: share of lanes at 1 m/s from rest (as L2) and from rest (as L3)
    # demanded exit: a disc outside the table, passed with the object, no stop
    exit_r: tuple = (1.0, 2.0)
    exit_fan: float = 75.0
    region_r: float = 0.15
    region_sdf: float = 0.25
    pass_time: float = 0.5               # the object has to stay held this long after the passage
    # motion limits (provisional): horizontal, vertical, yaw. The horizontal speed limit is drawn per episode and observed
    v_max: tuple = (1.0, 1.0)
    v_scale: float = 3.0                 # largest v_max (unit of the observation)
    v_lim: tuple = (3.0, 0.5, 90 * DEG)
    a_lim: tuple = (3.0, 1.5, 180 * DEG)
    j_lim: tuple = (20.0, 10.0, 720 * DEG)
    on_infeasible: str = 'keep'
    t_max: float = 20.0                  # longest segment after stretching (straight baseline over 5 m)
    plan_samples: int = 40
    # action
    t_pred: tuple = (0.5, 1.2)           # duration of the local plan, log scale. Stage 1: up to 2.0, where the same braking request needs 2.5 times the distance (far_diag action)
    act_share: float = 0.5               # largest change of velocity and position asked for, share of what the limits allow within the duration
    # work space of the virtual drive (not a region of the table)
    r_max: float = 8.0
    z_lo: float = -0.10                  # TCP relative to the table top
    z_hi: float = 0.80
    # observation
    far_dirs: int = 72
    far_range: float = 7.0
    near_dirs: int = 36
    near_range: float = 1.0
    # reward
    w_progress: float = 5.0              # potential: share of the start distance covered
    w_near: float = 3.0                  # potential: object between the fingers (gripper frame, any direction)
    near_len: float = 0.20
    near_form: str = 'mouth'             # 'ball': weighted distance only (stage 1; front, side and back alike) | 'mouth': the object has to enter between the finger tips
    push_wait: float = 0.3               # a push ends the episode only if the beam has not reacted this long after it (far_diag push: a slightly pushed object is often still caught)
    push_end: bool = True                # False (diagnosis): the push flag is recorded, the episode goes on
    w_grasp: float = 10.0                # stage 1: 5, with which grasping and staying was worth less than knocking the object over
    w_lift: float = 2.0
    w_exit: float = 5.0                  # potential: share of the distance object - exit covered while holding
    w_pass: float = 3.0
    w_success: float = 7.0
    w_fail: float = 5.0                  # table contact, bump, empty closing, drop, out of the work space, time over
    w_contact: float = 5.0               # table contact or object pushed away, on top of w_fail. A failure also pays w_time for the time left: an early end must not save cost
    w_ir: float = 2.0                    # once: the beam reacted
    w_in_t: float = 0.5                  # intrusion: per second inside, saturating at d_s; stage 1: 2
    d_s: float = 0.02
    w_in_d: float = 0.75                 # intrusion: per second, (depth / d_in)^2; stage 1: 1
    d_in: float = 0.10
    w_jerk: float = 10.0                 # translation, per (j / j_ref)^2 s
    w_jerk_yaw: float = 1.0
    j_ref: float = 20.0
    w_time: float = 0.1                  # stage 1: 0.3
    w_limit: float = 2.0
    w_req: float = 0.1                   # request beyond the limits
    bump_tol: float = 0.004              # a gripper point this deep inside the known object before the IR reacted: pushed away
    # PPO
    gamma: float = 0.995                 # episodes of 60 - 250 steps
    rollout: int = 32
    epochs: int = 5
    minibatches: int = 8
    lr: float = 1e-3
    kl: float = 0.01                     # adaptive learning rate
    entropy: float = 0.003
    max_grad_norm: float = 1.0
    init_std: float = 0.5
    noise_tau: float = 0.0               # exploration: correlation time [s] of the noise on the horizontal part of the local plan, far from the object (0: independent). far_policy
    noise_gain: float = 1.0              # spread of that noise far from the object, times the learned deviation (1 near it)
    noise_near: tuple = (0.5, 1.0)       # correlation fades out between these distances to the object [m]; none once the fingers close
    hidden: tuple = (512, 256, 128)

    # D3 candidates
    c_speed_in: float = 1.0              # largest entry speed along the gripper axis (0 allowed); passes above 1 m/s hardly hold (tests: physics)
    c_forward: float = 0.02              # TCP along the gripper axis relative to the object axis; beam at +0.012, fingers -0.038 .. 0.038
    c_lift: float = 0.20                 # D3-G: largest height gained in the second segment
    c_time: tuple = (0.3, 1.0)           # D3-G: time to the grasp candidate; a candidate that needs longer is not used as a waypoint, i.e. only the last 0.5 m or so (first try: 2.0)
    c_exit_time: float = 1.0             # D3-G: duration of the second segment
    c_slack: float = 0.05                # D3-G: the planned grasp time may slip by this much per replanning
    c_side_gap: float = 0.003            # room left between object and open finger at the largest lateral offset

    @property
    def act_dim(self):
        return {'D2A': 9, 'D3A': 13, 'D3B': 16, 'D3G': 17}[self.method]


_l = dict(v0=0., a0=0., w0=0., obj_corner=0.0, v_max=(1.0, 1.0), start_z=(.07, .35), start_depth=-.02)      # every level sets every scene field: levels follow each other in one process
LEVELS = {'L-2': {**_l, 'r0': (.15, .35), 'fan0': 90., 'yaw0': 15., 'start_z': (.053, .075), 'start_depth': .12, 'exit_r': (1., 2.), 'exit_fan': 75., 'max_time': 8.},
          'L-1': {**_l, 'r0': (.3, 1.), 'fan0': 60., 'yaw0': 60., 'start_z': (.055, .2), 'start_depth': .05, 'exit_r': (1., 2.), 'exit_fan': 75., 'max_time': 10.},
          'L0': {**_l, 'r0': (1., 2.), 'fan0': 30., 'yaw0': 60., 'exit_r': (1., 2.), 'exit_fan': 75., 'max_time': 12.},
          'L1': {**_l, 'r0': (1., 3.), 'fan0': 110., 'yaw0': 120., 'exit_r': (1., 2.5), 'exit_fan': 110., 'obj_corner': 0.3, 'max_time': 15.},
          'L2': {**_l, 'r0': (1., 5.), 'fan0': 180., 'yaw0': 180., 'exit_r': (1., 3.), 'exit_fan': 180., 'obj_corner': 0.3, 'max_time': 25.}}
LEVELS['L3'] = {**LEVELS['L2'], 'v_max': (1., 3.)}
LEVELS['L4'] = {**LEVELS['L3'], 'v0': .8, 'a0': .5, 'w0': .5}
LEVELS['L5'] = {**LEVELS['L4'], 'table_w': (0.4, 2.0), 'table_d': (0.4, 1.6), 'obj_d': (0.025, 0.055), 'obj_corner': 0.5}      # sizes outside the training range (evaluation only)
LEVELS = {k: {**v, 'task': k} for k, v in LEVELS.items()}
assert all(set(v) - {'table_w', 'table_d', 'obj_d'} == set(LEVELS['L-2']) for v in LEVELS.values())


def run_info():
    """As in ee_trajectory_isaac, but uncommitted changes in this folder count too (results/stage3 was recorded before this: its 'uncommitted_code: false' is wrong)."""
    import subprocess
    r = _near.run_info()
    own = subprocess.run(['git', 'status', '--porcelain', '--', '*.py'], capture_output=True, text=True, cwd=HERE).stdout.strip()
    return {**r, 'uncommitted_code': r['uncommitted_code'] or bool(own)}


def make(**kw):
    names = {f.name for f in fields(Far)}
    assert not set(kw) - names, f'unknown settings: {set(kw) - names}'
    c = Far(**{k: tuple(v) if isinstance(v, list) else v for k, v in kw.items()})
    assert c.on_infeasible == 'keep' and c.v_scale >= c.v_max[1] and c.t_pred[0] >= 2 * c.dt
    return c


__all__ = ['Far', 'LEVELS', 'HERE', 'DEG', 'make', 'parse_set', 'run_info', 'replace', 'asdict', 'json']
