# EE trajectory generator (receding horizon, PPO)

The upper layer of a planned two-layer controller: a single PPO actor generates local end-effector (EE)
trajectories in SE(2) online. A future whole-body controller is meant to follow them and to keep the base
and arm clear of obstacles; it is **not** implemented here. A trajectory generated for the EE alone is not
guaranteed to be executable by the whole robot, and nothing here claims whole-body success.

Independent of the rest of the workspace (no imports from other folders). Python 3.10+, PyTorch 2.x,
NumPy, Matplotlib; videos also need imageio with imageio-ffmpeg.

## Files

| file | role |
|---|---|
| `ee_traj/config.py` | every setting (one dataclass, SI units) |
| `ee_traj/geometry.py` | SE(2), random shapes, SAT overlap, polygon distance, ray casting (batched) |
| `ee_traj/trajectory.py` | representations A/B/C, shared feasibility filter, whole-body interface |
| `ee_traj/env.py` | GPU batch environment (scene generation, sensor, receding horizon, rewards, metrics) |
| `ee_traj/ppo.py` | standard PPO (GAE, normalisation, clipping, entropy, gradient clipping) |
| `ee_traj/baselines.py` | non-learned baselines: straight line, potential field on the same sensor |
| `ee_traj/evaluate.py` | batched evaluation, one episode per lane |
| `ee_traj/render.py` | videos: one frame per replanning step with the predicted trajectory of that step |
| `train.py` | training (curriculum stages continue one policy) |
| `compare.py` | all methods x conditions (unseen seeds, sizes, shapes, sensor noise, tracking error) |
| `make_videos.py` | success and failure videos (collision, timeout, out of bounds, oscillation) |
| `profile_components.py` | per-component timing |
| `tests/test_core.py` | unit tests |
| `build_notebook.py` | writes the self-contained `ee_trajectory_generator.ipynb` |
| `configs/` | training settings used for the runs |

## Run

```bash
cd src/ee_trajectory_generator
python tests/test_core.py            # cuda if available, or: python tests/test_core.py cpu
python profile_components.py 4096
python train.py --config configs/curriculum_C.json --out runs/curriculum_C
python compare.py --runs runs/curriculum_A runs/curriculum_B runs/curriculum_C --out results/comparison
python make_videos.py --run runs/curriculum_C --out runs/curriculum_C/videos
python build_notebook.py             # then open ee_trajectory_generator.ipynb (local Jupyter or Colab)
```
`--set key=value` overrides any setting, e.g. `--set num_envs=1024 device=\"cpu\"`.

## Problem

* State of the EE: pose (x, y, θ) and velocity (vx, vy, ω), world frame; θ wrapped to [-π, π).
* Gripper: palm and two fingers (3 rectangles; opening 0.09 m, fingers 0.07 × 0.005 m, palm depth 0.03 m),
  x of the EE frame = approach direction, origin = palm front centre.
* Scene per episode: start pose (velocity 0), goal pose 0.5–2.0 m away, a table (rectangle, square,
  circle, ellipse, trapezoid or L) with an object on it, obstacles (stage 3: 1–4, rectangle, square,
  circle or trapezoid, 0.08–0.40 m; the first one is placed near the start–goal segment).
  The EE moves above tables (no collision and no sensing; the 2-D model assumes the EE is above the top).
  Obstacles are what the EE collides with. The object is in the observation (stages 4–5 are not built).
* Stages (one policy throughout, `stages` in the config): 1 position only, 2 pose, 3 pose + obstacles.

### Representations (`action_mode`), limits shared

Every representation produces a reference over the horizon H = 1.0 s sampled every 0.02 s. One filter
turns it into the generated trajectory (`trajectory.feasible`), so v ≤ 0.5 m/s, ω ≤ 1.5 rad/s,
a ≤ 1.0 m/s², α ≤ 3.0 rad/s² hold identically for all of them:

    v_k = clip_ball(v_{k-1} + clip_ball(v_des - v_{k-1}, a_max Δt), v_max),  p_k = p_{k-1} + v_k Δt
    (rotation the same with scalar clips); v_des = (ref_k - p_{k-1}) / Δt (B, C) or the command (A)

A feasible reference passes unchanged (tested); the filter only acts on infeasible ones, and how much it acts
is measured (`reference_deviation`, `reference_violation_rate`) and can be penalised (`aux_prediction`).

* **A** velocity command (vx, vy, ω) in the EE frame at planning time, held over the horizon (baseline).
* **B** 5 waypoints at 0.2 s spacing (pose increments in the planning EE frame, each ≤ v_max·0.2 s and
  ω_max·0.2 s), cubic Hermite segments; node velocities: current velocity at t = 0, central differences inside.
* **C** cubic Bézier over the horizon: P0 = current pose, P1 = P0 + v0·H/3 (B'(0) = v0: velocity continuity by
  construction), P2 and P3 from the actor (6 numbers). Chosen because continuity needs no extra constraint
  and the curve and its derivatives are analytic at any time.

### Receding horizon (each policy step, 0.1 s)

1. observe; 2. actor → trajectory over 1.0 s; 3. execute its first 0.1 s (5 samples; the motion is exactly the
generated samples, constant velocity per 0.02 s interval, no jumps); 4. collision checks on the executed part at
4 interpolated points per interval, success and bounds checks per sample, the episode ends at the first event;
5. reward; 6. replan from the new state. Optional tracking error (`track_pos_noise`, `track_yaw_noise`) is
added to the state after execution (off in training).

### Observation (EE frame)

velocity (3, normalised), goal position (2) and distance (1), goal yaw error as sin/cos (2), object position (2),
32 EE-centred sectors over 360° (range 1.0 m, obstacles only; nearest distance/range and a hit mask, 64),
the unexecuted part of the previous trajectory at +0.1…0.9 s (9 × (x, y, θ)), the previous action, and with
`sensor='base'` the shoulder position and base yaw in the EE frame (4) and the 16 base sectors, and with
`camera` the object's box (3).
Not observed: obstacle shapes, hidden regions, collision flags. The absolute EE pose enters only through
these relative quantities.

Obstacle sensor (`sensor`):
- `'base'` (use this; the robot's EE carries no LiDAR). Placement from `src/urdf_zentai`: a mobile base
  follows the EE as a unicycle (`base_*`): the shoulder (Arm_Base_Link, 0.22 m behind the base origin) keeps
  0.5 m from the EE (the arm reaches 0.04–0.77 m horizontally; reachable counted as 0.32–0.75 m, in front of
  the chassis), 0.6 m/s, 1.5 rad/s, acceleration limits, proportional control on distance and bearing.
  The Livox MID-360 sits on the chassis front (x 0.090 m, height 0.511 m) pitched 45°: its −7…52° band covers
  the front down to the floor, while behind it sees only upwards and the chassis (up to 0.77 m) blocks it.
  In the plane: 180 rays over the front 240°, 0.1–4 m, cast from the mount point, so obstacles hidden behind
  others are not seen. The hit points are moved into the EE frame (shoulder-EE pose from the arm kinematics)
  and the nearest one per sector is observed, with the shoulder position and base yaw in the EE frame (4).
  The base starts facing the goal (±0.5 rad) and clear of obstacles. It avoids obstacles with its own LiDAR
  (user decision 2026-12-24, `base_avoid`), once per policy step (the 10 Hz scan): it heads for the free
  direction nearest to the EE (no scan point in a corridor of its width + 0.05 m over 1.2 m), brakes to stop
  short of points in front, limits its yaw rate so the body's swing does not reach points alongside it, and
  uses the current scan plus the last 8 scans kept in the world frame (odometry); forward only (no rear view).
  The EE trajectory has to keep the whole body feasible (user decision 2026-12-24, `base_terminate`): the
  episode ends with r_collision when the base footprint touches an obstacle (`base_collision`) or the EE leaves
  0.32–0.75 m from the shoulder (`out_of_reach`). The policy also observes, per 16 base sectors (from the
  footprint centre), the distance from the footprint to the nearest point of the current scan + short-term map
  (`base_obs_sectors`, up to 1 m); `base_collision` (episodes where the footprint,
  x −0.552…0.098 m and y ±0.341 m from the base origin, overlapped an obstacle), `reach_out_rate` and
  `base_stuck_rate` (steps with no free direction) are reported. Ray casting is compiled on CUDA (~2e-6 m from eager).
- `camera` (off by default): the wrist camera (Logitech C270 on Gripper_Base_Link, looking along the approach
  axis, RGB only) gives the target object's bounding box, for when the known object position is noisy
  (`object_noise`: per-episode offset of that position). Observed (3): visible, box centre
  tan(bearing)/tan(fov/2) and width object_size/distance/tan(fov/2), zero when not visible. Visible: in front,
  centre within the 48.8° horizontal field, within 1.5 m, no obstacle on the line of sight. `camera_noise` adds
  noise to centre and width. The camera does not observe obstacles.
- `'ee'` (default, only so that earlier runs reproduce): virtual rays cast from the EE origin. Not available
  on the robot. All runs up to `runs/long_*` used it.

### Reward

progress w·(D_prev − D) with D = distance + 0.2·|yaw error| (yaw from stage 2), +10 on success
(position ≤ 0.05 m, yaw ≤ 0.15 rad from stage 2; reaching the goal while moving counts),
−10 on collision (ends the episode), −0.01 per step. `aux_prediction` adds
−(fraction of predicted samples after the executed part that collide) − (mean reference deviation).
The predicted end point is never treated as reached. Leaving |x|, |y| ≤ 3.5 m ends the episode.
Truncation at 10 s bootstraps from the value.

Real-robot availability: progress and success need the goal pose relative to the EE (from the robot's
localisation and arm kinematics) — available; collision uses true geometry (simulation only, as a safety
judgement), its real counterpart would be contact detection; the auxiliary collision term uses true
geometry on predicted poses and has no real counterpart.

### Whole-body interface

`trajectory.interface(cfg, out, pose, vel, t0)` returns `time [K+1]`, `position [N, K+1, 2]`,
`orientation [N, K+1]` (planar yaw, rad, unwrapped along the trajectory), `linear_velocity`,
`angular_velocity`, `linear_acceleration`, `angular_acceleration`; world frame, m, s, rad. Velocity and
acceleration k are the constant values of the interval (k−1, k].

## Speed

The environment, rollout buffer and PPO update run on the GPU without per-environment Python loops.
The feasibility filter (a 50-step recurrence) is compiled with `torch.compile` (`compile_filter`, ~1 min
compile per process; results differ from eager by float rounding only, ≤ 1e-5 m, tested). Collision checks
use a bounding-circle broad phase before SAT (same result as the dense test, tested). See the measured
times in the research record.
