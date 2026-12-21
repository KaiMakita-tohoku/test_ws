"""Stop penalty before the grasp (TASK_MODE suffix _NOSTOP on a forward-only goal mode).

The forward-only goal policies of A, B and C fail mostly by stopping before the grasp until the time limit
(2026-12-21, knowledge/tasks/paper_reproduction_retreat.md): a stopped timeout returned about +3, a body
collision about -6. Each step in which the object is not held and |base linear speed| < STOP_SPEED (m/s, the
threshold of stopped_seconds) pays -STOP_PENALTY * dt (STOP_PENALTY per second). Bound: STOP_PENALTY times
the episode duration must not exceed unsafe_penalty, so ending the episode by a collision never costs less
than staying stopped to the time limit.
"""


def check_stop(env):
    rate, speed = env.stop_penalty_rate, env.stop_speed
    if not (math.isfinite(rate) and rate >= 0):
        raise ValueError(f'STOP_PENALTY must be finite and >= 0, got {rate}')
    if not (math.isfinite(speed) and speed > 0):
        raise ValueError(f'STOP_SPEED must be finite and > 0, got {speed}')
    worst = rate*env.c.duration
    if worst > env.reward_weights['unsafe_penalty']:
        raise ValueError(f'STOP_PENALTY x duration ({worst}) exceeds unsafe_penalty '
                         f'({env.reward_weights["unsafe_penalty"]}): a collision would cost less than stopping')


def init_stop(env):
    env.stop_penalty_rate = float(globals().get('STOP_PENALTY', .2))
    env.stop_speed = float(globals().get('STOP_SPEED', .05))
    check_stop(env)


def stop_penalty(env):
    stopped = ~env.grasped & (env.drive.velocity[:, 0].abs() < env.stop_speed)
    return env.stop_penalty_rate*env.c.dt*stopped.to(env.drive.velocity.dtype)
