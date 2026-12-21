"""Fixture for the stop penalty (TASK_MODE = FORWARD_MODE + '_NOSTOP')."""


def validate_nostop(device):
    env = make_batch(1, device, TASK_MODE, SEED)
    ref = make_batch(1, device, FORWARD_MODE, SEED)
    assert env.task_nostop and env.task_forward and env.task_goal and not ref.task_nostop and env.mode == TASK_MODE
    assert env.observation_space.shape == ref.observation_space.shape
    rate, speed, dt = env.stop_penalty_rate, env.stop_speed, env.c.dt
    result = dict(device=device, mode=TASK_MODE, stop_penalty=rate, stop_speed=speed,
                  worst_episode_penalty=rate*env.c.duration, unsafe_penalty=env.reward_weights['unsafe_penalty'])

    # Same physics, termination and observation as the forward-only goal mode; reward lower by exactly the
    # penalty on the lanes that are not holding and slower than STOP_SPEED after the step.
    lanes, steps = 8, 40
    a, b = make_batch(lanes, device, TASK_MODE, SEED), make_batch(lanes, device, FORWARD_MODE, SEED)
    gen = torch.Generator(device=device).manual_seed(11)
    penalised = free = reset = 0
    for step in range(steps):
        act = torch.rand((lanes, *a.action_space.shape), generator=gen, device=device, dtype=torch.float64)*2-1
        act[:3, 0] = -1.  # three lanes stay stopped
        oa, ra, ta, ua, _, ia = a.step(act)
        ob, rb, tb, ub, _, ib = b.step(act)
        assert torch.equal(oa, ob) and torch.equal(ta, tb) and torch.equal(ua, ub), step
        assert torch.equal(ia['reason'], ib['reason']) and torch.equal(a.drive.pose, b.drive.pose), step
        # Lanes that ended in this step are already reset, so their state after the step is not the one the
        # penalty saw: there the difference must be 0 or exactly one penalty.
        ended = ta | ua
        stopped = ~a.grasped & (a.drive.velocity[:, 0].abs() < speed)
        diff = rb.double()-ra.double()
        live = ~ended
        torch.testing.assert_close(diff[live], rate*dt*stopped[live].double(), rtol=0, atol=1e-6)
        assert bool(((diff[ended].abs() < 1e-6) | ((diff[ended]-rate*dt).abs() < 1e-6)).all()), step
        penalised += int((stopped & live).sum()); free += int((~stopped & live).sum()); reset += int(ended.sum())
    assert penalised > 0 and free > 0
    result.update(steps_compared=steps, penalised_lane_steps=penalised, free_lane_steps=free, ended_lane_steps=reset)

    # Speed bound on both sides (and the sign), held lanes free.
    f = make_batch(6, device, TASK_MODE, SEED)
    f.drive.velocity = f.drive.velocity.clone()
    f.drive.velocity[:, 0] = f.tensor([speed-1e-9, speed+1e-9, -(speed-1e-9), 0., 0., speed-1e-9])
    f.grasped = f.grasped.clone(); f.grasped[:] = False; f.grasped[4:] = True
    got = stop_penalty(f).tolist()
    want = [rate*dt, 0., rate*dt, rate*dt, 0., 0.]
    assert all(abs(x-y) < 1e-15 for x, y in zip(got, want)), (got, want)
    result['bound_cases'] = got

    # Settings: the collision bound on both sides, invalid values refused, suffix only on _GOAL_FORWARD.
    saved = {k: globals().get(k) for k in ('STOP_PENALTY', 'STOP_SPEED')}
    limit = env.reward_weights['unsafe_penalty']/env.c.duration
    try:
        for value, ok in ((limit, True), (limit*(1+1e-9), False), (0., True), (-1e-9, False), (math.nan, False)):
            globals()['STOP_PENALTY'] = value; globals()['STOP_SPEED'] = speed
            try:
                make_batch(1, device, TASK_MODE, SEED); accepted = True
            except ValueError:
                accepted = False
            assert accepted == ok, (value, accepted)
        for value in (0., -.1, math.inf):
            globals()['STOP_PENALTY'] = rate; globals()['STOP_SPEED'] = value
            try:
                make_batch(1, device, TASK_MODE, SEED)
            except ValueError:
                continue
            raise AssertionError(f'STOP_SPEED {value} accepted')
    finally:
        for k, v in saved.items():
            if v is None: globals().pop(k, None)
            else: globals()[k] = v
    # A smaller unsafe_penalty through the weights is refused too.
    try:
        env.set_reward_weights({'unsafe_penalty': rate*env.c.duration*.5})
    except ValueError:
        pass
    else:
        raise AssertionError('unsafe_penalty below the stop bound accepted')
    for bad in (GOAL_MODE+'_NOSTOP', RUNAWAY_MODE+'_NOSTOP'):
        try:
            make_batch(1, device, bad, SEED)
        except ValueError:
            continue
        raise AssertionError(f'{bad} accepted')
    result['limit_per_second'] = limit
    return result
