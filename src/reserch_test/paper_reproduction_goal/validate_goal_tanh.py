"""Fixture for the smooth forward command (TASK_MODE = LAYOUT_MODE + '_TANH')."""


def validate_tanh(device):
    env = make_batch(1, device, TASK_MODE, SEED)
    ref = make_batch(1, device, LAYOUT_MODE, SEED)
    assert env.task_tanh and env.task_forward and env.task_layout and not ref.task_tanh and env.mode == TASK_MODE
    assert env.observation_space.shape == ref.observation_space.shape
    assert env.action_space.shape == ref.action_space.shape
    result = dict(device=device, mode=TASK_MODE)

    # Command: (tanh(a0)+1)/2 of the raw (unclamped) a0; turning from the clamped a1 as before.
    raw = env.tensor([-math.inf, -15., -3., -2.75, -1-1e-6, -1., -1+1e-6, 0., 1., 3., 15., math.inf])
    a = torch.zeros((len(raw), *env.action_space.shape), dtype=torch.float64, device=device)
    a[:, 1] = torch.linspace(-1, 1, len(raw), dtype=torch.float64, device=device)
    clamped = a.clone(); clamped[:, 0] = raw.clamp(-1., 1.)
    a[:, 0] = raw
    cmd = env.drive_command(clamped, a)
    v = cmd[:, 0]
    assert float(v[0]) == 0. and float(v[-1]) == 1. and float(v[7]) == .5, v
    assert bool(((v >= 0) & (v <= 1)).all()) and bool((v[1:-1] > 0).all()) and bool((v[1:-1] < 1).all())
    assert bool((v[2:-2].diff() > 0).all()), v  # strictly increasing, no flat part at the old stop boundary
    assert torch.equal(cmd[:, 1], clamped[:, 1])
    assert torch.equal(ref.drive_command(clamped, a), torch.stack(((clamped[:, 0]+1)*.5, clamped[:, 1]), -1))
    result['speed_at_raw'] = {f'{float(r):g}': float(s) for r, s in zip(raw, v)}
    # float64 tanh is exactly +-1 beyond |a0| ~ 19 (far outside the policy's range, about -3 while carrying).
    far = env.drive_command(clamped[:2], env.tensor([[-50.]+[0.]*(a.shape[1]-1), [50.]+[0.]*(a.shape[1]-1)]))[:, 0]
    result['speed_at_raw_pm50'] = far.tolist()

    # Same rules as the layout mode given a0' = tanh(a0) (then (a0'+1)/2 is the same command): physics, layout,
    # termination, reward (action-size penalties set to 0 in both; they act on the clamped action) and the
    # observation except the previous-action entry of a0.
    lanes, steps = 8, 40
    f, g = make_batch(lanes, device, TASK_MODE, SEED), make_batch(lanes, device, LAYOUT_MODE, SEED)
    for e in (f, g):
        e.reward_weights = dict(e.reward_weights, action_penalty=0., action_rate_penalty=0.)
    gen = torch.Generator(device=device).manual_seed(5)
    columns = set()
    outside = 0
    for step in range(steps):
        act = torch.rand((lanes, *f.action_space.shape), generator=gen, device=device, dtype=torch.float64)*6-3
        mapped = act.clone(); mapped[:, 0] = act[:, 0].tanh()
        outside += int((act[:, 0].abs() > 1).sum())
        of, rf, tf, uf, _, inf = f.step(act)
        og, rg, tg, ug, _, ing = g.step(mapped)
        for name in ('pose', 'velocity', 'wheels'):
            assert torch.equal(getattr(f.drive, name), getattr(g.drive, name)), (step, name)
        assert torch.equal(f.object_pose, g.object_pose) and torch.equal(f.grasped, g.grasped), step
        assert torch.equal(f.goal_center, g.goal_center) and torch.equal(f.layout_transform, g.layout_transform), step
        assert torch.equal(rf, rg) and torch.equal(tf, tg) and torch.equal(uf, ug), step
        assert torch.equal(inf['reason'], ing['reason']), step
        diff = (of != og).any(0).nonzero().flatten().tolist()
        for j in diff:
            m = of[:, j] != og[:, j]
            assert torch.equal(of[m, j], act[m, 0].clamp(-1, 1).float()) and torch.equal(og[m, j], mapped[m, 0].float()), (step, j)
        columns.update(diff)
    assert len(columns) == 1 and outside > 0, (columns, outside)
    result['mapped_steps_compared'] = steps
    result['raw_a0_outside_unit'] = outside

    # No dead zone: from rest, a0 far below the old stop boundary still moves forward a little, more for a larger
    # a0; random driving never reverses.
    speeds = []
    for a0 in (-3., -2.75, -1.):
        e = make_batch(lanes, device, TASK_MODE, SEED)
        act = torch.zeros((lanes, *e.action_space.shape), dtype=torch.float64, device=device)
        act[:, 0] = a0
        for _ in range(5):
            e.step(act)
        alive = e.reason == 0
        assert bool(alive.any()) and bool((e.drive.velocity[alive, 0] > 0).all()), a0
        speeds.append(float(e.drive.velocity[alive, 0].min()))
    assert speeds[0] < speeds[1] < speeds[2], speeds
    e = make_batch(lanes, device, TASK_MODE, SEED)
    gen = torch.Generator(device=device).manual_seed(7)
    lowest = math.inf
    for step in range(200):
        act = torch.rand((lanes, *e.action_space.shape), generator=gen, device=device, dtype=torch.float64)*10-5
        e.step(act)
        lowest = min(lowest, float(e.drive.velocity[:, 0].min()))
    assert lowest >= 0., lowest
    result['speed_from_rest_after_5_steps'] = speeds
    result['lowest_linear_velocity'] = lowest

    for bad in (GOAL_MODE+'_TANH', RUNAWAY_MODE+'_TANH'):
        try:
            make_batch(1, device, bad, SEED)
        except ValueError:
            continue
        raise AssertionError(f'{bad} accepted')
    return result
