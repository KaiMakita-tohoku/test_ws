"""Fixture for the forward-only goal version of A (TASK_MODE = GOAL_MODE + '_FORWARD')."""


def validate_forward(device):
    env = make_batch(1, device, TASK_MODE, SEED)
    ref = make_batch(1, device, GOAL_MODE, SEED)
    assert env.task_forward and env.task_goal and not ref.task_forward and env.mode == TASK_MODE
    assert env.observation_space.shape == ref.observation_space.shape
    assert env.action_space.shape == ref.action_space.shape
    result = dict(device=device, mode=TASK_MODE, observation=env.observation_space.shape[0])

    # Linear command: a0=-1 stops, +1 is the maximum; both sides of the stop boundary; turning unchanged.
    a = torch.zeros((5, *env.action_space.shape), dtype=torch.float64, device=device)
    a[:, 0] = env.tensor([-1., -1+1e-9, 0., 1., -1.])
    a[:, 1] = env.tensor([.3, -.7, 1., -1., 0.])
    cmd = env.drive_command(a)
    assert float(cmd[0, 0]) == 0. and 0. < float(cmd[1, 0]) <= 1e-9 and float(cmd[2, 0]) == .5 and float(cmd[3, 0]) == 1.
    assert torch.equal(cmd[:, 1], a[:, 1]) and torch.equal(ref.drive_command(a), a[:, :2])

    # Same rules as the goal version when it is given the mapped command a0'=(a0+1)/2: physics, termination,
    # reward (action-size penalties set to 0 in both, they act on the raw action) and the observation except the
    # previous-action entry of a0.
    lanes, steps = 8, 40
    f, g = make_batch(lanes, device, TASK_MODE, SEED), make_batch(lanes, device, GOAL_MODE, SEED)
    for e in (f, g):
        e.reward_weights = dict(e.reward_weights, action_penalty=0., action_rate_penalty=0.)
    gen = torch.Generator(device=device).manual_seed(5)
    columns = set()
    for step in range(steps):
        act = torch.rand((lanes, *f.action_space.shape), generator=gen, device=device, dtype=torch.float64)*2-1
        mapped = act.clone(); mapped[:, 0] = (act[:, 0]+1)*.5
        of, rf, tf, uf, _, inf = f.step(act)
        og, rg, tg, ug, _, ing = g.step(mapped)
        for name in ('pose', 'velocity', 'wheels'):
            assert torch.equal(getattr(f.drive, name), getattr(g.drive, name)), (step, name)
        assert torch.equal(f.object_pose, g.object_pose) and torch.equal(f.grasped, g.grasped), step
        assert torch.equal(rf, rg) and torch.equal(tf, tg) and torch.equal(uf, ug), step
        assert torch.equal(inf['reason'], ing['reason']), step
        diff = (of != og).any(0).nonzero().flatten().tolist()
        for j in diff:  # lanes reset at this step hold the reset value in both
            m = of[:, j] != og[:, j]
            assert torch.equal(of[m, j], act[m, 0].float()) and torch.equal(og[m, j], mapped[m, 0].float()), (step, j)
        columns.update(diff)
    assert len(columns) == 1, columns
    result['mapped_steps_compared'] = steps
    result['previous_action_column'] = sorted(columns)

    # Never reverses: from rest with a0 at or below -1 the base stays at rest; random driving keeps v >= 0.
    for a0 in (-1., -1-1e-6, -1.5):
        e = make_batch(lanes, device, TASK_MODE, SEED)
        act = torch.zeros((lanes, *e.action_space.shape), dtype=torch.float64, device=device)
        act[:, 0] = a0; act[:, 1] = torch.linspace(-1, 1, lanes, dtype=torch.float64, device=device)
        for _ in range(5):
            e.step(act)
        assert bool((e.drive.velocity[:, 0] == 0).all()), a0
    e = make_batch(lanes, device, TASK_MODE, SEED)
    act[:, 0] = -1+1e-6
    e.step(act)
    assert bool((e.drive.velocity[:, 0] > 0).all())
    r = make_batch(lanes, device, GOAL_MODE, SEED)
    act[:, 0] = -.5
    for _ in range(3):
        r.step(act)
    assert bool((r.drive.velocity[:, 0] < 0).all())  # the goal version itself reverses
    e = make_batch(lanes, device, TASK_MODE, SEED)
    gen = torch.Generator(device=device).manual_seed(7)
    lowest = math.inf
    for step in range(200):
        act = torch.rand((lanes, *e.action_space.shape), generator=gen, device=device, dtype=torch.float64)*2.4-1.2
        act[step % lanes, 0] = -1.3
        e.step(act)
        lowest = min(lowest, float(e.drive.velocity[:, 0].min()))
    assert lowest >= 0., lowest
    result['random_steps'] = 200
    result['lowest_linear_velocity'] = lowest

    for bad in (RUNAWAY_MODE+'_FORWARD', LEGACY_MODE+'_FORWARD'):
        try:
            make_batch(1, device, bad, SEED)
        except ValueError:
            continue
        raise AssertionError(f'{bad} accepted')
    return result
