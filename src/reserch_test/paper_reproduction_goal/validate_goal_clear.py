"""Fixture for the start and goal clearance (TASK_MODE = TANH_MODE + '_CLEAR')."""


def validate_clear(device):
    env = make_batch(1, device, TASK_MODE, SEED)
    ref = make_batch(1, device, TANH_MODE, SEED)
    assert env.task_clear and env.task_tanh and env.task_layout and not ref.task_clear and env.mode == TASK_MODE
    assert env.observation_space.shape == ref.observation_space.shape and env.action_space.shape == ref.action_space.shape
    gap = env.layout_start_clearance
    result = dict(device=device, mode=TASK_MODE, start_clearance=gap)

    # Every start is at least LAYOUT_START_CLEARANCE from every table; no fallback; the rest of the layout as before.
    n = 4096
    e = make_batch(n, device, TASK_MODE, SEED)
    r = make_batch(n, device, TANH_MODE, SEED)
    clear_starts, ref_starts = [], []
    for seed in (11, 12):
        e.reset(seed=seed); r.reset(seed=seed)
        assert torch.equal(e.start_fallback.bool(), e.reason == 9) and int(e.start_fallback.sum()) == 0
        c = start_clearance(e, e.drive.pose)[e.start_fallback == 0]
        assert bool((c >= gap).all()), float(c.min())
        # Same generator draws: the table and object layout is the same as the tanh mode's (the goal rule differs).
        for name in ('layout_transform', 'initial_object'):
            assert torch.equal(getattr(e, name), getattr(r, name)), name
        clear_starts.append(c); ref_starts.append(start_clearance(r, r.drive.pose))
    c, cr = torch.cat(clear_starts), torch.cat(ref_starts)
    result['lanes'] = len(c)
    # Goal region: centre at least (footprint radius + LAYOUT_GOAL_CLEARANCE) from every table and from the workspace edge.
    m = env.layout_goal_margin
    assert abs(m-(float(env.drive.footprints.norm(dim=-1).max())+env.layout_goal_clearance)) < 1e-12
    e.reset(seed=13); r.reset(seed=13)
    gd = point_table_distance(e.goal_center, e.drive.tables)
    assert bool((gd >= m).all()) and int(e.layout_goal_fallback.sum()) == 0, (float(gd.min()), int(e.layout_goal_fallback.sum()))
    xmin, xmax, ymin, ymax = e.c.workspace
    g = e.goal_center
    assert bool(((g[:, 0] > xmin+m) & (g[:, 0] < xmax-m) & (g[:, 1] > ymin+m) & (g[:, 1] < ymax-m)).all())
    rel = g-e.layout_table[:2]
    dist = rel.norm(dim=-1)
    assert bool((dist >= e.layout_near-1e-12).all() and (dist <= e.layout_far+1e-12).all())
    assert bool((rel[:, 0] > 0).any() and (rel[:, 0] < 0).any() and (rel[:, 1] > 0).any() and (rel[:, 1] < 0).any())
    result['goal_margin'] = m
    result['goal_table_distance_min'] = float(gd.min())
    assert float(gd.min()) < m+.05, float(gd.min())  # the bound is reached: candidates near the margin are kept
    # The layout mode's margin (RUNAWAY_CLEARANCE) admits goals that this mode rejects.
    assert bool((point_table_distance(r.goal_center, r.drive.tables) < m).any())
    result['goal_fallback'] = int(e.layout_goal_fallback.sum())
    result['min_start_clearance'] = float(c.min())
    result['tanh_mode_fraction_below'] = float((cr < gap).double().mean())
    result['start_clearance_quantiles_5_50_95'] = [float(x) for x in torch.quantile(c, c.new_tensor([.05, .5, .95]))]
    # The start still covers all sides of the table (base position relative to the table centre, table frame).
    rel = e.drive.pose[:, :2]-e.layout_table[:2]
    assert bool((rel[:, 0] > 0).any() and (rel[:, 0] < 0).any() and (rel[:, 1] > 0).any() and (rel[:, 1] < 0).any())

    # Selection rule: the first proposal valid under the old rules and the clearance. Both sides of the boundary:
    # a threshold just above a lane's clearance rejects that pose, just below keeps it.
    e1 = make_batch(4, device, TASK_MODE, SEED)
    e1.reset(seed=3)
    pose = e1.drive.pose.clone()
    c1 = start_clearance(e1, pose)
    assert bool((start_clearance(e1, pose[:, None])[:, 0] == c1).all())
    for k in range(4):
        e1.layout_start_clearance = float(c1[k])
        assert bool(start_clearance(e1, pose[k:k+1]) >= e1.layout_start_clearance)
        e1.layout_start_clearance = math.nextafter(float(c1[k]), math.inf)
        assert not bool(start_clearance(e1, pose[k:k+1]) >= e1.layout_start_clearance)
    # Start clearance 0 and goal clearance RUNAWAY_CLEARANCE give the tanh mode's starts and goals exactly.
    z = make_batch(64, device, TASK_MODE, SEED); t = make_batch(64, device, TANH_MODE, SEED)
    z.layout_start_clearance = 0.
    z.layout_goal_margin = t.layout_goal_margin
    z.c = dataclasses.replace(z.c, workspace=t.c.workspace); z.drive.cfg = dataclasses.replace(z.drive.cfg, workspace=t.c.workspace)
    for seed in (5, 6):
        z.reset(seed=seed); t.reset(seed=seed)
        assert torch.equal(z.drive.pose, t.drive.pose) and torch.equal(z.arm.full, t.arm.full)
        assert torch.equal(z.goal_center, t.goal_center) and torch.equal(z.layout_goal_fallback, t.layout_goal_fallback)
    result['relaxed_equals_tanh_mode'] = True
    # One-pass geometry: start_geometry gives exactly the reset's collision test and start_clearance, on poses
    # around both tables (overlapping, touching-close and far), at random and in the proposals of a reset.
    g = torch.Generator(device=device).manual_seed(77)
    u = torch.rand((2048, 64, 3), generator=g, device=device, dtype=torch.float64)
    lo, hi = e.drive.tables.reshape(-1, 2).amin(0)-1.5, e.drive.tables.reshape(-1, 2).amax(0)+1.5
    poses = torch.cat((lo+(hi-lo)*u[..., :2], (u[..., 2:]*2-1)*math.pi), -1)
    parts = rotate(poses[..., None, None, 2], e.drive.footprints)+poses[..., None, None, :2]
    hit, gap1 = start_geometry(e, parts)
    old_hit = polygons_overlap(parts.unsqueeze(-3), e.drive.tables).any(dim=(-1, -2))
    assert torch.equal(hit, old_hit) and torch.equal(gap1, start_clearance(e, poses))
    assert bool(hit.any()) and bool((~hit).any()) and bool(((gap1 > 0) & (gap1 < .01)).any())
    assert bool((gap1[hit] == 0).all())  # an overlap has clearance 0, so a clearance >= 0.5 m has no collision
    result['geometry_poses'] = poses.shape[0]*poses.shape[1]
    result['geometry_collisions'] = int(hit.sum())

    # More proposals: 256 per reset in this mode (P(no valid) about 1.2e-10 over the layout distribution; 64 failed in
    # about 1 reset in 40000 and stopped the first AFLTC run); a fallback is still counted and marked infeasible
    # (reason 9) as before, and none may occur here.
    fb = 0
    for seed in range(100, 110):
        e.reset(seed=seed)
        fb += int(e.start_fallback.sum())
        assert torch.equal(e.start_fallback.bool(), e.reason == 9)
        ok = e.start_fallback == 0
        assert bool((start_clearance(e, e.drive.pose[ok]) >= gap).all())
    assert fb == 0, fb
    resets = 10*n
    if torch.device(device).type == 'cuda':
        # About one million resets (the failed run had about 18000): includes the corner layouts that failed with 64.
        big = make_batch(1 << 12, device, TASK_MODE, SEED)
        for seed in range(7000, 7256):
            big.reset(seed=seed)
            fb += int(big.start_fallback.sum())
            assert torch.equal(big.start_fallback.bool(), big.reason == 9)
        resets += 256 << 12
        corner = ((big.layout_transform[:, :2]+big.layout_shift) < .05*big.layout_shift).all(-1)
        result['corner_layouts_last_reset'] = int(corner.sum())
        assert fb == 0, fb
        del big
    result['fallback_over_resets'] = (fb, resets)

    # Workspace: every side LAYOUT_WORKSPACE_EXPAND outwards; out of bounds at the new edge, not at the old one.
    x = env.layout_workspace_expand
    old, new = ref.c.workspace, env.c.workspace
    assert new == (old[0]-x, old[1]+x, old[2]-x, old[3]+x) and env.drive.cfg.workspace == new and ref.drive.cfg.workspace == old
    e4 = make_batch(4, device, TASK_MODE, SEED)
    e4.reset(seed=1)
    # Both sides of the new edge by 1e-6 m (a commanded stop still moves the base by rounding, checked below).
    xs = (new[1]+1e-6, new[1]-1e-6, old[1]+.01, new[1]-1.)
    e4.drive.pose[:] = e4.drive.pose.new_tensor([(v, 0., 0.) for v in xs])
    start4 = e4.drive.pose.clone()
    stop = torch.zeros((4, e4.action_space.shape[0]), device=device); stop[:, 0] = -50.  # forward speed 0
    _, _, _, _, _, ex4 = e4.step(stop)
    reasons = ex4['reason'].tolist()
    assert reasons[0] == 3 and all(r != 3 for r in reasons[1:]), reasons
    moved = float((e4.drive.pose[1:, :2]-start4[1:, :2]).norm(dim=-1).max())
    assert moved < 1e-7, moved
    result['stop_motion_m'] = moved
    result['workspace'] = list(new)

    # Partial reset: other lanes keep their pose and fallback count.
    e2 = make_batch(16, device, TASK_MODE, SEED)
    before = e2.drive.pose.clone()
    mask = torch.zeros(16, dtype=torch.bool, device=device); mask[::3] = True
    e2.reset(mask)
    assert torch.equal(e2.drive.pose[~mask], before[~mask])
    assert bool((start_clearance(e2, e2.drive.pose)[e2.start_fallback == 0] >= gap).all())

    # Too large a clearance (no proposal can satisfy it): the existing fallback is used and counted.
    e3 = make_batch(8, device, TASK_MODE, SEED)
    e3.layout_start_clearance = 50.
    e3.reset(seed=1)
    assert int(e3.start_fallback.sum()) == 8
    result['fallback_counted'] = True

    for bad in (FORWARD_MODE+'_CLEAR', GOAL_MODE+'_CLEAR'):
        try:
            make_batch(1, device, bad, SEED)
        except ValueError:
            continue
        raise AssertionError(f'{bad} accepted')
    for key, keep in (('LAYOUT_START_CLEARANCE', gap), ('LAYOUT_GOAL_CLEARANCE', env.layout_goal_clearance),
                      ('LAYOUT_WORKSPACE_EXPAND', env.layout_workspace_expand)):
        for value in (-.1, math.nan, math.inf):
            globals()[key] = value
            try:
                make_batch(1, device, TASK_MODE, SEED)
            except ValueError:
                continue
            finally:
                globals()[key] = keep
            raise AssertionError(f'{key}={value} accepted')
    return result
