"""Fixture for the random layout (TASK_MODE = FORWARD_MODE + '_LAYOUT')."""


def _moved_scene(env, lane, device):
    """Forward-only env with the tables, object, destination and goal really moved by the lane's T, and the
    base at T(start). Returns (ref, transform)."""
    from dataclasses import replace
    d = env.layout_transform[lane]
    table = env.layout_table
    turn = float(d[2])

    def move(xy):
        xy = torch.as_tensor(xy, dtype=torch.float64, device=device)
        return table[:2]+d[:2]+rotate(d[2]+torch.zeros_like(xy[..., 0]), xy-table[:2])

    c = env.c
    obj = env.initial_object[lane]
    cfg2 = replace(c, table_pose=tuple(float(v) for v in (*move(c.table_pose[:2]), c.table_pose[2]+turn)),
                   object_xy=tuple(float(v) for v in move(obj[:2])), object_yaw=float(obj[2])+turn,
                   destination_table_pose=tuple(float(v) for v in (*move(c.destination_table_pose[:2]),
                                                                   c.destination_table_pose[2]+turn)))
    geometry = dict(GEOMETRY, tables=[move(t).tolist() for t in GEOMETRY['tables']])
    ref = BatchedPaperAB(1, device, cfg2, ArmKinematics(ARM_MODEL_DATA).to(device), geometry, FORWARD_MODE, SEED)
    ref.goal_center = move(env.goal_center[lane])
    return ref, move


def validate_layout(device):
    env = make_batch(1, device, TASK_MODE, SEED)
    ref = make_batch(1, device, FORWARD_MODE, SEED)
    assert env.task_layout and env.task_forward and env.task_goal and not getattr(ref, 'task_layout', False)
    assert env.mode == TASK_MODE and env.observation_space.shape == ref.observation_space.shape
    assert float(env.curriculum) == 1. and float(ref.curriculum) == .1
    result = dict(device=device, mode=TASK_MODE, table_shift=env.layout_shift, table_yaw=env.layout_turn,
                  object_shift=env.layout_slide, goal_distance=(env.layout_near, env.layout_far),
                  goal_margin=env.layout_goal_margin)

    # Distribution on many lanes: bounds reached on both sides, never exceeded.
    n = 4096
    e = make_batch(n, device, TASK_MODE, SEED)
    e.reset(seed=5)
    T = e.layout_transform
    for k, bound in ((0, e.layout_shift), (1, e.layout_shift), (2, e.layout_turn)):
        assert float(T[:, k].abs().max()) <= bound+1e-12, k
        assert float(T[:, k].max()) > .97*bound and float(T[:, k].min()) < -.97*bound, k
    table = e.layout_table
    local = rotate(-table[2]+torch.zeros(n, dtype=torch.float64, device=device), e.initial_object[:, :2]-table[:2])
    slide = local[:, 0]-e.layout_object_local[0]
    assert float(slide.abs().max()) <= e.layout_slide+1e-12
    assert float(slide.max()) > .97*e.layout_slide and float(slide.min()) < -.97*e.layout_slide
    assert float((local[:, 1]-e.layout_object_local[1]).abs().max()) < 1e-12
    assert bool((e.initial_object[:, 2] == e.c.object_yaw).all())
    assert torch.equal(e.object_pose, e.initial_object)
    goal = e.goal_center-table[:2]
    r = goal.norm(dim=-1)
    ok = e.layout_goal_fallback == 0
    assert bool((r[ok] >= e.layout_near-1e-12).all() and (r[ok] <= e.layout_far+1e-12).all())
    gap = point_table_distance(e.goal_center, e.drive.tables)
    assert bool((gap[ok] >= e.layout_goal_margin).all())
    quadrant = (goal[:, 0] > 0).long()*2+(goal[:, 1] > 0).long()
    assert len(set(quadrant[ok].tolist())) == 4
    # Start: T(start) lies in the widest world range (centre (-1, -1), +-0.5 m, +-pi/2) on the lanes that reset.
    started = e.reason != 9
    xy = table[:2]+T[:, :2]+rotate(T[:, 2], e.drive.pose[:, :2]-table[:2])
    yaw = e.drive.pose[:, 2]+T[:, 2]
    assert bool(((xy[started]+1.).abs() <= .5+1e-9).all() and (yaw[started].abs() <= math.pi/2+1e-9).all())
    result.update(lanes=n, reset_infeasible=int((~started).sum()), goal_fallback=int((~ok).sum()),
                  goal_distance_min=float(r[ok].min()), goal_distance_max=float(r[ok].max()),
                  goal_gap_min=float(gap[ok].min()))

    # A partial reset changes only the masked lanes' layout.
    before = (e.layout_transform.clone(), e.initial_object.clone(), e.goal_center.clone())
    mask = torch.zeros(n, dtype=torch.bool, device=device)
    mask[::3] = True
    e.reset(mask)
    after = (e.layout_transform, e.initial_object, e.goal_center)
    for x, y in zip(before, after):
        assert torch.equal(x[~mask], y[~mask])
        assert bool((x[mask] != y[mask]).any(-1).all())

    # Same episode in the really moved scene: the observation, reward and outcome match (relative quantities only).
    compared = edges = 0
    ended = {}
    gen = torch.Generator(device=device).manual_seed(3)
    for seed in range(6):
        env = make_batch(1, device, TASK_MODE, SEED)
        env.reset(seed=100+seed)
        if int(env.reason[0]) == 9:
            continue
        moved, move = _moved_scene(env, 0, device)
        mask = torch.ones(1, dtype=torch.bool, device=device)
        d = env.layout_transform[0]
        moved.drive.reset(torch.cat((move(env.drive.pose[:, :2]), env.drive.pose[:, 2:]+d[2]), -1), mask)
        for name, value in vars(env.arm).items():
            if isinstance(value, torch.Tensor):
                setattr(moved.arm, name, value.clone())
        moved.object_pose = torch.cat((move(env.object_pose[:, :2]), env.object_pose[:, 2:]+d[2]), -1)
        moved.reset_task(mask)
        moved.reason = env.reason.clone()  # its own construction reset may have been infeasible in the moved scene
        torch.testing.assert_close(moved.observe(), env.observe(), rtol=0, atol=1e-5)
        for step in range(80):
            act = torch.rand((1, *env.action_space.shape), generator=gen, device=device, dtype=torch.float64)*2-1
            oa, ra, ta, ua, _, ia = env.step(act)
            ob, rb, tb, ub, _, ib = moved.step(act)
            # The workspace edge moves with the tables here but not in the moved scene: stop at either edge.
            if 'out_of_bounds' in (env.REASONS[int(ia['reason'][0])], moved.REASONS[int(ib['reason'][0])]):
                edges += 1
                break
            assert int(ia['reason'][0]) == int(ib['reason'][0]), (seed, step)
            assert bool(ta[0]) == bool(tb[0]) and bool(ua[0]) == bool(ub[0]), (seed, step)
            if bool(ta[0] | ua[0]):
                ended[env.REASONS[int(ia['reason'][0])]] = ended.get(env.REASONS[int(ia['reason'][0])], 0)+1
                break
            torch.testing.assert_close(ob, oa, rtol=0, atol=1e-5)
            torch.testing.assert_close(rb, ra, rtol=0, atol=1e-5)
            compared += 1
    assert compared >= 100, compared
    result.update(moved_scene_steps=compared, moved_scene_endings=ended, moved_scene_workspace_edge=edges)

    # Settings outside the limits are refused.
    for name, value in (('LAYOUT_OBJECT_SHIFT', .5), ('LAYOUT_TABLE_SHIFT', -.1), ('LAYOUT_TABLE_YAW', 4.),
                        ('LAYOUT_GOAL_DISTANCE', (.2, 2.5)), ('LAYOUT_GOAL_DISTANCE', (2.5, 1.5))):
        saved = globals().get(name)
        globals()[name] = value
        try:
            make_batch(1, device, TASK_MODE, SEED)
        except ValueError:
            pass
        else:
            raise AssertionError((name, value))
        finally:
            globals()[name] = saved
    for mode in (GOAL_MODE+'_LAYOUT', RUNAWAY_MODE+'_LAYOUT'):
        try:
            make_batch(1, device, mode, SEED)
        except ValueError:
            pass
        else:
            raise AssertionError(mode)
    return result
