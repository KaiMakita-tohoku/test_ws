"""Fixture for the goal region (A/B, TASK_MODE ..._GOAL): LiDAR, region success, progress potential."""


def validate_goal(device):
    env = make_batch(1, device, TASK_MODE, SEED)
    ref = make_batch(1, device, RUNAWAY_MODE, SEED)
    assert env.task_goal and env.task_runaway and not getattr(ref, 'task_goal', False)
    for k in ('paper', 'automatic_gripper', 'auto_v2', 'auto_v3', 'auto_v4', 'auto_v5', 'auto_v6', 'task_runaway',
              'runaway_freeze', 'object_push', 'runaway_clearance', 'runaway_progress', 'runaway_bonus', 'REASONS'):
        assert getattr(env, k, None) == getattr(ref, k, None), k
    K = env.lidar_angles.numel()
    old = ref.observation_space.shape[0]
    assert env.observation_space.shape[0] == old+K+2 and env.mode == TASK_MODE
    P, C = env.runaway_progress, env.runaway_clearance
    result = dict(device=device, mode=TASK_MODE, center=env.goal_center.tolist(), radius=env.goal_radius,
                  beams=K, lidar_range=env.lidar_range, observation=env.observation_space.shape[0])

    # Same physics and the old observation in front before the grasp: random actions from the same reset.
    lanes = 8
    a, b = make_batch(lanes, device, TASK_MODE, SEED), make_batch(lanes, device, RUNAWAY_MODE, SEED)
    g = torch.Generator(device=device).manual_seed(3)
    oa, ob = a.observe(), b.observe()
    for step in range(30):
        assert torch.equal(oa[:, :old], ob) and torch.equal(a.drive.pose, b.drive.pose)
        assert oa.shape[1] == old+K+2
        act = torch.rand((lanes, *a.action_space.shape), generator=g, device=device, dtype=torch.float64)*2-1
        oa, ra, ta, ua, _, ia = a.step(act)
        ob, rb, tb, ub, _, ib = b.step(act)
        assert not bool(ia['held'].any())
        assert torch.equal(ra, rb) and torch.equal(ta, tb) and torch.equal(ua, ub)
    result['steps_compared'] = 30
    result['lidar'] = check_lidar(device, TASK_MODE)

    action = torch.zeros((1, *env.action_space.shape), dtype=torch.float64, device=device)
    one = torch.ones(1, dtype=torch.bool, device=device)
    current = torch.zeros(1, dtype=torch.long, device=device)

    def state(mode, xy, grasp_xy=(.15, -.7), held=True):
        f = make_batch(1, device, mode, SEED)
        f.phase.fill_(held); f.grasped.fill_(held); f.stage.fill_(2 if held else 0)
        f.drive.pose = f.drive.pose.clone(); f.drive.pose[0, :2] = f.tensor(xy)
        f.grasp_base = f.drive.pose.clone(); f.grasp_base[0, :2] = f.tensor(grasp_xy)
        return f

    def judge(xy, **kw):
        f = state(TASK_MODE, xy, **kw)
        f.shaping_phi = f.shaping_potential()
        r, terms = f.task_finish(action, one, (f.stage.clone(), f.kinematics()[1]), current)
        return int(r[0]), float(f.clearance()[0])

    cx, cy = env.goal_center.tolist()
    r = env.goal_radius
    eps = 1e-9
    inside, outside = judge((cx+r-eps, cy)), judge((cx+r+eps, cy))
    assert inside[0] == 5 and inside[1] >= C and outside[0] == 0, (inside, outside)
    assert judge((cx, cy), held=False)[0] != 5
    # The drive-away success (1.5 m from the grasp position) no longer ends the episode outside the region.
    far = (cx+r+1., cy)
    assert math.dist(far, (.15, -.7)) >= RUNAWAY_DISTANCE and judge(far)[0] == 0
    # Clearance bound on both sides, with a region placed around the base near the table.
    saved = {k: globals().get(k) for k in ('GOAL_CENTER', 'GOAL_RADIUS')}
    near = []
    try:
        for c in (C-1e-6, C+1e-6):
            f = make_batch(1, device, TASK_MODE, SEED)
            pose = f.drive.pose.clone()
            lo, hi = -3., 0.
            for _ in range(60):
                mid = (lo+hi)/2
                f.drive.pose = pose.clone(); f.drive.pose[0, :2] = f.tensor([.15, mid])
                if float(f.clearance()[0]) > c: lo = mid
                else: hi = mid
            globals()['GOAL_CENTER'] = (.15, lo); globals()['GOAL_RADIUS'] = .05
            near.append(judge((.15, lo), grasp_xy=(.15, lo-1.)))
    finally:
        for k, v in saved.items():
            if v is None: globals().pop(k, None)
            else: globals()[k] = v
    assert near[0][0] != 5 and near[0][1] < C and near[1][0] == 5 and near[1][1] >= C, near
    result['clearance_cases'] = near
    # Potential: second component = drive-away component - P*min(d,D)/D + P*progress while held.
    gx, gy = .15, -.7
    gap0 = math.hypot(gx-cx, gy-cy)-r
    ux, uy = (cx-gx)/(gap0+r), (cy-gy)/(gap0+r)
    D = ref.runaway_distance
    cases = []
    for frac, held in ((0., True), (.5, True), (1., True), (-.4, True), (-3., True), (.5, False)):
        xy = (gx+ux*gap0*frac, gy+uy*gap0*frac)
        new = state(TASK_MODE, xy, held=held).shaping_potential()
        old = state(RUNAWAY_MODE, xy, held=held).shaping_potential()
        away = min(math.dist(xy, (gx, gy)), D)
        progress = max(-1., min(1., frac)) if frac >= 0 else 1-(math.hypot(xy[0]-cx, xy[1]-cy)-r)/gap0
        progress = max(-1., progress)
        torch.testing.assert_close(new[:, 0], old[:, 0], rtol=0, atol=0)
        expected = old[0, 1]-(P*away/D if held else 0.)+(P*progress if held else 0.)
        torch.testing.assert_close(new[0, 1], expected, rtol=0, atol=1e-9)
        cases.append((frac, held, round(progress, 6)))
    result['potential_cases'] = cases
    check_goal_settings(device, TASK_MODE, LEGACY_MODE+'_GOAL')
    return result
