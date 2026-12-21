"""Fixture for the goal region (C, TASK_MODE ..._GOAL): LiDAR, region success, progress potential."""


def validate_goal(device):
    env = make_batch(1, device, TASK_MODE, SEED)
    ref = make_batch(1, device, RUNAWAY_MODE, SEED)
    assert env.task_goal and env.task_runaway and not getattr(ref, 'task_goal', False)
    for k in ('auto_v2', 'auto_v3', 'auto_v4', 'auto_v5', 'task_runaway', 'retreat', 'align_weight', 'align_radius',
              'step_distance_weight'):
        assert getattr(env, k) == getattr(ref, k), k
    K = env.lidar_angles.numel()
    old = ref.observation_space.shape[0]
    assert env.observation_space.shape[0] == old+K+2 and env.mode == TASK_MODE
    cfg = env.retreat
    result = dict(device=device, mode=TASK_MODE, center=env.goal_center.tolist(), radius=env.goal_radius,
                  beams=K, lidar_range=env.lidar_range, observation=env.observation_space.shape[0])

    # Same physics and the old observation in front before the grasp: random actions from the same reset.
    lanes = 8
    a, b = make_batch(lanes, device, TASK_MODE, SEED), make_batch(lanes, device, RUNAWAY_MODE, SEED)
    g = torch.Generator(device=device).manual_seed(3)
    oa, ob = a.observe(), b.observe()
    for step in range(30):
        assert torch.equal(oa[:, :old], ob) and torch.equal(a.drive.pose, b.drive.pose)
        act = torch.rand((lanes, *a.action_space.shape), generator=g, device=device, dtype=torch.float64)*2-1
        oa, ra, ta, ua, _, ia = a.step(act)
        ob, rb, tb, ub, _, ib = b.step(act)
        assert not bool(ia['held'].any())
        assert torch.equal(ra, rb) and torch.equal(ta, tb) and torch.equal(ua, ub)
    result['steps_compared'] = 30
    result['lidar'] = check_lidar(device, TASK_MODE)

    cx, cy = env.goal_center.tolist()
    r = env.goal_radius
    gx, gy = .15, -.7
    gap0 = math.hypot(gx-cx, gy-cy)-r
    ux, uy = (cx-gx)/(gap0+r), (cy-gy)/(gap0+r)
    eps = 1e-6
    # Lanes: inside, outside, inside without holding, 1.6 m from the grasp position but outside the region,
    # and two running lanes at 30 % and 70 % of the way to the region.
    spots = ((cx+r-eps, cy), (cx+r+eps, cy), (cx, cy), (gx-1.6, gy-.2),
             (gx+ux*gap0*.3, gy+uy*gap0*.3), (gx+ux*gap0*.7, gy+uy*gap0*.7))
    held = (True, True, False, True, True, True)
    f = make_batch(len(spots), device, TASK_MODE, SEED)
    for i, (xy, h) in enumerate(zip(spots, held)):
        f.drive.pose[i] = f.tensor((*xy, math.pi/2))  # facing +y: the body extends away from the table
        f.drive.velocity[i] = 0.
        f.grasped[i] = h; f.phase[i] = h; f.normal_grasp[i] = h
        f.grasp_base[i] = f.drive.pose[i]; f.grasp_base[i, :2] = f.tensor((gx, gy))
    f.phi = torch.zeros_like(f.phi)
    stop = torch.zeros((len(spots), 4), dtype=torch.float64, device=device)
    stop[:, 0] = -1.  # zero forward speed; the base stays where it was put
    before = f.episode_components.clone()
    pose = f.drive.pose.clone()
    clear = f.clearance()
    assert bool((clear >= cfg.clearance+.1).all()), clear
    out = f.step(stop)
    reasons = out[5]['reason'].tolist()
    assert reasons == [5, 0, 0, 0, 0, 0], reasons
    assert torch.equal(out[5]['base'][:, :2], pose[:, :2])
    gained = f.episode_components-before
    # Lane 0 ended and was reset (its running sums restart); its step reward is the bonus plus the action cost,
    # the shaping being weight*(gamma*0-0) at termination.
    torch.testing.assert_close(out[1][0].double(), torch.tensor(cfg.bonus-.01, dtype=torch.float64, device=device),
                               rtol=0, atol=1e-5)
    assert float(gained[1, 5]) == 0.
    for i, frac in ((4, .3), (5, .7)):
        expected = cfg.weight*cfg.gamma*min(frac, 1.)
        torch.testing.assert_close(gained[i, 4], torch.tensor(expected, dtype=gained.dtype, device=gained.device),
                                   rtol=0, atol=1e-9)
    result['reasons'] = reasons
    result['shaping'] = [float(gained[i, 4]) for i in (4, 5)]
    # Clearance bound on both sides, with a small region placed around the base near the table.
    saved = {k: globals().get(k) for k in ('GOAL_CENTER', 'GOAL_RADIUS')}
    near = []
    try:
        for c in (cfg.clearance-1e-6, cfg.clearance+1e-6):
            p = make_batch(1, device, TASK_MODE, SEED)
            start = p.drive.pose.clone()
            lo, hi = -3., 0.
            for _ in range(60):
                mid = (lo+hi)/2
                p.drive.pose = start.clone(); p.drive.pose[0] = p.tensor([.15, mid, math.pi/2])
                if float(p.clearance()[0]) > c: lo = mid
                else: hi = mid
            p.drive.pose = start.clone(); p.drive.pose[0] = p.tensor([.15, lo, math.pi/2])
            globals()['GOAL_CENTER'] = (.15, lo); globals()['GOAL_RADIUS'] = .05
            q = make_batch(1, device, TASK_MODE, SEED)
            q.drive.pose[0] = p.drive.pose[0]; q.drive.velocity[0] = 0.
            q.grasped[0] = True; q.phase[0] = True; q.normal_grasp[0] = True
            q.grasp_base[0] = q.drive.pose[0]; q.grasp_base[0, 1] -= 1.
            q.phi = torch.zeros_like(q.phi)
            s = torch.zeros((1, 4), dtype=torch.float64, device=device); s[0, 0] = -1.
            o = q.step(s)
            near.append((int(o[5]['reason'][0]), float(o[5]['clearance'][0])))
    finally:
        for k, v in saved.items():
            if v is None: globals().pop(k, None)
            else: globals()[k] = v
    C = cfg.clearance
    assert near[0][0] != 5 and near[0][1] < C and near[1][0] == 5 and near[1][1] >= C, near
    result['clearance_cases'] = near
    check_goal_settings(device, TASK_MODE, LEGACY_MODE+'_GOAL')
    return result
