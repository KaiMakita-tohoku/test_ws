"""Shared goal-region checks (A/B/C): plain-Python LiDAR reference, settings bounds, LiDAR bounds."""


def lidar_reference(pose, tables, angles, reach):
    """Plain-Python ray casting against every table edge (independent of the batched code)."""
    out = []
    for x, y, th in pose.tolist():
        row = []
        for a in angles.tolist():
            ux, uy = math.cos(th+a), math.sin(th+a)
            best = reach
            for poly in tables.tolist():
                for j in range(len(poly)):
                    (px, py), (qx, qy) = poly[j], poly[(j+1) % len(poly)]
                    ex, ey = qx-px, qy-py
                    den = ux*ey-uy*ex
                    if abs(den) < 1e-12:
                        continue
                    wx, wy = px-x, py-y
                    t, s = (wx*ey-wy*ex)/den, (wx*uy-wy*ux)/den
                    if t >= 0 and 0 <= s <= 1:
                        best = min(best, t)
            row.append(best/reach)
        out.append(row)
    return out


def check_goal_settings(device, mode, refused_mode):
    """Out-of-range settings are refused, boundary values accepted; _GOAL needs a drive-away mode."""
    cases = (('GOAL_RADIUS', 0., 1e-6), ('LIDAR_BEAMS', 0, 1), ('LIDAR_RANGE', 0., 1e-6),
             ('LIDAR_FOV', 0., 2*math.pi), ('LIDAR_FOV', 2*math.pi+1e-9, 1e-6),
             ('GOAL_CENTER', (float('nan'), 0.), (0., 0.)))
    saved = {k: globals().get(k) for k, _, _ in cases}
    try:
        for key, bad, good in cases:
            globals()[key] = bad
            try:
                make_batch(1, device, mode, SEED)
            except ValueError:
                pass
            else:
                raise AssertionError(f'{key}={bad} accepted')
            globals()[key] = good
            make_batch(1, device, mode, SEED)
            globals()[key] = saved[key]
    finally:
        for k, v in saved.items():
            if v is None:
                globals().pop(k, None)
            else:
                globals()[k] = v
    try:
        make_batch(1, device, refused_mode, SEED)
    except ValueError:
        pass
    else:
        raise AssertionError(f'{refused_mode} accepted')


def check_lidar(device, mode):
    """Random poses against the plain-Python reference; one beam on both sides of the range bound."""
    lanes = 32
    env = make_batch(lanes, device, mode, SEED)
    g = torch.Generator().manual_seed(7)
    xy = torch.rand(lanes, 2, generator=g, dtype=torch.float64)*torch.tensor([4., 4.])-torch.tensor([1.85, 3.])
    pose = torch.cat((xy, (torch.rand(lanes, 1, generator=g, dtype=torch.float64)*2-1)*math.pi), -1).to(device)
    # Keep the ray origins outside every table (inside a table there is nothing to measure).
    t = env.drive.tables
    inside = ((pose[:, None, :2] >= t.amin(-2)) & (pose[:, None, :2] <= t.amax(-2))).all(-1).any(-1)
    pose = pose[~inside]
    env.drive.pose = env.drive.pose[:len(pose)].clone()
    env.drive.pose[:] = pose
    got = lidar_scan(pose, t, env.lidar_angles, env.lidar_range)
    want = torch.tensor(lidar_reference(pose, t, env.lidar_angles, env.lidar_range), dtype=got.dtype, device=got.device)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-12)
    hits = int((got < 1).sum())
    assert 0 < hits < got.numel(), hits
    # Region vector in the base frame.
    vec = goal_observation(env)[1]
    for i in range(len(pose)):
        x, y, th = pose[i].tolist()
        dx, dy = env.goal_center[0].item()-x, env.goal_center[1].item()-y
        torch.testing.assert_close(vec[i], torch.tensor([math.cos(th)*dx+math.sin(th)*dy, -math.sin(th)*dx+math.cos(th)*dy],
                                                         dtype=vec.dtype, device=vec.device), rtol=0, atol=1e-12)
    # One beam straight at the table's -y edge (y = -0.3) from x = 0.15: range bound on both sides.
    saved = globals().get('LIDAR_BEAMS')
    globals()['LIDAR_BEAMS'] = 1
    try:
        one = make_batch(1, device, mode, SEED)
    finally:
        if saved is None:
            globals().pop('LIDAR_BEAMS', None)
        else:
            globals()['LIDAR_BEAMS'] = saved
    R = one.lidar_range
    edge = float(one.drive.tables[0, :, 1].min())
    bound = []
    for gap in (R-1e-6, R+1e-6):
        p = one.tensor([[.15, edge-gap, math.pi/2]])
        bound.append(float(lidar_scan(p, one.drive.tables, one.lidar_angles, R)[0, 0]))
    assert abs(bound[0]-(R-1e-6)/R) < 1e-12 and bound[1] == 1., bound
    return dict(lanes=len(pose), beams=int(env.lidar_angles.numel()), hits=hits, range_bound=bound)
