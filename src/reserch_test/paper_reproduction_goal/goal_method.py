"""Drive to a goal region with a front LiDAR (TASK_MODE suffix _GOAL on a drive-away mode).

Settings (notebook globals): GOAL_CENTER (x, y) and GOAL_RADIUS (m) of a fixed circular region in world
coordinates; LIDAR_BEAMS rays spread evenly over LIDAR_FOV (rad) centred on the base heading, range
LIDAR_RANGE (m). The rays start at the base pose origin and see every table polygon of the scene (no walls).
Observation: the drive-away observation, then the LiDAR distances / LIDAR_RANGE (1 = nothing within range)
and the region centre in the base frame (m).
Progress toward the region while held: 1 - gap(base)/gap(grasp position), clamped to [-1, 1], where gap is
the distance to the region boundary (0 inside). It is 0 at the grasp position and 1 inside the region.
"""


def init_goal(env, device):
    center = tuple(float(v) for v in globals().get('GOAL_CENTER', (.15, -2.)))
    radius = float(globals().get('GOAL_RADIUS', .4))
    beams = int(globals().get('LIDAR_BEAMS', 16))
    fov = float(globals().get('LIDAR_FOV', math.pi))
    reach = float(globals().get('LIDAR_RANGE', 2.))
    if not (len(center) == 2 and all(math.isfinite(v) for v in center) and math.isfinite(radius) and radius > 0
            and beams >= 1 and math.isfinite(fov) and 0 < fov <= 2*math.pi and math.isfinite(reach) and reach > 0):
        raise ValueError('GOAL_CENTER must be finite (x, y); GOAL_RADIUS, LIDAR_RANGE > 0; LIDAR_BEAMS >= 1; '
                         'LIDAR_FOV in (0, 2*pi]')
    env.goal_center = torch.tensor(center, dtype=torch.float64, device=device)
    env.goal_radius = radius
    env.lidar_range = reach
    env.lidar_angles = (torch.linspace(-fov/2, fov/2, beams, dtype=torch.float64, device=device) if beams > 1
                        else torch.zeros(1, dtype=torch.float64, device=device))


def lidar_scan(pose, tables, angles, reach):
    """Distance along each ray to the nearest table edge, / reach, capped at 1. pose [N,3], tables [T,V,2]."""
    def cross(a, b):
        return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
    heading = pose[:, 2, None]+angles
    ray = torch.stack((heading.cos(), heading.sin()), -1)[:, :, None]      # N,K,1,2
    start = tables.reshape(-1, 2)                                           # E,2
    edge = (tables.roll(-1, dims=-2)-tables).reshape(-1, 2)
    offset = (start-pose[:, None, :2])[:, None]                             # N,1,E,2
    den = cross(ray, edge)
    t = cross(offset, edge)/den
    s = cross(offset, ray)/den
    hit = (den.abs() > 1e-12)&(t >= 0)&(s >= 0)&(s <= 1)
    return torch.where(hit, t, torch.inf).amin(-1).clamp_max(reach)/reach


def goal_observation(env):
    pose = env.drive.pose
    return (lidar_scan(pose, env.drive.tables, env.lidar_angles, env.lidar_range),
            rotate(-pose[:, 2], env.goal_center-pose[:, :2]))


def goal_gap(env, xy):
    return ((xy-env.goal_center).norm(dim=-1)-env.goal_radius).clamp_min(0.)


def goal_progress(env):
    start = goal_gap(env, env.grasp_base[:, :2])
    return (1-goal_gap(env, env.drive.pose[:, :2])/start.clamp_min(1e-6)).clamp(-1., 1.)


def in_goal(env):
    return (env.drive.pose[:, :2]-env.goal_center).norm(dim=-1) <= env.goal_radius
