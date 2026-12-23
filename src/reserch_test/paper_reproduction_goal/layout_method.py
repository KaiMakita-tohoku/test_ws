"""Random layout per episode (TASK_MODE suffix _LAYOUT on the forward-only goal mode of A).

User decisions (2026-12-21): randomise the table and the object position on it, the start pose drawn from the
widest range from the first step (no curriculum), and the goal region drawn separately around the table.

Every observation and reward of A is relative to the base (object, goal region, destination table, LiDAR), so
moving the table set by a rigid transform T in the world is the same as keeping the tables fixed and moving
everything else by T^-1. The tables therefore stay where they are; per episode:
 - Table: T = shift (dx, dy) uniform in +-LAYOUT_TABLE_SHIFT (m), turn uniform in +-LAYOUT_TABLE_YAW (rad) about
   the table centre. The destination table moves with it (same scene, only the pick table matters for the task).
   The start pose is drawn from the widest range (curriculum 1.0: centre (-1, -1), +-0.5 m, +-pi/2 rad) in the
   world and mapped by T^-1, so the base starts anywhere around the moved table.
 - Object: slid along the long table edge by u uniform in +-LAYOUT_OBJECT_SHIFT (m) (same edge distance and yaw).
 - Goal region: centre at distance r uniform in LAYOUT_GOAL_DISTANCE (m) from the table centre, direction uniform
   over the full circle; candidates whose centre is closer than (base footprint radius + RUNAWAY_CLEARANCE) to a
   table or to the workspace edge are rejected (32 candidates, first valid one; GOAL_CENTER if none, counted in
   layout_goal_fallback).
The workspace edge (out_of_bounds, no LiDAR) stays fixed relative to the tables, i.e. it moves with them.
The draws use the environment generator only in this mode, so the other modes are unchanged.
"""


def init_layout(env):
    shift = float(globals().get('LAYOUT_TABLE_SHIFT', .5))
    turn = float(globals().get('LAYOUT_TABLE_YAW', math.pi/6))
    slide = float(globals().get('LAYOUT_OBJECT_SHIFT', .3))
    near, far = (float(v) for v in globals().get('LAYOUT_GOAL_DISTANCE', (1.5, 2.5)))
    if not all(math.isfinite(v) and v >= 0 for v in (shift, turn, slide, near, far)) or turn > math.pi or near > far:
        raise ValueError('LAYOUT_* must be finite and >= 0, LAYOUT_TABLE_YAW <= pi, goal distance near <= far')
    c = env.c
    half_x, half_y = (float(v)/2 for v in c.table_size)
    table = torch.tensor(c.table_pose[:3], dtype=torch.float64, device=env.device)
    local = rotate(-table[2], env.initial_object[:2]-table[:2])
    # The object (footprint radius) must stay on the table top in the long direction for every slide.
    reach = float(local[0].abs())+slide+float(torch.tensor(c.object_size[:2], dtype=torch.float64).norm())/2
    if reach > half_x:
        raise ValueError(f'LAYOUT_OBJECT_SHIFT moves the object off the table ({reach:.3f} > {half_x:.3f} m)')
    if near <= max(half_x, half_y):
        raise ValueError('LAYOUT_GOAL_DISTANCE must start outside the table')
    env.layout_shift, env.layout_turn, env.layout_slide = shift, turn, slide
    env.layout_near, env.layout_far = near, far
    env.layout_table = table
    env.layout_object_local = local
    footprint = float(env.drive.footprints.norm(dim=-1).max())
    env.layout_goal_margin = footprint+float(env.runaway_clearance)
    n = env.num_envs
    env.layout_transform = env.drive.pose.new_zeros((n, 3))
    env.initial_object = env.initial_object.expand(n, -1).clone()
    env.layout_goal_default = env.goal_center.clone()  # GOAL_CENTER, used when no candidate is valid
    env.goal_center = env.goal_center.expand(n, -1).clone()
    env.layout_goal_fallback = env.drive.pose.new_zeros(n, dtype=torch.long)
    env.curriculum.fill_(1.)  # widest start range from the first step; the training loop's +0.01 is clamped at 1
    env.layout_ready = True


def point_table_distance(points, tables):
    """Distance from points [...,2] to the nearest convex table polygon [T,V,2] (0 inside)."""
    a = tables
    b = tables.roll(-1, dims=-2)
    p = points[..., None, None, :]
    edge = b-a
    t = (((p-a)*edge).sum(-1)/edge.square().sum(-1)).clamp(0, 1)
    gap = (p-(a+t[..., None]*edge)).norm(dim=-1).amin(-1)                     # [...,T]
    cross = edge[..., 0]*(p-a)[..., 1]-edge[..., 1]*(p-a)[..., 0]
    inside = (cross >= 0).all(-1) | (cross <= 0).all(-1)
    return torch.where(inside, 0., gap).amin(-1)


def layout_reset(env, pose, mask):
    """New layout on the masked lanes; returns the start proposals [N,K,3] mapped into the fixed table frame."""
    n = env.num_envs
    draw = torch.rand((n, 4+2*32), generator=env.generator, device=env.device, dtype=torch.float64)
    signed = draw[:, :4]*2-1
    transform = torch.stack((signed[:, 0]*env.layout_shift, signed[:, 1]*env.layout_shift,
                             signed[:, 2]*env.layout_turn), -1)
    transform = torch.where(mask[:, None], transform, env.layout_transform)
    env.layout_transform = transform
    # Object slid along the table's long edge.
    table = env.layout_table
    local = env.layout_object_local+torch.stack((signed[:, 3]*env.layout_slide, torch.zeros_like(signed[:, 3])), -1)
    obj = torch.cat((table[:2]+rotate(table[2]+torch.zeros_like(local[:, 0]), local),
                     env.initial_object[:, 2:3]), -1)
    env.initial_object = torch.where(mask[:, None], obj, env.initial_object)
    # Goal region around the table centre.
    r = env.layout_near+(env.layout_far-env.layout_near)*draw[:, 4:36]
    angle = (draw[:, 36:68]*2-1)*math.pi
    centers = table[:2]+torch.stack((r*angle.cos(), r*angle.sin()), -1)       # [N,32,2]
    xmin, xmax, ymin, ymax = env.c.workspace
    m = env.layout_goal_margin
    ok = ((point_table_distance(centers, env.drive.tables) >= m)
          & (centers[..., 0] > xmin+m) & (centers[..., 0] < xmax-m) & (centers[..., 1] > ymin+m) & (centers[..., 1] < ymax-m))
    pick = ok.long().argmax(-1)
    ids = torch.arange(n, device=env.device)
    goal = torch.where(ok.any(-1)[:, None], centers[ids, pick], env.layout_goal_default)
    env.goal_center = torch.where(mask[:, None], goal, env.goal_center)
    env.layout_goal_fallback = torch.where(mask, (~ok.any(-1)).long(), env.layout_goal_fallback)
    # Start pose: world proposals mapped by T^-1 about the table centre.
    shift, turn = transform[:, None, :2], transform[:, None, 2]
    xy = table[:2]+rotate(-turn, pose[..., :2]-table[:2]-shift)
    return torch.cat((xy, (pose[..., 2]-turn)[..., None]), -1)
