"""Start and goal clearance (TASK_MODE suffix _CLEAR on a layout mode of A).

User decisions (2026-12-22, "2で0.5mにして", "行き先も0.5mで"): only start poses whose base footprint is at least
LAYOUT_START_CLEARANCE (0.5 m) from every table. In the layout version 1.4% of the starts (upper bound, 2048 starts)
could not leave the table without a collision with forward-only driving, all closer than 0.18 m.
The base reset already draws 32 start proposals and takes the first valid one (no collision, valid arm posture,
object outside the sensor); this adds the clearance to the validity. The proposals come from a fixed 1 m square in
the world, mapped into the table frame by the layout; when the table shifts towards that square only a small part of
it is 0.5 m clear (4.5 % at the worst corner). This mode draws START_EXTRA_PROPOSALS (224) more after the layout
draws (the table, object and goal of a seed stay those of the tanh mode) and takes the first valid of all 256.
P(no valid proposal) over the layout distribution (102400 layouts, 2048 proposals each, cuda): 64 proposals 3.3e-5
(observed 2.6e-5: 26 in 983040 resets), 128 3.5e-7, 256 1.2e-10 (worst layout 6.8e-6), 512 1.9e-17.
(The first AFLTC run used 64 and stopped at 3.95 M steps on one such reset: the trainer stops on any infeasible
reset. The second used 512 and was stopped at 1.70 M steps for speed: the reset runs on every step for all lanes.)
If none is valid the reset keeps its existing fallback (initial pose, reason 9 = infeasible reset), counted in
start_fallback.
The clearance computation already tests table overlap with the same function as the reset's collision test, and a
clearance of LAYOUT_START_CLEARANCE > 0 implies no overlap, so start_geometry returns both from one pass.
Workspace: the out-of-bounds edge, which the LiDAR does not see, moves LAYOUT_WORKSPACE_EXPAND (3 m) outwards on every
side (user decision 2026-12-22, "端を広げる感じにして"); with 1 m or more it no longer rejects goal candidates.
Goal region: the candidate rule of the layout (centre at least footprint radius + clearance from every table and
the workspace edge) uses LAYOUT_GOAL_CLEARANCE (0.5 m) in place of RUNAWAY_CLEARANCE (0.2 m), so a base centred on
the goal is 0.5 m from the tables. The success rule (RUNAWAY_CLEARANCE) is unchanged.
"""
import dataclasses


def init_start_clearance(env):
    gap = float(globals().get('LAYOUT_START_CLEARANCE', .5))
    goal = float(globals().get('LAYOUT_GOAL_CLEARANCE', .5))
    if not all(math.isfinite(v) and v >= 0 for v in (gap, goal)):
        raise ValueError('LAYOUT_START_CLEARANCE and LAYOUT_GOAL_CLEARANCE must be finite and >= 0')
    env.layout_start_clearance = gap
    env.layout_goal_clearance = goal
    env.layout_goal_margin = float(env.drive.footprints.norm(dim=-1).max())+goal
    env.start_fallback = env.drive.pose.new_zeros(env.num_envs, dtype=torch.long)
    expand = float(globals().get('LAYOUT_WORKSPACE_EXPAND', 0.))
    if not (math.isfinite(expand) and expand >= 0):
        raise ValueError('LAYOUT_WORKSPACE_EXPAND must be finite and >= 0')
    xmin, xmax, ymin, ymax = env.c.workspace
    workspace = (xmin-expand, xmax+expand, ymin-expand, ymax+expand)
    env.layout_workspace_expand = expand
    env.c = dataclasses.replace(env.c, workspace=workspace)
    env.drive.cfg = dataclasses.replace(env.drive.cfg, workspace=workspace)


def more_start_proposals(env, noise, pose, centre, jitter):
    """Append START_EXTRA_PROPOSALS start proposals (same distribution, mapped by the lane's layout transform)."""
    extra = torch.rand((env.num_envs, START_EXTRA_PROPOSALS, noise.shape[-1]), generator=env.generator,
                       device=env.device, dtype=torch.float64)*2-1
    world = centre+jitter*extra[..., :3]
    table = env.layout_table
    shift, turn = env.layout_transform[:, None, :2], env.layout_transform[:, None, 2]
    xy = table[:2]+rotate(-turn, world[..., :2]-table[:2]-shift)
    return torch.cat((noise, extra), 1), torch.cat((pose, torch.cat((xy, (world[..., 2]-turn)[..., None]), -1)), 1)


START_EXTRA_PROPOSALS = 224


def start_clearance(env, pose):
    """Smallest distance from the base footprint at pose [...,3] to any table (0 for touching or overlap)."""
    parts = rotate(pose[..., None, None, 2], env.drive.footprints)+pose[..., None, None, :2]
    return torch.stack([clearance_to_table(parts, t) for t in env.drive.tables.unbind(0)], -1).amin(-1)


def start_geometry(env, parts):
    """Collision and clearance of base footprints parts [N,K,P,V,2] against every table, from one overlap test.

    collision equals polygons_overlap(parts.unsqueeze(-3), env.drive.tables).any(dim=(-1, -2)) and clearance equals
    start_clearance (clearance_to_table per table, then the minimum).
    """
    def vertex_edges(vertices, polygon):
        edge = polygon.roll(-1, dims=-2)-polygon
        diff = vertices.unsqueeze(-2)-polygon.unsqueeze(-3)
        edge = edge.unsqueeze(-3)
        along = (diff*edge).sum(-1)/edge.square().sum(-1).clamp_min(torch.finfo(edge.dtype).tiny)
        return (diff-along.clamp(0, 1).unsqueeze(-1)*edge).square().sum(-1).amin(dim=(-1, -2))
    hits, gaps = [], []
    for table in env.drive.tables.unbind(0):
        table = table.unsqueeze(-3)
        touching = polygons_overlap(parts, table)
        distance = torch.minimum(vertex_edges(parts, table), vertex_edges(table, parts)).sqrt()
        hits.append(touching.any(-1))
        gaps.append(torch.where(touching, 0., distance).amin(-1))
    return torch.stack(hits, -1).any(-1), torch.stack(gaps, -1).amin(-1)
