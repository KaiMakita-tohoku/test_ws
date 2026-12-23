"""Start and goal clearance (TASK_MODE suffix _CLEAR on a layout mode of A).

User decisions (2026-12-22, "2で0.5mにして", "行き先も0.5mで"): only start poses whose base footprint is at least
LAYOUT_START_CLEARANCE (0.5 m) from every table. In the layout version 1.4% of the starts (upper bound, 2048 starts)
could not leave the table without a collision with forward-only driving, all closer than 0.18 m.
The base reset already draws 32 start proposals and takes the first valid one (no collision, valid arm posture,
object outside the sensor); this adds the clearance to the validity. The proposals come from a fixed 1 m square in
the world, mapped into the table frame by the layout; when the table shifts towards that square only a small part of
it is 0.5 m clear (4.6 % at the worst corner, measured on 200000 points). This mode draws START_EXTRA_PROPOSALS (480)
more after the layout draws (the table, object and goal of a seed stay those of the tanh mode) and takes the first
valid of all 512: at 4.6 % no valid one is found with probability 0.954**512 = 3e-11. (The first AFLTC run used 32
extra, 64 in all, and stopped at 3.95 M steps: one reset had no valid proposal, about 1 in 40000 resets; the trainer
stops on any infeasible reset.) If none is valid the reset keeps its existing fallback (initial pose, reason 9 =
infeasible reset), counted in start_fallback.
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


START_EXTRA_PROPOSALS = 480


def start_clearance(env, pose):
    """Smallest distance from the base footprint at pose [...,3] to any table (0 for touching or overlap)."""
    parts = rotate(pose[..., None, None, 2], env.drive.footprints)+pose[..., None, None, :2]
    return torch.stack([clearance_to_table(parts, t) for t in env.drive.tables.unbind(0)], -1).amin(-1)
