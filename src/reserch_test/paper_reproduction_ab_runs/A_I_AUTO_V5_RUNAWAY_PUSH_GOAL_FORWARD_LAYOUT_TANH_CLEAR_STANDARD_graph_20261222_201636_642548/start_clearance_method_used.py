"""Start and goal clearance (TASK_MODE suffix _CLEAR on a layout mode of A).

User decisions (2026-12-22, "2で0.5mにして", "行き先も0.5mで"): only start poses whose base footprint is at least
LAYOUT_START_CLEARANCE (0.5 m) from every table. In the layout version 1.4% of the starts (upper bound, 2048 starts)
could not leave the table without a collision with forward-only driving, all closer than 0.18 m.
The base reset already draws 32 start proposals and takes the first valid one (no collision, valid arm, object
outside the sensor); this adds the clearance to the validity. With 0.5 m about 1 reset in 2000 had no valid proposal
among the 32, so this mode draws START_EXTRA_PROPOSALS (32) more after the layout draws (the table, object and goal of
a seed stay those of the tanh mode) and takes the first valid of all 64. If none is valid (1 in 40960 resets in the
CPU check: some table placements leave few proposals 0.5 m clear) the reset keeps its existing fallback (initial
pose, reason 9 = infeasible reset), counted in start_fallback.
Goal region: the candidate rule of the layout (centre at least footprint radius + clearance from every table and
the workspace edge) uses LAYOUT_GOAL_CLEARANCE (0.5 m) in place of RUNAWAY_CLEARANCE (0.2 m), so a base centred on
the goal is 0.5 m from the tables. The success rule (RUNAWAY_CLEARANCE) is unchanged.
"""


def init_start_clearance(env):
    gap = float(globals().get('LAYOUT_START_CLEARANCE', .5))
    goal = float(globals().get('LAYOUT_GOAL_CLEARANCE', .5))
    if not all(math.isfinite(v) and v >= 0 for v in (gap, goal)):
        raise ValueError('LAYOUT_START_CLEARANCE and LAYOUT_GOAL_CLEARANCE must be finite and >= 0')
    env.layout_start_clearance = gap
    env.layout_goal_clearance = goal
    env.layout_goal_margin = float(env.drive.footprints.norm(dim=-1).max())+goal
    env.start_fallback = env.drive.pose.new_zeros(env.num_envs, dtype=torch.long)


def more_start_proposals(env, noise, pose, centre, jitter):
    """Append START_EXTRA_PROPOSALS start proposals (same distribution, mapped by the lane's layout transform)."""
    extra = torch.rand((env.num_envs, START_EXTRA_PROPOSALS, noise.shape[-1]), generator=env.generator,
                       device=env.device, dtype=torch.float64)*2-1
    world = centre+jitter*extra[..., :3]
    table = env.layout_table
    shift, turn = env.layout_transform[:, None, :2], env.layout_transform[:, None, 2]
    xy = table[:2]+rotate(-turn, world[..., :2]-table[:2]-shift)
    return torch.cat((noise, extra), 1), torch.cat((pose, torch.cat((xy, (world[..., 2]-turn)[..., None]), -1)), 1)


START_EXTRA_PROPOSALS = 32


def start_clearance(env, pose):
    """Smallest distance from the base footprint at pose [...,3] to any table (0 for touching or overlap)."""
    parts = rotate(pose[..., None, None, 2], env.drive.footprints)+pose[..., None, None, :2]
    return torch.stack([clearance_to_table(parts, t) for t in env.drive.tables.unbind(0)], -1).amin(-1)
