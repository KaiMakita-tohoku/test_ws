"""Batched evaluation: each lane runs exactly one episode from evaluation seeds disjoint from training."""
import math
from dataclasses import replace

import torch

from .env import REASONS, EETrajectoryEnv
from .geometry import wrap


@torch.no_grad()
def evaluate(cfg, act, device, episodes, seed, **override):
    """act(env, obs) -> action. Returns per-episode lists and summary means."""
    ecfg = replace(cfg, num_envs=episodes, **override).check()
    env = EETrajectoryEnv(ecfg, device, seed=seed, record_metrics=True)
    obs = env.observe()
    finished = torch.zeros(episodes, dtype=torch.bool, device=device)
    rec = {}
    for _ in range(ecfg.max_steps + 1):
        start_goal = env.goal.clone()
        obs, _, term, trunc, info = env.step(act(env, obs))
        done = (term | trunc) & ~finished
        if done.any():
            m = info['metrics']
            names = env.metric_names
            pos_err = (info['pose'][:, :2] - start_goal[:, :2]).norm(dim=-1)
            yaw_err = wrap(info['pose'][:, 2] - start_goal[:, 2]).abs()
            samples = m[:, names.index('samples')].clamp_min(1)
            steps = info['steps'].clamp_min(1).float()
            row = dict(reason=info['reason'], pos_error=pos_err, yaw_error=yaw_err,
                       time=info['steps'].float() * ecfg.replan,
                       path=m[:, names.index('path')], speed_mean=m[:, names.index('speed_sum')] / samples,
                       speed_max=m[:, names.index('speed_max')], omega_mean=m[:, names.index('omega_sum')] / samples,
                       omega_max=m[:, names.index('omega_max')], acc_max=m[:, names.index('acc_max')],
                       alpha_max=m[:, names.index('alpha_max')], jerk_mean=m[:, names.index('jerk_sum')] / samples,
                       jerk_max=m[:, names.index('jerk_max')], min_clearance=m[:, names.index('min_clearance')],
                       replan_jump_mean=m[:, names.index('replan_jump_sum')] / steps,
                       replan_jump_max=m[:, names.index('replan_jump_max')],
                       pred_collision_rate=m[:, names.index('pred_collision')] / m[:, names.index('pred_samples')].clamp_min(1),
                       reference_violation_rate=m[:, names.index('violation_sum')] / steps,
                       reference_deviation=m[:, names.index('deviation_sum')] / steps,
                       base_collision=m[:, names.index('base_collision')],
                       reach_out_rate=m[:, names.index('reach_out')] / samples,
                       base_stuck_rate=m[:, names.index('base_stuck')] / steps)
            for k, v in row.items():
                rec.setdefault(k, torch.zeros(episodes, dtype=v.dtype, device=device))
                rec[k] = torch.where(done, v, rec[k])
            finished |= done
        if finished.all():
            break
    assert finished.all()
    reason = rec.pop('reason')
    per = {k: v.tolist() for k, v in rec.items()}
    per['outcome'] = [REASONS[i] for i in reason.tolist()]
    summary = {f'{r}_rate': float((reason == i).float().mean()) for i, r in enumerate(REASONS) if i}
    ok = reason == 1
    for k, v in rec.items():
        summary[k] = float(v.mean())
    summary['time_to_goal_success'] = float(rec['time'][ok].mean()) if ok.any() else math.nan
    summary['min_clearance'] = float(rec['min_clearance'].clamp_max(10).mean())
    summary['episodes'] = episodes
    return dict(summary=summary, episodes=per)


def policy_actor(model):
    return lambda env, obs: model.act(obs, deterministic=True)[0]
