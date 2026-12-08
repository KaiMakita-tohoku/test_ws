"""V14 terminal accounting on the PPO control-step clock."""
from dataclasses import replace
import math

import numpy as np
import torch

MODES = ('V14-A','V14-B','V14-C','V14-D')
REDUCED = ('body_collision','finger_penetration','out_of_bounds')
FAILURES = (*REDUCED,'timeout','holding_failure')


def variant(reward, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode=='V14-A':
        return reward
    holding = -5. if mode=='V14-D' else reward.holding_failure
    return replace(reward,collision=-5.,penetration=-5.,outside=-5.,holding_failure=holding)


def time_settlement(cost, gamma, current_fraction, future_steps):
    """Include the unpaid part of this step and discounted later time charges."""
    if gamma==1.:
        return -cost*(current_fraction+future_steps)
    whole = future_steps.floor() if torch.is_tensor(future_steps) else np.floor(future_steps)
    fraction = future_steps-whole
    power = gamma**whole
    # Avoid cancellation close to one and model a fraction only at the deadline.
    expm1 = torch.expm1 if torch.is_tensor(future_steps) else np.expm1
    annuity = gamma*expm1(whole*math.log(gamma))/(gamma-1)
    return -cost*(current_fraction+annuity+gamma*power*fraction)


def settlement_from_time(cost,gamma,elapsed,deadline,current_step,dt):
    remaining = np.maximum(0.,(deadline-elapsed)/dt)
    current = np.minimum(remaining,np.maximum(0.,current_step-elapsed/dt))
    return time_settlement(cost,gamma,current,np.maximum(0.,remaining-current))


def runtime_settlement(env, reason, remaining, h):
    if not env.settle_failure_time:
        return torch.zeros_like(h)
    after = (env.episode_limit-env.time).clamp_min(0)
    current = torch.minimum(after,(remaining-h).clamp_min(0))
    later = (after-current).clamp_min(0)/env.c.dt
    # Rounding noise at an integral number of control steps has no economic impact.
    amount = time_settlement(env.reward_cfg.time,env.c.gamma,current/env.c.dt,later)
    failure = (reason==2)|(reason==3)|(reason==5)|(reason==6)|(reason==7)
    return torch.where(failure,amount,0.)
