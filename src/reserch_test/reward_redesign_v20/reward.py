"""Bounded, gripper-frame shaping on top of the v19 sensor and phase logic."""
from dataclasses import dataclass

import torch

from .reward_v19 import PhaseEnv, potential_delta, scores

WEIGHTS = {'W1': (.60, .20, .20), 'W2': (.40, .30, .30), 'W3': (.30, .20, .50)}
COMPONENTS = ('distance', 'front', 'entry')


@dataclass(frozen=True)
class Shaping:
    form: str
    weight: str = 'W2'
    beta: float = 5.
    smooth: bool = True
    scale: float = 1.
    potential_gain: float = 0.
    use_d0: bool = False


# No PBRS in the principal comparison. Other forms are scored on the same rollouts.
MAIN = Shaping('R20-1')
VARIANTS = (MAIN, Shaping('R20-2', potential_gain=5.),
            Shaping('R20-3', scale=.5, potential_gain=5.),
            Shaping('R20-3-quarter', scale=.25, potential_gain=5.))


def components(relative, opening, size, length, shaping=MAIN, distance=None):
    x, y = relative.unbind(-1)
    squared = x.square() + y.square()
    if distance is None:
        distance_squared = squared
    else:
        distance_squared = distance.square()
    distance_score = .5 * (torch.exp(-2*distance_squared) + torch.exp(-100*distance_squared))
    # Millimetre smoothing prevents an undefined angle at the gripper origin.
    direction = (1 + x / torch.sqrt(squared + 1e-6)) / 2
    front = torch.exp(-shaping.beta*squared) * direction
    entry = scores(relative, opening, size, length)
    if shaping.smooth:
        g = entry.square() * (3 - 2*entry)
        front, entry = (1-g)*front, g*entry
    wd, wo, wg = WEIGHTS[shaping.weight]
    return torch.stack((wd*distance_score, wo*front, wg*entry), -1)


class BroadPhaseEnv(PhaseEnv):
    reward_names = (*PhaseEnv.reward_names, 'broad_distance', 'broad_front', 'broad_entry', 'broad_pbrs')

    def __init__(self, *args, arm_mode='velocity', broad=False, **kwargs):
        self.broad = broad
        self.arm_mode = arm_mode
        if arm_mode not in ('velocity', 'angle'):
            raise ValueError(arm_mode)
        super().__init__(*args, form='R19-1', velocity_mode='angle_observed' if arm_mode=='angle' else 'qp_observed',
                         **kwargs)

    def _allocate(self):
        super()._allocate()
        self.broad_phi = torch.zeros_like(self.time)
        self.broad_integral = self.time.new_zeros((self.n, 3))
        self.broad_start = torch.zeros_like(self.time)
        self.broad_finish = torch.zeros_like(self.time)
        self.broad_elapsed = torch.zeros_like(self.time)
        self.broad_phase_rewards = self.time.new_zeros((self.n, 4))
        # Parent versions size their counterfactual matrix through self.reward_names.
        from .reward_v19 import FORMS
        self.scored = self.time.new_zeros((self.n, len(FORMS), len(PhaseEnv.reward_names)))

    def _broad_rates(self, shaping=MAIN):
        distance = self._grasp_distance(self.relative_cache) if shaping.use_d0 else None
        values = components(self.relative_cache, self.opening, self.c.object_size,
                            self.c.finger_length, shaping, distance)
        return values * (self.task_phase < 2)[:, None]

    def _potential_value(self, rates):
        return rates.sum(-1) + (self.task_phase == 2)*self.flags['held']*torch.exp(
            -2*(self.pose[:, :2]-self.goal).square().sum(-1))

    def _reset_indices(self, indices, seeds=None):
        super()._reset_indices(indices, seeds)
        self.broad_phi[indices] = self._potential_value(self._broad_rates())[indices]

    def step_wait(self):
        self.broad_integral.zero_()
        self.broad_elapsed.zero_()
        self.broad_phase_rewards.zero_()
        self.broad_start.copy_(self.broad_phi)
        self.broad_finish.copy_(self.broad_phi)
        return super().step_wait()

    def _compute_rewards(self, *args, **kwargs):
        reward = super()._compute_rewards(*args, **kwargs)
        remaining, h, reason, active = args[-4:]
        unsafe = (reason == 2) | (reason == 3) | (reason == 5)
        rates = self._broad_rates()
        phi = self._potential_value(rates)
        phi = torch.where(reason != 0, 0., phi)
        earned = rates*h[:, None]*(active & ~unsafe)[:, None]
        self.broad_integral += earned
        self.broad_elapsed += h*active
        self.broad_phi = torch.where(active, phi, self.broad_phi)
        self.broad_finish.copy_(self.broad_phi)
        if self.broad:
            reward[:, PhaseEnv.reward_names.index('pre_dense')] = 0.
            reward[:, PhaseEnv.reward_names.index('grasp_dense')] = 0.
        added = earned if self.broad else torch.zeros_like(earned)
        reward = torch.cat((reward, added, torch.zeros_like(h[:, None])), -1)
        self.broad_phase_rewards += torch.nn.functional.one_hot(self.task_phase,4)*reward.sum(-1)[:,None]
        return reward

    def _augment_info(self, index, info, done):
        super()._augment_info(index, info, done)
        info.update(arm_mode=self.arm_mode, broad_integral=self.broad_integral[index].cpu().tolist(),
                    broad_start=float(self.broad_start[index]), broad_finish=float(self.broad_finish[index]),
                    step_elapsed=float(self.broad_elapsed[index]),
                    v20_phase_rewards=self.broad_phase_rewards[index].cpu().tolist())
