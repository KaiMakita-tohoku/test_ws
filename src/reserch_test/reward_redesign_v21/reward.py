"""Linear composition of the exact v20 per-control-step integrated features."""
import numpy as np

from common import BASE
from runtime import load

GROUPS = {
    'distance': ('broad_distance',), 'direction': ('broad_front',), 'entry': ('broad_entry',),
    'safety': ('safety_penalty',), 'obstacle': ('obstacle_entry',),
    'time': ('time', 'remaining_time_settlement'), 'ir': ('ir_first',),
    'grasp': ('grasp',), 'carry': ('carry_dense',), 'goal': ('goal',)
}
FEATURES = tuple(BASE) + ('fixed',)
SKIP = {'pre_dense', 'grasp_dense', 'pbrs'}


def vector(parts):
    used = set()
    result = []
    for key, names in GROUPS.items():
        used.update(names)
        result.append(sum(parts[name] for name in names) / BASE[key])
    result.append(sum(v for k, v in parts.items() if k not in used))
    return result


def features(row):
    parts = {k: v for k, v in row['legacy'].items() if k not in SKIP}
    parts['safety_penalty'] = -BASE['safety'] * row['cost']
    parts.update(zip(('broad_distance', 'broad_front', 'broad_entry'), row['broad_integral'], strict=True))
    return vector(parts)


def coefficients(weights):
    return np.array([weights[k] for k in GROUPS] + [1.], dtype=np.float64)


def environment(config, region, sensors, n, device, weights, training=False):
    load()
    from dataclasses import replace
    from single_pickplace.reward_v20 import BroadPhaseEnv
    from single_pickplace.integration_v15 import settings

    class WeightedEnv(BroadPhaseEnv):
        def step_wait(self):
            self.reference_components.zero_()
            return super().step_wait()

        def _compute_rewards(self, *args, **kwargs):
            original = super()._compute_rewards(*args, **kwargs)
            self.reference_components += original
            return original * self.weight_multipliers

        def _augment_info(self, index, info, done):
            super()._augment_info(index, info, done)
            raw = dict(zip(self.reward_names, self.reference_components[index].cpu().tolist()))
            info['v21_reference_components'] = raw
            info['v21_features'] = vector(raw)

    _, reward, _, _, _ = settings('V15-B')
    config = replace(config, gamma=.995, learning_rate=.0001, n_epochs=3, batch_size=64, clip_range=.2)
    ratios = {name: weights[key] / BASE[key] for key, names in GROUPS.items() for name in names}
    env = WeightedEnv(config, n, device, region, reward, sensors, broad=True, arm_mode='angle',
                      kappa=BASE['safety'], cost_options=None, capture_trace=True,
                      settle_failure_time=True, auto_reset=training, evaluation=not training, seed=42)
    env.weight_multipliers = env.time.new_tensor([ratios.get(name, 1.) for name in env.reward_names])
    env.reference_components = env.time.new_zeros((n, len(env.reward_names)))
    return env
