"""Offline current-yaw-rate intervention on saved observations; no env steps."""
import argparse
import json
from pathlib import Path
import numpy as np
from .policy_tools import load_ppo
from .oscillation_diagnostics import save_csv


def sweep(policy, observation, max_yaw_rate, index=5):
    rows = []
    for omega in np.linspace(-.3, .3, 601):
        modified = np.asarray(observation, dtype=np.float32).copy()
        modified[index] = omega  # Existing 44D pipeline uses SI rad/s, no VecNormalize.
        action, _ = policy.predict(modified, deterministic=True)
        rows.append({'omega_observed_rad_s': float(omega),
                     'action_omega': float(action[1]),
                     'target_omega_rad_s': float(action[1])*max_yaw_rate})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--observations', required=True, help='oscillation diagnosis summary.json')
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args(argv)
    from .policy_tools import policy_experiment
    config, _, _, _ = policy_experiment(args.model)
    if config.observation_mode != 'lidar44':
        parser.error('saved observations must use lidar44 SI observation schema')
    policy = load_ppo(args.model, 'cpu', 44)
    import torch
    torch.set_num_threads(1)
    source = json.loads(Path(args.observations).read_text(encoding='utf-8'))
    if Path(source['model']).resolve() != Path(args.model).resolve():
        parser.error('source observations were recorded with a different model path')
    pair = source['period_two_pair']
    if pair is None:
        parser.error('source has no saved oscillating observation pair')
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=False)
    rows, summaries = [], []
    for j, observation in enumerate(pair['observations']):
        if len(observation) != 44 or not np.isfinite(observation).all():
            raise ValueError('expected finite raw 44D observations')
        values = sweep(policy, observation, config.max_yaw_rate)
        boundaries = []
        for a, b in zip(values[:-1], values[1:]):
            if a['action_omega']*b['action_omega'] < 0:
                boundaries.append([a['omega_observed_rad_s'], b['omega_observed_rad_s']])
        summaries.append({'pair_index': j, 'zero_crossing_brackets_rad_s': boundaries,
                          'at_minus_point1': values[200], 'at_plus_point1': values[400]})
        rows.extend({'pair_index': j, **r} for r in values)
    save_csv(out/'sensitivity.csv', rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 7))
    for j in (0, 1):
        subset = [r for r in rows if r['pair_index'] == j]
        for ax, key in zip(axes, ('action_omega', 'target_omega_rad_s')):
            ax.plot([r['omega_observed_rad_s'] for r in subset], [r[key] for r in subset], label=f'frozen observation {j}')
    for ax in axes:
        ax.axhline(0, color='gray'); ax.axvline(-.1, color='gray', linestyle=':'); ax.axvline(.1, color='gray', linestyle=':')
        ax.legend(); ax.grid()
    axes[0].set_ylabel('normalized angular action')
    axes[1].set(ylabel='target omega [rad/s]', xlabel='observed current omega [rad/s]')
    fig.tight_layout(); fig.savefig(out/'sensitivity.png', dpi=160); plt.close(fig)
    report = {'model': args.model, 'source': args.observations,
              'scaling': 'Raw SI rad/s at index 5; existing PPO training has no VecNormalize. External normalized policies are unsupported.',
              'method': 'Only index 5 changed; all other inputs frozen; no environment state updates.',
              'results': summaries}
    (out/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
