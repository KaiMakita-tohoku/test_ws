"""Prepare, train, inspect and evaluate paired terminal E1/E2 experiments.

Training and rollout evaluation run only under their explicit subcommands.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from ..manipulator_environment import Scene, rotation
from .configs import load_config, save_config
from .action_distribution_diagnostics import gaussian_parameters
from .oscillation_diagnostics import save_csv
from .policy_tools import load_ppo, rollout_policy
from .task_d_core import create_task_core

PRESET = (Path(__file__).resolve().parents[3] / 'rl' / 'experiments')/'task1_d_terminal_only.json'
DETOUR = Path('runs/task1_d_run/best/best_model.zip')


def prepare(output, count=128, seed=2000):
    if count < 1:
        raise ValueError('count must be positive')
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    config, ppo, data = load_config(PRESET)
    scene = Scene.from_dict(data['scene']); core = create_task_core(config, scene)
    states, rows = [], []
    for i in range(count):
        observation, _ = core.reset(seed=seed+i)
        pose = core.robot.base_pose.copy()
        distance, error = core.goal_errors()
        axle = pose[:2]+rotation(pose[2])@core.drive.axle_offset
        # A zero-v turn fixes the axle, not base_link. Search allowed final Yaw
        # interval for simultaneous position/Yaw satisfaction (geometric only).
        angles = scene.goal.pose[2]+np.linspace(-config.yaw_tolerance, config.yaw_tolerance, 201)
        roots = np.array([axle-rotation(a)@core.drive.axle_offset for a in angles])
        possible = np.min(np.linalg.norm(roots-np.array(scene.goal.pose[:2]), axis=1)) < config.position_tolerance
        states.append({'seed': seed+i, 'start_pose': pose.tolist(), 'goal_pose': list(scene.goal.pose),
                       'observation': observation.tolist()})
        rows.append({'seed': seed+i, 'position_error_m': distance, 'yaw_error_rad': error,
            'position_condition': distance < config.position_tolerance,
            'yaw_condition': abs(error) < config.yaw_tolerance,
            'joint_condition': distance < config.position_tolerance and abs(error) < config.yaw_tolerance,
            'zero_v_joint_feasible_sampled': bool(possible)})
    manifest = {'schema': 'terminal-e1-e2-v1', 'seed_start': seed, 'states': states,
                'warm_start': str(DETOUR.resolve()),
                'note': 'E1 fresh; E2 original detour PPO weights AND optimizer state. Same fixed states and observations.'}
    (output/'states.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    for name in ('E1', 'E2'):
        save_config(output/(name+'.json'), config, ppo, scene=scene.to_dict(),
                    experiment='task1_d_terminal_'+name, preflight={'enabled': False})
    save_csv(output/'initial_distribution.csv', rows)
    summary = {'count': count, 'seed_start': seed,
        **{key+'_fraction': float(np.mean([r[key] for r in rows])) for key in
            ('position_condition', 'yaw_condition', 'joint_condition', 'zero_v_joint_feasible_sampled')},
        'position_error_quantiles_m': np.quantile([r['position_error_m'] for r in rows], [0,.25,.5,.75,1]).tolist(),
        'yaw_error_quantiles_rad': np.quantile([r['yaw_error_rad'] for r in rows], [0,.25,.5,.75,1]).tolist()}
    (output/'initial_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].hist([r['position_error_m'] for r in rows], bins=12); axes[0].set_xlabel('initial position error [m]')
    axes[1].hist(np.rad2deg([r['yaw_error_rad'] for r in rows]), bins=12); axes[1].set_xlabel('initial signed Yaw error [deg]')
    fig.tight_layout(); fig.savefig(output/'initial_distribution.png'); plt.close(fig)
    print(json.dumps(summary, indent=2))
    return summary


def distribution_statistics(policy, observations):
    means, deviations = zip(*(gaussian_parameters(policy, o) for o in observations))
    means, deviations = np.array(means), np.array(deviations)
    forward_probability = [.5*math.erfc((-1-m)/(s*np.sqrt(2))) for m,s in zip(means[:,0],deviations[:,0])]
    return {'translation_raw_mean': float(means[:,0].mean()),
        'translation_gaussian_std': float(deviations[:,0].mean()),
        'translation_mean_le_minus_one_fraction': float(np.mean(means[:,0] <= -1)),
        'deterministic_forward_fraction': float(np.mean(means[:,0] > -1+1e-6)),
        'stochastic_forward_probability': float(np.mean(forward_probability)),
        'angular_raw_mean': float(means[:,1].mean()),
        'angular_gaussian_std': float(deviations[:,1].mean())}


def monitor(manifest, runs, output):
    observations = [np.array(r['observation'], dtype=np.float32) for r in manifest['states']]
    rows = []
    for label, run in zip(('E1','E2'), runs):
        paths = [Path(run)/'initial_model.zip', *sorted((Path(run)/'checkpoints').glob('*.zip')), Path(run)/'final_model.zip']
        for path in paths:
            if not path.exists():
                continue
            policy = load_ppo(path, 'cpu', 44)
            rows.append({'condition': label, 'steps': int(policy.num_timesteps), 'model': str(path),
                         **distribution_statistics(policy, observations)})
    if not rows:
        raise ValueError('No saved models found')
    rows.sort(key=lambda r:(r['condition'],r['steps']))
    out = Path(output); out.mkdir(parents=True, exist_ok=False)
    save_csv(out/'checkpoint_distributions.csv', rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys = list(rows[0])[3:]
    fig, axes = plt.subplots(4,2,figsize=(12,12))
    for ax, key in zip(axes.flat, keys):
        for label in ('E1','E2'):
            subset = [r for r in rows if r['condition']==label]
            ax.plot([r['steps'] for r in subset], [r[key] for r in subset], '-o', label=label)
        ax.set(xlabel='training steps', ylabel=key); ax.legend(); ax.grid()
    axes.flat[-1].set_visible(False)
    fig.tight_layout(); fig.savefig(out/'checkpoint_distributions.png',dpi=150); plt.close(fig)


def evaluate(manifest, models, obstacle_config, output):
    from .base_trajectory_env import BaseTrajectoryEnv
    terminal_config, _, data = load_config(PRESET)
    obstacle, _, obstacle_data = load_config(obstacle_config)
    out = Path(output); out.mkdir(parents=True, exist_ok=False)
    rows, trajectories = [], {}
    for label, model in zip(('E1','E2'), models):
        policy = load_ppo(model, 'cpu', 44)
        for task, config, scene in (('terminal',terminal_config,Scene.from_dict(data['scene'])),
                                     ('obstacle',obstacle,Scene.from_dict(obstacle_data['scene']))):
            env = BaseTrajectoryEnv(config,scene)
            try:
                for state in manifest['states']:
                    stats = []
                    # Reuse the existing rollout/evaluation functions. A diagnostic
                    # policy wrapper inspects inputs without changing output.
                    class InspectPolicy:
                        def predict(self, observation, deterministic=True):
                            stats.append(gaussian_parameters(policy, observation))
                            return policy.predict(observation, deterministic=deterministic)
                    options = {'start_pose': state['start_pose'], 'goal_pose': state['goal_pose']} if task=='terminal' else None
                    metrics, trajectory = rollout_policy(InspectPolicy(), env, state['seed'], options)
                    # Exact interval durations for zero-speed time, using outgoing CSV controls.
                    samples = trajectory.samples
                    zero_fraction = float(np.sum(np.diff(samples[:,0])*(abs(samples[:-1,4])<=1e-6))/trajectory.duration)
                    means=np.array([s[0] for s in stats]); std=np.array([s[1] for s in stats])
                    rows.append({'condition':label,'task':task,'model':str(model),'seed':state['seed'],
                        'success':metrics['success'],'final_position_error_m':metrics['final_position_error_m'],
                        'final_yaw_error_rad':metrics['final_yaw_error_rad'],'path_length_m':metrics['path_length_m'],
                        'zero_translation_time_fraction':zero_fraction,'translation_raw_mean':float(means[:,0].mean()),
                        'translation_gaussian_std':float(std[:,0].mean()),
                        'translation_mean_le_minus_one_fraction':float(np.mean(means[:,0]<=-1)),
                        'angular_command_sign_flip_rate':metrics['angular_command_sign_flip_rate']})
                    trajectories.setdefault((label,task),[])
                    if len(trajectories[label,task])<3:
                        trajectories[label,task].append(trajectory)
            finally:
                env.close()
    save_csv(out/'episodes.csv',rows)
    summary=[]
    for label in ('E1','E2'):
        for task in ('terminal','obstacle'):
            subset=[r for r in rows if r['condition']==label and r['task']==task]
            summary.append({'condition':label,'task':task,'episodes':len(subset),
                **{'mean_'+key:float(np.mean([r[key] for r in subset])) for key in list(rows[0])[4:] if key!='seed'}})
    save_csv(out/'comparison.csv',summary)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    from .plotting import plot_trajectories
    for (label,task), paths in trajectories.items():
        scene = Scene.from_dict(data['scene'] if task=='terminal' else obstacle_data['scene'])
        plot_trajectories(scene,paths,output=out/(label+'_'+task+'.png'))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    p=commands.add_parser('prepare'); p.add_argument('--output-dir',required=True); p.add_argument('--count',type=int,default=128); p.add_argument('--seed',type=int,default=2000)
    p=commands.add_parser('train'); p.add_argument('--experiment-dir',required=True); p.add_argument('--condition',choices=('E1','E2'),required=True); p.add_argument('--output',required=True); p.add_argument('--total-timesteps',type=int,required=True)
    p=commands.add_parser('monitor'); p.add_argument('--states',required=True); p.add_argument('--runs',nargs=2,required=True); p.add_argument('--output-dir',required=True)
    p=commands.add_parser('evaluate'); p.add_argument('--states',required=True); p.add_argument('--models',nargs=2,required=True); p.add_argument('--output-dir',required=True); p.add_argument('--episodes',type=int,default=20); p.add_argument('--obstacle-config',default=str(PRESET.with_name('task1_d_alignment.json')))
    args=parser.parse_args(argv)
    if args.command=='prepare':
        prepare(args.output_dir,args.count,args.seed); return
    if args.command=='train':
        manifest=json.loads((Path(args.experiment_dir)/'states.json').read_text(encoding='utf-8'))
        configs=[load_config(Path(args.experiment_dir)/(label+'.json'))[:2] for label in ('E1','E2')]
        if configs[0]!=configs[1]:
            parser.error('E1/E2 environment and PPO settings must match')
        if Path(manifest['warm_start']).resolve()!=DETOUR.resolve():
            parser.error('E2 must use the original detour model')
        if args.total_timesteps<1:
            parser.error('total timesteps must be positive')
        budget=Path(args.experiment_dir)/'training_budget.json'
        if budget.exists():
            if json.loads(budget.read_text())['requested_timesteps']!=args.total_timesteps:
                parser.error('E1/E2 must use the same training step budget')
        else:
            budget.write_text(json.dumps({'requested_timesteps':args.total_timesteps},indent=2),encoding='utf-8')
        from .train_ppo import main as train
        options=['--config',str(Path(args.experiment_dir)/(args.condition+'.json')),'--output',args.output,
                 '--total-timesteps',str(args.total_timesteps),'--save-initial-model']
        if args.condition=='E2':
            options+=['--warm-start',manifest['warm_start']]
        train(options); return
    import torch
    torch.set_num_threads(1)
    manifest=json.loads(Path(args.states).read_text(encoding='utf-8'))
    if args.command=='monitor':
        monitor(manifest,args.runs,args.output_dir)
    else:
        if not 1<=args.episodes<=len(manifest['states']):
            parser.error('episodes must be between 1 and saved state count')
        manifest['states']=manifest['states'][:args.episodes]
        evaluate(manifest,args.models,args.obstacle_config,args.output_dir)


if __name__=='__main__':
    main()
