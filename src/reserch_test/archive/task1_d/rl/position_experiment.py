"""P1/P2 fixed-state preparation, one-step reward probes and evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..manipulator_environment import Scene
from .configs import load_config
from .oscillation_diagnostics import save_csv
from .policy_tools import load_ppo, rollout_policy
from .task_d_core import create_task_core
from .terminal_comparison import distribution_statistics

PRESETS = (Path(__file__).resolve().parents[3] / 'rl' / 'experiments')


def read_manifest(path):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema')!='position-p1-p2-v1':
        raise ValueError('expected P1/P2 manifest')
    return data


def prepare(output, count=128):
    if count<20:
        raise ValueError('save at least 20 initial states')
    out=Path(output); out.mkdir(parents=True,exist_ok=False)
    configs=[load_config(PRESETS/f'task1_d_position_{p}.json') for p in ('p1','p2')]
    cores=[create_task_core(c,Scene.from_dict(d['scene'])) for c,_,d in configs]
    records=[]
    for seed in range(3000,3000+count):
        a,_=cores[0].reset(seed=seed); b,_=cores[1].reset(seed=seed)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(cores[0].robot.base_pose,cores[1].robot.base_pose)
        records.append({'seed':seed,'start_pose':cores[0].robot.base_pose.tolist(),
                        'goal_pose':list(cores[0].scene.goal.pose),'observation':a.tolist()})
    manifest={'schema':'position-p1-p2-v1','states':records,
              'normalization':'raw SI 44D; no VecNormalize'}
    (out/'states.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    rows=[]
    for label,core in zip(('P1','P2'),cores):
        for state in records[:3]:
            for name,action in {'stop':[-1.,0.],'forward_max':[1.,0.],
                                'forward_slow':[-.9,0.],'left':[-1.,1.],'right':[-1.,-1.]}.items():
                core.reset(seed=state['seed'],options={'start_pose':state['start_pose'],'goal_pose':state['goal_pose']})
                before=core.goal_errors()
                _,reward,_,_,info=core.step(action)
                distance,error=core.goal_errors()
                rows.append({'condition':label,'seed':state['seed'],'action':name,
                    'position_error_before_m':before[0],'position_error_after_m':distance,
                    'yaw_error_after_rad':error,'actual_v':float(info['actual_velocity'][0]),
                    'actual_omega':float(info['actual_velocity'][1]),'reward':reward,
                    **{'reward_'+k:float(v) for k,v in info['reward_components'].items()}})
    save_csv(out/'reward_probe.csv',rows)
    return manifest,rows


def evaluate_states(policy,config,scene,states,output=None,label='policy'):
    from .base_trajectory_env import BaseTrajectoryEnv
    env=BaseTrajectoryEnv(config,scene)
    rows=[]; paths=[]
    try:
        for i,state in enumerate(states):
            metrics,trajectory=rollout_policy(policy,env,state['seed'],
                {'start_pose':state['start_pose'],'goal_pose':state['goal_pose']})
            h=trajectory.metadata['terminal_diagnostics']
            samples=trajectory.samples
            rows.append({'condition':label,'seed':state['seed'],'success':metrics['success'],
                'position_condition_achieved':bool(np.any(np.array(h['position_error_m'])<config.position_tolerance)),
                'final_position_condition':metrics['final_position_error_m']<config.position_tolerance,
                'yaw_condition_achieved':bool(np.any(abs(np.array(h['yaw_error_rad']))<config.yaw_tolerance)),
                'final_yaw_condition':metrics['final_yaw_error_rad']<config.yaw_tolerance,
                'final_position_error_m':metrics['final_position_error_m'],
                'final_yaw_error_rad':metrics['final_yaw_error_rad'],'duration_s':metrics['duration_s'],
                'path_length_m':metrics['path_length_m'],
                'zero_speed_time_fraction':float(np.sum(np.diff(samples[:,0])*(abs(samples[:-1,4])<=1e-6))/trajectory.duration)})
            if output is not None:
                from .terminal_diagnostics import save_terminal_trace
                save_terminal_trace(trajectory,Path(output)/f'{label}_{i:03d}_trace.csv')
                if i==0:
                    save_terminal_trace(trajectory,plot_path=Path(output)/(label+'_errors.png'))
            if len(paths)<3:
                paths.append(trajectory)
    finally:
        env.close()
    summary={key:float(np.mean([r[key] for r in rows])) for key in rows[0] if key not in ('condition','seed')}
    summary['episodes']=len(rows)
    if output is not None:
        save_csv(Path(output)/(label+'_episodes.csv'),rows)
        from .plotting import plot_trajectories
        # Each episode's goal Yaw differs, though goal XY is common.
        for i,trajectory in enumerate(paths):
            plot_trajectories(Scene.from_dict(trajectory.metadata['scene']),[trajectory],
                              output=Path(output)/f'{label}_path_{i:02d}.png')
    return summary


def snapshot(policy,config,scene,manifest,episodes=20,output=None,label='policy'):
    states=manifest['states']
    statistics=distribution_statistics(policy,[np.array(r['observation'],dtype=np.float32) for r in states])
    statistics.update(evaluate_states(policy,config,scene,states[:episodes],output,label))
    return statistics


def make_callback():
    from stable_baselines3.common.callbacks import BaseCallback

    class ProbeCallback(BaseCallback):
        def __init__(self,manifest,config,scene,output,frequency):
            super().__init__()
            self.manifest=read_manifest(manifest); self.config=config; self.scene=scene
            self.output=Path(output); self.frequency=frequency; self.rows=[]

        def record(self):
            row={'steps':int(self.num_timesteps),**snapshot(self.model,self.config,self.scene,self.manifest)}
            self.rows.append(row)
            save_csv(self.output/'fixed_probe_metrics.csv',self.rows)
            for key,value in row.items():
                self.logger.record('fixed_probe/'+key,value)

        def _on_training_start(self):
            self.record()

        def _on_step(self):
            if self.n_calls%self.frequency==0:
                self.record()
            return True

        def _on_training_end(self):
            if not self.rows or self.rows[-1]['steps']!=self.num_timesteps:
                self.record()
    return ProbeCallback


def FixedProbeCallback(*args,**kwargs):
    return make_callback()(*args,**kwargs)


def plot_monitor(runs,output):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,2,figsize=(12,12))
    keys=('translation_raw_mean','translation_gaussian_std','translation_mean_le_minus_one_fraction',
          'deterministic_forward_fraction','success','final_position_error_m','final_yaw_error_rad','position_condition_achieved')
    for label,run in zip(('P1','P2'),runs):
        with (Path(run)/'fixed_probe_metrics.csv').open() as f:
            rows=list(csv.DictReader(f))
        for ax,key in zip(axes.flat,keys):
            ax.plot([float(r['steps']) for r in rows],[float(r[key]) for r in rows],'-o',label=label)
            ax.set(xlabel='training steps',ylabel=key); ax.legend(); ax.grid()
    fig.tight_layout(); fig.savefig(output,dpi=150); plt.close(fig)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    p=commands.add_parser('prepare');p.add_argument('--output-dir',required=True);p.add_argument('--count',type=int,default=128)
    p=commands.add_parser('evaluate');p.add_argument('--states',required=True);p.add_argument('--models',nargs=2,required=True);p.add_argument('--episodes',type=int,default=20);p.add_argument('--output-dir',required=True)
    p=commands.add_parser('plot-monitor');p.add_argument('--runs',nargs=2,required=True);p.add_argument('--output',required=True)
    args=parser.parse_args(argv)
    if args.command=='prepare':
        prepare(args.output_dir,args.count);return
    if args.command=='plot-monitor':
        plot_monitor(args.runs,args.output);return
    manifest=read_manifest(args.states)
    if not 20<=args.episodes<=len(manifest['states']):
        parser.error('evaluate requires at least 20 episodes and enough saved states')
    import torch
    torch.set_num_threads(1)
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=False)
    summaries=[]
    for label,model in zip(('P1','P2'),args.models):
        config,_,data=load_config(PRESETS/f'task1_d_position_{label.lower()}.json')
        policy=load_ppo(model,'cpu',44)
        summaries.append({'condition':label,'model':str(model),
            **snapshot(policy,config,Scene.from_dict(data['scene']),manifest,args.episodes,out,label)})
    save_csv(out/'comparison.csv',summaries)
    (out/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':
    main()
