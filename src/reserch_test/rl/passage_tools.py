"""Small passage baselines and shared evaluation adapter."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from ..manipulator_environment import Scene
from .configs import load_config
from .policy_tools import rollout_policy
from .base_trajectory_env import BaseTrajectoryEnv
from .passage_view import plot_paths,plot_trace,save_trace


def evaluate(policy,config,scene,episodes=3,seed=1000,deterministic=True):
    env=BaseTrajectoryEnv(config,scene);metrics=[];paths=[]
    try:
        import torch
        for index in range(episodes):
            torch.manual_seed(seed+index)
            m,trajectory=rollout_policy(policy,env,seed+index,deterministic=deterministic)
            metrics.append(m);paths.append(trajectory)
    finally:env.close()
    mean=lambda key:float(np.mean([m[key] for m in metrics]))
    summary={'episodes':episodes,'success_rate':mean('success'),'collision_rate':mean('collision'),
        'timeout_rate':mean('timeout'),'pass_failure_rate':float(np.mean([m['outcome']=='pass_failure' for m in metrics])),
        'mean_final_position_error_m':mean('final_position_error_m'),'mean_final_yaw_error_rad':mean('final_yaw_error_rad'),
        'mean_duration_s':mean('duration_s'),'mean_path_length_m':mean('path_length_m'),
        'mean_zero_speed_time_fraction':mean('zero_speed_time_fraction'),
        'mean_final_speed_m_s':mean('final_speed_m_s'),'mean_final_yaw_rate_rad_s':mean('final_yaw_rate_rad_s')}
    for key in ('pass_speed_m_s','pass_lateral_error_m','pass_yaw_error_rad'):
        values=[m[key] for m in metrics if m[key] is not None]
        summary['mean_'+key]=float(np.mean(values)) if values else None
    return {'summary':summary,'episodes':metrics},paths


def evaluate_adapter(args,policy,config,scene):
    if args.baseline_csv or args.distance_field_plot:
        raise ValueError('Passage evaluation does not use the historical rule/distance-field comparison flags')
    report,paths=evaluate(policy,config,scene,args.episodes,args.seed)
    report.update(task=config.task,environment=asdict(config),scene=scene.to_dict(),model=args.model,
                  passage_time_series=[p.metadata['passage_trace'] for p in paths])
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    if args.episodes_csv:
        path=Path(args.episodes_csv);path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(report['episodes'][0]));writer.writeheader();writer.writerows(report['episodes'])
    if args.plot or args.show_plot:
        # Prefer representative success and failure over merely the first episodes.
        indices=[]
        for outcome in (True,False):
            i=next((i for i,p in enumerate(paths) if p.metadata['episode']['success']==outcome),None)
            if i is not None:indices.append(i)
        indices+= [i for i in range(len(paths)) if i not in indices]
        plot_paths(config,scene,[paths[i] for i in indices[:args.plot_max_episodes]],args.plot or output.with_suffix('.png'),args.show_plot)
    for target in (args.terminal_plot,args.diagnostics_plot):
        if target:plot_trace(paths[0],target)
    if args.terminal_csv_dir:
        for index,path in enumerate(paths):save_trace(path,Path(args.terminal_csv_dir)/f'episode_{index:03d}.csv')
    print(json.dumps(report['summary'],indent=2))


class LineController:
    def predict(self,obs,deterministic=True):
        yaw=np.arctan2(obs[2],obs[3]);w=np.clip(-2*yaw-1.5*np.arctan(obs[1]),-1.2,1.2)
        v=.4*max(0.,np.cos(yaw))
        return np.array([2*v/.6-1,w/1.2],dtype=np.float32),None


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--episodes',type=int,default=3);args=p.parse_args(argv)
    if not 1<=args.episodes<=20:p.error('Use 1..20 episodes for this bounded baseline command')
    config,settings,data=load_config(args.config)
    if config.observation_mode!='passage44_v1':p.error('T1/T2 config required')
    scene=Scene.from_dict(data['scene']);out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=False)
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1);env=BaseTrajectoryEnv(config,scene)
    try:policy=PPO('MlpPolicy',env,seed=settings.seed,n_steps=settings.n_steps,batch_size=settings.batch_size,device='cpu')
    finally:env.close()
    reports={}
    for name,model,det in (('untrained_deterministic',policy,True),('untrained_stochastic',policy,False),('line_controller',LineController(),True)):
        report,paths=evaluate(model,config,scene,args.episodes,deterministic=det);reports[name]=report
        plot_paths(config,scene,paths,out/(name+'_paths.png'));plot_trace(paths[0],out/(name+'_trace.png'))
        paths[0].save(out/(name+'.csv'))
    (out/'baseline.json').write_text(json.dumps(reports,indent=2),encoding='utf-8');print(json.dumps({k:v['summary'] for k,v in reports.items()},indent=2))


if __name__=='__main__':main()
