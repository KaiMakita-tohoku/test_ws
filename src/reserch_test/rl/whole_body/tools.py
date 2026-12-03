"""Whole-body baseline/evaluation/export. Never starts training implicitly."""
import argparse
import csv
from dataclasses import replace,asdict
import json
from pathlib import Path
import numpy as np
from ...trajectory_tools import Trajectory
from ...mobile_manipulator_2d import ARM_JOINTS
from ...manipulator_environment import Scene
from ..configs import load_config
from ..base_trajectory_env import BaseTrajectoryEnv
from ..policy_tools import rollout_policy,policy_experiment,load_ppo
from .core import OBSERVATION_NAMES


def export_arm(trajectory,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        f.write('# '+json.dumps({'units':'m,s,rad','pose_frame':'base_link','ee_frame':'Gripper_Base_Link',
            'joint_names':list(ARM_JOINTS),'command_roll_rad':0.,
            'joint_velocity_unit':'rad/s','joint_acceleration_unit':'rad/s^2',
            'sampling':'recorded arm_dt; final interval may be shorter','physical_grasp':False})+'\n')
        fields=['t',*(f'q{i+1}' for i in range(5)),*(f'qd{i+1}' for i in range(5)),*(f'qdd{i+1}' for i in range(5)),
                'gripper_state','gripper_motor','opening',
                *('ee_'+n for n in ('x','y','z','roll','pitch','yaw')),
                *('command_'+n for n in ('x','y','z','pitch','yaw')),
                *('raw_target_'+n for n in ('x','y','z','pitch','yaw'))]
        writer=csv.writer(f);writer.writerow(fields)
        for r in trajectory.metadata['whole_body_trace']:
            writer.writerow([r['t'],*r['q'],*r['qd'],*r['qdd'],r['gripper'],r['gripper_motor'],r['opening'],*r['ee_body'],*r['command'],*r['raw_target']])


def evaluate(policy,config,scene,episodes,seed=1000,deterministic=True):
    env=BaseTrajectoryEnv(config,scene);metrics=[];paths=[]
    try:
        import torch
        for i in range(episodes):
            torch.manual_seed(seed+i)
            m,t=rollout_policy(policy,env,seed+i,deterministic=deterministic);metrics.append(m);paths.append(t)
    finally:env.close()
    summary={'episodes':episodes,'safety_monitor_enabled':config.safety_monitor,'physical_grasp_success_rate':None}
    for key in metrics[0]:
        if key in ('seed','outcome','safety_monitor_enabled'):continue
        values=[r[key] for r in metrics if r[key] is not None]
        if values:summary['mean_'+key]=float(np.mean(values))
        else:summary['mean_'+key]=None
    summary['nonstop_geometric_success_rate']=summary['mean_success']
    summary['collision_rate']=summary['mean_collision']
    summary['finger_entry_rate']=summary['mean_finger_entry'];summary['closure_complete_rate']=summary['mean_closure_complete']
    summary['body_collision_rate']=summary['mean_body_collision'];summary['arm_collision_rate']=summary['mean_arm_collision']
    summary['geometric_grasp_rate']=summary['mean_geometric_grasp']
    summary['closure_geometric_failure_rate']=summary['mean_grasp_failed']
    summary['nonstop_task_failure_rate']=1-summary['nonstop_geometric_success_rate']
    for key in ('grasp_time_s','grasp_speed_m_s','pregrasp_mean_speed_m_s'):
        values=[m[key] for m in metrics if m['success'] and m[key] is not None]
        summary['mean_success_'+key]=float(np.mean(values)) if values else None
    return {'summary':summary,'episodes':metrics,'environment':asdict(config),'object_state_source':'simulation_ground_truth'},paths


def save_report(report,paths,output):
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (out/'episodes.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(report['episodes'][0]));writer.writeheader();writer.writerows(report['episodes'])
    from .view import plot_trajectory,plot_timeseries
    indices=[]
    for success in (True,False):
        found=next((i for i,p in enumerate(paths) if p.metadata['episode']['success']==success),None)
        if found is not None:indices.append(found)
    for index in indices:
        paths[index].save(out/f'base_{index:03d}.csv');export_arm(paths[index],out/f'arm_{index:03d}.csv')
        plot_trajectory(paths[index],out/f'view_{index:03d}.png');plot_timeseries(paths[index],out/f'trace_{index:03d}.png')


def evaluate_adapter(args,policy,config,scene):
    if args.baseline_csv or args.distance_field_plot:raise ValueError('Whole-body task does not use navigation-goal reference flags')
    report,paths=evaluate(policy,config,scene,args.episodes,args.seed)
    report['model']=args.model;report['whole_body_time_series']=[p.metadata['whole_body_trace'] for p in paths]
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    if args.episodes_csv:
        path=Path(args.episodes_csv);path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(report['episodes'][0]));writer.writeheader();writer.writerows(report['episodes'])
    from .view import plot_trajectory,plot_timeseries
    if args.plot:plot_trajectory(paths[0],args.plot)
    if args.terminal_plot:plot_timeseries(paths[0],args.terminal_plot)
    print(json.dumps(report['summary'],indent=2))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('baseline');q.add_argument('--config',required=True);q.add_argument('--output-dir',required=True);q.add_argument('--episodes',type=int,default=2);q.add_argument('--max-seconds',type=float)
    q=sub.add_parser('evaluate');q.add_argument('--model',required=True);q.add_argument('--config');q.add_argument('--output-dir',required=True);q.add_argument('--episodes',type=int,default=20);q.add_argument('--seed',type=int,default=1000);q.add_argument('--safety',choices=['off','on','both'],default='off');q.add_argument('--stochastic',action='store_true')
    q=sub.add_parser('export');q.add_argument('--model',required=True);q.add_argument('--config');q.add_argument('--seed',type=int,default=1000);q.add_argument('--base-output',required=True);q.add_argument('--arm-output',required=True)
    q=sub.add_parser('replay');q.add_argument('trajectory')
    args=p.parse_args(argv)
    if args.command=='replay':
        from .view import replay
        replay(Trajectory.load(args.trajectory));return
    import torch
    torch.set_num_threads(1)
    if args.command=='baseline':
        from stable_baselines3 import PPO
        c,settings,data=load_config(args.config);scene=Scene.from_dict(data['scene'])
        if args.episodes<1 or args.episodes>5:p.error('Baseline is limited to 1..5 episodes')
        if args.max_seconds is not None:c=replace(c,max_episode_seconds=args.max_seconds)
        env=BaseTrajectoryEnv(c,scene)
        try:policy=PPO('MlpPolicy',env,seed=settings.seed,device='cpu',n_steps=settings.n_steps,batch_size=settings.batch_size)
        finally:env.close()
        for mode in ('deterministic','stochastic'):
            report,paths=evaluate(policy,c,scene,args.episodes,deterministic=mode=='deterministic')
            save_report(report,paths,Path(args.output_dir)/mode)
        return
    c,_,scene,_=policy_experiment(args.model,args.config)
    if c.observation_mode!='whole_body_v1':p.error('whole-body model required')
    policy=load_ppo(args.model,'cpu',len(OBSERVATION_NAMES))
    if policy.action_space.shape!=(6,):p.error('whole-body policy must have 6 actions')
    if args.command=='evaluate':
        for enabled in ([False,True] if args.safety=='both' else [args.safety=='on']):
            config=replace(c,safety_monitor=enabled)
            report,paths=evaluate(policy,config,scene,args.episodes,args.seed,not args.stochastic)
            report.update(model=args.model,deterministic=not args.stochastic)
            save_report(report,paths,Path(args.output_dir)/('monitor_on' if enabled else 'policy_only'))
    else:
        report,paths=evaluate(policy,c,scene,1,args.seed)
        paths[0].save(args.base_output);export_arm(paths[0],args.arm_output)


if __name__=='__main__':main()
