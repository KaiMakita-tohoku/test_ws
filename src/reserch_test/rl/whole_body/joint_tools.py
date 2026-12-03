"""Evaluation, untrained baseline, joint CSV export and camera replay. No learn()."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from ..configs import load_config
from ..policy_tools import load_ppo,policy_experiment
from ..task_d_core import observation_names
from ..base_trajectory_env import BaseTrajectoryEnv
from ...manipulator_environment import Scene
from ...trajectory_tools import Trajectory


def export_arm(trajectory,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=['t',*(f'q{i+1}' for i in range(5)),*(f'q{i+1}_target' for i in range(5)),*(f'qd{i+1}' for i in range(5)),*(f'qdd{i+1}' for i in range(5)),
            'gripper_state','opening','camera_detected','camera_u','camera_v','camera_width_normalized','camera_height_normalized',
            'ee_x','ee_y','ee_z','ee_roll','ee_pitch','ee_yaw']
    with path.open('w',newline='',encoding='utf-8') as f:
        f.write('# '+json.dumps({'units':'m,s,rad','pose_frame':'base_link','ee_frame':'Gripper_Base_Link','control':'absolute_joint_position',
            'physical_grasp':False,'camera':'provisional pinhole, bbox centre pixels; no C270 calibration'})+'\n')
        w=csv.writer(f);w.writerow(fields)
        for r in trajectory.metadata['whole_body_trace']:
            camera=r['camera'];w.writerow([r['t'],*r['q'],*r['joint_target'],*r['qd'],*r['qdd'],r['gripper'],r['opening'],camera['detected'],
                *camera['center_uv'],*camera['normalized_size'],*r['ee_body']])


def evaluate(policy,config,scene,episodes,seed=1000,deterministic=True):
    import torch
    env=BaseTrajectoryEnv(config,scene);metrics=[];paths=[]
    try:
        for i in range(episodes):
            torch.manual_seed(seed+i);obs,_=env.reset(seed=seed+i)
            while True:
                a,_=policy.predict(obs,deterministic=deterministic);obs,_,te,tr,_=env.step(a)
                if te or tr:break
            metrics.append(env.core.episode_metrics());paths.append(env.core.trajectory())
    finally:env.close()
    summary={'episodes':episodes,'stage':config.stage,'physical_grasp_success_rate':None}
    for key in metrics[0]:
        if key in ('seed','stage','outcome','curriculum_phase'):continue
        values=[r[key] for r in metrics if r[key] is not None]
        summary['mean_'+key]=float(np.mean(values)) if values else None
    summary.update(success_rate=summary['mean_success'],collision_rate=summary['mean_collision'],timeout_rate=summary['mean_timeout'])
    return {'summary':summary,'episodes':metrics},paths


def save(report,paths,out):
    from .joint_view import plot
    out=Path(out)
    if out.exists() and any(out.iterdir()):raise ValueError('use a new/empty output directory')
    out.mkdir(parents=True,exist_ok=True);(out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    with (out/'episodes.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(report['episodes'][0]));w.writeheader();w.writerows(report['episodes'])
    indices=[]
    for success in (True,False):
        index=next((i for i,p in enumerate(paths) if p.metadata['episode']['success']==success),None)
        if index is not None:indices.append(index)
    for index in indices:
        paths[index].save(out/f'base_{index:03d}.csv');export_arm(paths[index],out/f'arm_{index:03d}.csv');plot(paths[index],out/f'view_{index:03d}.png')


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('baseline');p.add_argument('--config',required=True);p.add_argument('--episodes',type=int,default=2);p.add_argument('--output-dir',required=True);p.add_argument('--seed',type=int,default=1000)
    p=sub.add_parser('evaluate');p.add_argument('--model',required=True);p.add_argument('--config');p.add_argument('--episodes',type=int,default=20);p.add_argument('--output-dir',required=True);p.add_argument('--seed',type=int,default=1000);p.add_argument('--stochastic',action='store_true')
    p=sub.add_parser('export');p.add_argument('--model',required=True);p.add_argument('--config');p.add_argument('--base-output',required=True);p.add_argument('--arm-output',required=True);p.add_argument('--seed',type=int,default=1000)
    p=sub.add_parser('replay');p.add_argument('trajectory')
    args=parser.parse_args()
    if args.command=='replay':
        from .joint_view import replay
        replay(Trajectory.load(args.trajectory));return
    import torch
    torch.set_num_threads(1)
    if args.command=='baseline':
        from stable_baselines3 import PPO
        if not 1<=args.episodes<=5:parser.error('baseline limited to 1..5 episodes')
        c,settings,data=load_config(args.config);scene=Scene.from_dict(data['scene'])
        if not c.observation_mode.startswith('joint_camera_'):parser.error('joint-stage configuration required')
        env=BaseTrajectoryEnv(c,scene)
        try:policy=PPO('MlpPolicy',env,seed=settings.seed,device='cpu',n_steps=settings.n_steps,batch_size=settings.batch_size,policy_kwargs={'net_arch':list(settings.net_arch)})
        finally:env.close()
        for mode in ('deterministic','stochastic'):
            report,paths=evaluate(policy,c,scene,args.episodes,args.seed,mode=='deterministic');save(report,paths,Path(args.output_dir)/mode)
            print(mode,json.dumps(report['summary']))
        return
    if hasattr(args,'episodes') and args.episodes<1:parser.error('positive episode count required')
    c,_,scene,_=policy_experiment(args.model,args.config)
    if not c.observation_mode.startswith('joint_camera_'):parser.error('joint-stage model required')
    policy=load_ppo(args.model,'cpu',len(observation_names(c)))
    if policy.action_space.shape!=((5,) if c.stage==1 else (7,)):parser.error('joint-stage action dimension mismatch')
    report,paths=evaluate(policy,c,scene,args.episodes if args.command=='evaluate' else 1,args.seed,not getattr(args,'stochastic',False))
    if args.command=='evaluate':save(report,paths,args.output_dir);print(json.dumps(report['summary'],indent=2))
    else:paths[0].save(args.base_output);export_arm(paths[0],args.arm_output)


if __name__=='__main__':main()
