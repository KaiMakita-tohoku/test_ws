"""Evaluate one policy with fixed seeds; optional CSV, top-down MP4."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from dataclasses import asdict
import numpy as np
from .config import load
from .env import PlanarGraspEnv,OBSERVATION_NAMES
from ...trajectory_tools import Trajectory


def rollout(env,model,seed,deterministic=True,random_actions=False):
    obs,_=env.reset(seed=seed);env.action_space.seed(seed)
    # SB3 stochastic sampling uses Torch's RNG, independently of env.reset.
    import torch
    torch.manual_seed(seed)
    while True:
        action=env.action_space.sample() if random_actions else model.predict(obs,deterministic=deterministic)[0]
        obs,_,te,tr,info=env.step(action)
        if te or tr:return info


def aggregate(rows):
    successes=[r for r in rows if r['success']]
    return {'episodes':len(rows),'success_rate':float(np.mean([r['success'] for r in rows])),
        'termination_counts':dict(Counter(r['reason'] for r in rows)),
        'finger_penetration_rate':float(np.mean([r['reason']=='finger_penetration' for r in rows])),
        'normal_entry_rate':float(np.mean([r['normal_entry'] for r in rows])),
        'normal_entry_history_rate':float(np.mean([r.get('ever_normal_entry',r['normal_entry']) for r in rows])),
        'geometric_capture_rate':float(np.mean([r['geometric_grasp'] for r in rows])),
        'stopped_grasp_rate':float(np.mean([r['reason']=='stopped_grasp' for r in rows])),
        'collision_rate':float(np.mean([r['collision'] for r in rows])),
        'timeout_rate':float(np.mean([r['reason']=='timeout' for r in rows])),
        'mean_grasp_speed_m_s':float(np.mean([r['grasp_speed_m_s'] for r in successes])) if successes else None,
        'mean_grasp_time_s':float(np.mean([r['duration_s'] for r in successes])) if successes else None,
        'mean_duration_s':float(np.mean([r['duration_s'] for r in rows])),
        'mean_return':float(np.mean([r['episode_return'] for r in rows])),
        'mean_final_ee_distance_m':float(np.mean([r['ee_distance_m'] for r in rows]))}


def evaluate(model,config,seeds,deterministic=True):
    env=PlanarGraspEnv(config)
    try:return aggregate([rollout(env,model,int(seed),deterministic) for seed in seeds])
    finally:env.close()


def export(env,directory,index):
    rows=[*env.base_rows,[float(env.drive.time),*env.drive.base_pose,0.,0.]]
    trajectory=Trajectory(rows,{'source':'planar-monolithic-grasp-twist-v3' if env.twist else 'planar-monolithic-grasp-camera-v2','scene':env.scene.to_dict(),
        'observation_names':env.observation_names,
        'gripper_contact_rule':'instant_front_entry_capture_v2',
        'environment':asdict(env.c),'episode':env.info({}),'units':'m,s,rad',
        'velocity_semantics':'row velocity held until next row; terminal row v=omega=0',
        'ee_definition':'finger centre +tool_offset along Gripper_Base local X; body/world Z fixed',
        'physical_grasp':False})
    trajectory.validate_kinematics();trajectory.save(directory/f'episode_{index:03d}_base.csv')
    (directory/f'episode_{index:03d}_trace.json').write_text(json.dumps(env.trace,indent=2,allow_nan=False))
    with (directory/f'episode_{index:03d}_arm.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['t',*[f'q{i+1}' for i in range(5)],'gripper_state','v','omega','ee_x','ee_y','ee_z'])
        for r in env.trace:writer.writerow([r['t'],*r['q'],r['gripper'],r['v'],r['omega'],*r['ee']])
    if env.twist:
        reference_rows=[]
        for row in env.trace:
            values={'t':row['t']}
            values.update({k:json.dumps(v) if isinstance(v,list) else v for k,v in row['reference'].items()})
            reference_rows.append(values)
        names=list(dict.fromkeys(k for r in reference_rows for k in r))
        with (directory/f'episode_{index:03d}_reference.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=names);writer.writeheader();writer.writerows(reference_rows)


def representative_indices(rows):
    selected={'success':None,'failure':None}
    for i,row in enumerate(rows):
        category='success' if row['success'] else 'failure'
        if selected[category] is None:selected[category]=i
    return selected


def representative_videos(env,directory,rows,seed):
    """Render saved trajectories only, without another policy rollout."""
    from .view import movie
    result={}
    for category,index in representative_indices(rows).items():
        if index is None:result[category]=None;continue
        env.trace=json.loads((directory/f'episode_{index:03d}_trace.json').read_text(encoding='utf-8'))
        name=f'representative_{category}.mp4'
        video=movie(env,directory/name)
        result[category]={'episode':index,'seed':seed+index,'reason':rows[index]['reason'],'mp4':name,**video}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model');p.add_argument('--config')
    p.add_argument('--output',required=True);p.add_argument('--episodes',type=int,default=5);p.add_argument('--seed',type=int,default=1000)
    p.add_argument('--stochastic',action='store_true');p.add_argument('--random-actions',action='store_true');p.add_argument('--video',action='store_true')
    p.add_argument('--representative-videos',action='store_true',help='render first success and first failure from saved traces; no additional rollout')
    a=p.parse_args()
    if a.episodes<1:p.error('episodes must be positive')
    from stable_baselines3 import PPO
    import torch
    torch.set_num_threads(1)
    if not a.config and a.model:
        candidates=[Path(a.model).parent/'config.json',Path(a.model).parent.parent/'config.json']
        a.config=next((str(x) for x in candidates if x.exists()),None)
        if a.config is None:p.error('model configuration not found; use --config')
    config=load(a.config);out=Path(a.output);out.mkdir(parents=True,exist_ok=False);config.save(out/'config.json')
    env=PlanarGraspEnv(config,record=True)
    model=PPO.load(a.model,env=env,device='cpu') if a.model else PPO('MlpPolicy',env,seed=config.seed,device='cpu',
        n_steps=config.n_steps,batch_size=config.batch_size)
    rows=[]
    for i in range(a.episodes):
        info=rollout(env,model,a.seed+i,not a.stochastic,a.random_actions);rows.append(info)
        export(env,out,i)
        if i==0:
            from .view import plot,movie
            plot(env,out/'trajectory.png')
            if a.video:movie(env,out/'policy_top_view.mp4')
    summary=aggregate(rows);summary.update(policy=a.model or 'untrained_random_initialization',
        gripper_contact_rule='instant_front_entry_capture_v2',
        deterministic=not a.stochastic,uniform_random_actions=a.random_actions,seed=a.seed,
        episode_seeds=list(range(a.seed,a.seed+a.episodes)),observation_names=env.observation_names)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    with (out/'episodes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=[k for k in rows[0] if k not in ('reward_components','collision_parts')]);writer.writeheader()
        writer.writerows({k:v for k,v in row.items() if k in writer.fieldnames} for row in rows)
    if a.representative_videos:
        summary['representative_videos']=representative_videos(env,out,rows,a.seed)
        (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2));env.close()


if __name__=='__main__':main()
