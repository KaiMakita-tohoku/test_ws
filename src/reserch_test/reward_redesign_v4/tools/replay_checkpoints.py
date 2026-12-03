"""Read-only R3 checkpoint replay and collision lead-time diagnostics."""
import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
import json

import numpy as np
from check import activate


def replay(checkpoint,device='cpu'):
    a=activate()
    from stable_baselines3 import PPO
    from single_pickplace.transport import TransportEnv,Reward
    from single_pickplace.sensors import Sensors,lidar
    from single_pickplace.rl.planar_grasp.config import TwistConfig
    task=json.loads(checkpoint.parent.with_name(checkpoint.parent.name+'_task.json').read_text())
    path=checkpoint.parent/'protocol.json'
    c=TwistConfig(**json.loads(path.read_text())['config'])
    model=PPO.load(checkpoint,device=device)
    sensors=Sensors(**task['sensors'])
    env=TransportEnv(c,20,device,a['region'],Reward(**task['reward']),sensors,
                     auto_reset=False,evaluation=True,capture_trace=True)
    dense=replace(sensors,lidar_beams=144)
    seeds=list(range(20000,20020))
    rows=[[] for _ in seeds]
    try:
        env._reset_indices(list(range(20)),seeds)
        obs=env.observation().cpu().numpy()
        done=np.zeros(20,bool)
        while not done.all():
            action=model.predict(obs,deterministic=True)[0]
            obs,_,finished,infos=env.step(action)
            g=env.geometry
            _,clear=lidar(env.pose,g.table_centers,g.table_yaws,g.table_half,dense,env.foot_min,env.foot_max)
            for i in np.flatnonzero(~done):
                row={k:v for k,v in infos[i].items() if k not in ('terminal_observation','initial_state')}
                row.update(action=action[i].tolist(),base_pose=env.pose[i].cpu().tolist(),
                           clearance_144_m=float(clear[i]))
                rows[i].append(row)
            done|=finished
    finally:
        env.close()
    summary={}
    kinds=Counter()
    for seed,trace in zip(seeds,rows):
        terminal=trace[-1]
        item={'reason':terminal['reason'],'collision_parts':terminal['collision_parts']}
        if terminal['collision']:
            kinds.update(terminal['collision_parts'])
            for count in (5,10,20):
                window=trace[-count-1:-1]
                if window:
                    item[f'pre_{count/10:g}s']=dict(
                        min_36=min(x['lidar_clearance_m'] for x in window),
                        min_144=min(x['clearance_144_m'] for x in window),
                        max_braking=max(x['braking_distance_m'] for x in window),
                        max_yaw_rate=max(abs(x['base_angular_velocity']) for x in window),
                        max_drive=max(x['base_speed'] for x in window),
                        discounted_prefix=sum(c.gamma**j*sum(x['reward_components'].values()) for j,x in enumerate(window)))
        summary[str(seed)]=item
    return dict(checkpoint=str(checkpoint),steps=model.num_timesteps,collision_parts=kinds,
                summary=summary,traces=dict(zip(map(str,seeds),rows)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--device',default='cpu')
    args=p.parse_args()
    args.output.write_text(json.dumps(replay(args.checkpoint,args.device),separators=(',',':'),allow_nan=False))
