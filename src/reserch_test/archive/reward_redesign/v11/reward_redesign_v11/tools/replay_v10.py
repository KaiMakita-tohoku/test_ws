"""Replay legacy checkpoints without using their weights in v11 training."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import torch

from check import ROOT,activate

archive=activate()
from stable_baselines3 import PPO
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.transport import TransportEnv,Reward
from single_pickplace.validation_v11 import summarize

run=Path(sys.argv[1])
mode=sys.argv[2]
task=json.loads((run/f'{mode}_task.json').read_text())
protocol=json.loads((run/mode/'protocol.json').read_text())
config=TwistConfig(**protocol['config'])
seeds=protocol['selection_seeds']
model=PPO.load(run/mode/'latest_single_ppo.zip',device='cpu')
assert model.gamma==config.gamma==.995 and model.observation_space.shape==(90,)
env=TransportEnv(config,len(seeds),'cpu',archive['region'],Reward(**task['reward']),Sensors(**task['sensors']),
                 auto_reset=False,evaluation=True,capture_trace=True)
traces=[[] for _ in seeds]
try:
    env._reset_indices(list(range(len(seeds))),seeds)
    geometry=env.geometry
    map_data=dict(table_centers=geometry.table_centers.tolist(),table_yaws=geometry.table_yaws.tolist(),
                  table_half=geometry.table_half.tolist(),footprints=[p.tolist() for p in geometry.polygons],
                  object_xy=list(config.object_xy))
    obs=env.observation().numpy()
    done=np.zeros(len(seeds),dtype=bool)
    while not done.all():
        with torch.no_grad():
            obs_t=model.policy.obs_to_tensor(obs)[0]
            values=model.policy.predict_values(obs_t).flatten().numpy()
            gaussian=model.policy.get_distribution(obs_t).distribution
            means=gaussian.mean.numpy()
            stds=gaussian.stddev.numpy()
        actions=model.predict(obs,deterministic=True)[0]
        obs,rewards,flags,infos=env.step(actions)
        from single_pickplace.sensors import rotate
        arm=env.state()[2].detach().clone()
        arm[:,:,:2]=rotate(arm[:,:,:2],env.pose[:,None,2])+env.pose[:,None,:2]
        for lane in np.flatnonzero(~done):
            info=infos[lane]
            keys=('reason','duration_s','reward_components','entry_increment','base_speed','ee_xyz',
                  'ee_yaw_rad','ee_distance_m','region_error','lidar_ranges_m','lidar_clearance_m',
                  'obstacle_approach_m_s','base_angular_velocity','best_progress','collision_parts',
                  'truth_goal','pickup_success','sensor_grasp_ever','grasp_relative_xy','grasp_distance_m','opening_m','approach_audit','progress_audit','v11_audit','recovery_audit','close_request','previous_minima')
            row={k:info[k] for k in keys}
            x,y=row['grasp_relative_xy']
            row['sector']='front' if x>=abs(y) else 'rear' if x<=-abs(y) else 'side'
            row['grasp_heading_error_rad']=float(np.arctan2(y,x))
            row['clearance_change_m']=row['lidar_clearance_m']-traces[lane][-1]['lidar_clearance_m'] if traces[lane] else None
            row['arm_world']=arm[lane].tolist()
            row.update(pose=env.pose[lane].tolist(),action=actions[lane].tolist(),reward=float(rewards[lane]))
            row.update(policy_mean=means[lane].tolist(),policy_std=stds[lane].tolist(),value=float(values[lane]),
                       q=env.q[lane].tolist(),qd=env.qd[lane].tolist())
            traces[lane].append(row)
        done|=flags
finally:
    env.close()
episodes=[]
for seed,trace in zip(seeds,traces):
    counterfactual=[]
    for row in trace:
        parts=dict(row['reward_components'])
        parts.update(base=0.,clearance_static=0.,clearance_linear=0.,clearance_angular=0.,
                     obstacle_entry=-2.*row['entry_increment'][0])
        counterfactual.append(dict(row,reward_components=parts))
    episode=summarize(mode,seed,counterfactual,config.dt)
    episode.pop('trace')
    episode['danger_ee_positive']=sum(max(0.,r['reward_components']['ee']) for r in trace
        if r['entry_increment'][0]>1e-8)
    minimum=min(trace,key=lambda r:r['ee_distance_m'])
    episode['closest_sector']=minimum['sector']
    episode['closest_xy']=minimum['grasp_relative_xy']
    episode['min_grasp_distance_m']=min(r['grasp_distance_m'] for r in trace)
    episode['action_saturation']=np.mean(np.abs([r['action'] for r in trace])>=.999,axis=0).tolist()
    episode['joint_speed_mean']=np.abs([r['qd'] for r in trace]).mean(0).tolist()
    metric='grasp_distance_m' if task['reward'].get('grasp_metric') else 'ee_distance_m'
    closest=min(range(len(trace)),key=lambda i:trace[i][metric])
    after=trace[closest:]
    episode.update(minimum_time_s=after[0]['duration_s'],
                   departure_m=after[-1][metric]-after[0][metric],
                   max_departure_m=max(r[metric] for r in after)-after[0][metric],
                   post_minimum_reward=sum(r['reward'] for r in after),
                   post_minimum_speed_m_s=float(np.mean([abs(r['base_speed']) for r in after])),
                   post_minimum_target_displacement_m=float(np.dot(
                       np.asarray(after[-1]['pose'][:2])-after[0]['pose'][:2],
                       (np.asarray(config.object_xy)-after[0]['pose'][:2])/
                       max(np.linalg.norm(np.asarray(config.object_xy)-after[0]['pose'][:2]),1e-9))),
                   gripper_changes=sum(a['close_request']!=b['close_request'] for a,b in zip(trace,trace[1:])),
                   post_minimum_joint_total=np.abs(np.diff([r['q'] for r in after],axis=0)).sum(0).tolist())
    episode['collision_parts']=trace[-1]['collision_parts']
    episode['actual_discounted_return']=sum(.995**i*r['reward'] for i,r in enumerate(trace))
    episode['windows']={}
    for seconds in (.5,1.,2.):
        segment=trace[-round(seconds/config.dt):]
        episode['windows'][str(seconds)]={key:sum(r['reward_components'][key] for r in segment)
                                         for key in segment[0]['reward_components']}
    inside=[r for r in trace if r['region_error']<=1e-6]
    episode['inside_ee_progress']=sum(max(0.,r['reward_components']['ee']) for r in inside)
    episode['inside_ee_progress_while_closing']=sum(max(0.,r['reward_components']['ee']) for r in inside
        if r['obstacle_approach_m_s']>.02 and abs(r['base_speed'])>.02)
    episodes.append(episode)
with gzip.open(ROOT/f'v10_replay_{mode}.json.gz','wt') as stream:
    json.dump(dict(map=map_data,seeds=seeds,traces=traces),stream)
(ROOT/f'v10_replay_{mode}_summary.json').write_text(json.dumps(episodes,indent=2))
