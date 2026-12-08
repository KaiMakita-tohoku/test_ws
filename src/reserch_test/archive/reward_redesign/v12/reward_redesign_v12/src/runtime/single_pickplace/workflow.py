"""Evaluation, replay witnesses, and optional fresh PPO comparison."""
from dataclasses import asdict, replace
from pathlib import Path
import time
import hashlib
import json

import numpy as np
import torch

from .env import DEFAULT_PHASES
from .sensors import Sensors
from .state import dump, restore, numeric
from .training import train, summarize
from .transport import TransportEnv, Reward
from .stability_diagnostics import StabilityDiagnostics
from .experiment_logs import append_jsonl


class TransportDiagnostics(StabilityDiagnostics):
    def __init__(self,directory):
        super().__init__(directory)
        self.rollouts=0
        self.positive=0
        self.previous_milestones=None
        self.episode_milestones=None
        self.saved_success=False
        self.saved_failure=False

    def _on_rollout_start(self):
        super()._on_rollout_start()
        self.capture_events=0
        self.grasp_reward_amount=0.
        self.sign_totals={}
        self.advantage_features=[]
        self.physical_steps=[]
        self.milestones=[]
        self.telemetry=[]
        self.noise_resampled_steps=[]
        self.noise_previous=None
        self.rising_counts=None
        self.clean_episode_counts=None

    def _on_step(self):
        if not super()._on_step():
            return False
        self.advantage_features.append([[abs(row['base_speed']),row['ee_distance_m'],
            row['lidar_clearance_m'],float(row['collision'])] for row in self.locals['infos']])
        self.physical_steps.append(np.asarray([[*row['exploration_state']] for row in self.locals['infos']]))
        infos=self.locals['infos']
        dtype=bool
        flags=np.asarray([[r['region_error']<=1e-6,r['ee_distance_m']<=.30,r['ee_distance_m']<=.15,
            r['ee_distance_m']<=.10,r['object_in_front'],r['current_entry'],r['ir_break_detected'],
            r['sensor_grasp_this_step'],r['pickup_success'],r['sensor_grasp_this_step'] and
                (r['grasp_speed_m_s'] or 0.)>=self.training_env.c.minimum_grasp_speed,
            r['reason']=='success',r['reason']=='success' and r['truth_goal']] for r in infos],dtype=dtype)
        safe=np.asarray([r['reason'] not in ('body_collision','finger_penetration') for r in infos])
        if self.previous_milestones is None:
            self.previous_milestones=np.zeros_like(flags)
            self.episode_milestones=np.zeros_like(flags)
        if self.rising_counts is None:
            self.rising_counts=np.zeros((2,flags.shape[1]),dtype=int)
            self.clean_episode_counts=np.zeros(flags.shape[1],dtype=int)
        rising=flags&~self.previous_milestones
        self.rising_counts+=np.stack((rising.sum(0),(rising&safe[:,None]).sum(0)))
        self.episode_milestones|=flags
        done=np.asarray(self.locals['dones'])
        self.clean_episode_counts+=self.episode_milestones[done&safe].sum(0)
        self.previous_milestones=flags&~done[:,None]
        self.episode_milestones[done]=False
        self.milestones.append(flags)
        self.telemetry.append([{k:r[k] for k in (
            'reason','ee_xyz','ee_distance_m','base_speed','joint_velocity_rad_s',
            'arm_reference_rad','arm_reference_velocity_rad_s','close_request','opening_m','reward_components')}
            for r in infos])
        if self.model.use_sde:
            noise=self.model.policy.action_dist.exploration_matrices
            if noise is not self.noise_previous:
                self.noise_resampled_steps.append(len(self.telemetry)-1)
                self.noise_previous=noise
        self.capture_events+=sum(row['sensor_grasp_this_step'] for row in self.locals['infos'])
        for row in self.locals['infos']:
            self.grasp_reward_amount+=row['reward_components']['grasp']
            for key,value in row['reward_components'].items():
                totals=self.sign_totals.setdefault(key,dict(positive=0.,negative=0.))
                totals['positive']+=max(0.,value)
                totals['negative']+=min(0.,value)
            if row['sensor_grasp_this_step']:
                append_jsonl(self.directory/'grasp_events.jsonl',dict(steps=self.model.num_timesteps,
                    lane=row['robot_index'],reason=row['reason'],sensor=True,truth=row['pickup_success'],
                    safety_blocked=row['grasp_reward_blocked_by_safety'],
                    reward_grasp=row['reward_components']['grasp'],goal=row['transport_goal_xy']))
        return True

    def _on_rollout_end(self):
        super()._on_rollout_end()
        buffer=self.model.rollout_buffer
        advantage=buffer.advantages.reshape(-1)
        error=(buffer.values-buffer.returns).reshape(-1)
        positive=advantage>0
        actions=buffer.actions.reshape(-1,5)
        features=np.asarray(self.advantage_features).reshape(-1,4)
        def feature_mean(mask):
            return dict(zip(('speed_m_s','ee_distance_m','clearance_m','collision_fraction'),
                            features[mask].mean(0).tolist())) if mask.any() else None
        applied=np.clip(buffer.actions,-1,1)
        consecutive=buffer.episode_starts[1:]==0
        physical=np.asarray(self.physical_steps)
        physical_delta=np.abs(np.diff(physical,axis=0)[consecutive])
        ordered=('reach_radius','ee_030','ee_015','ee_010','front','finger_entry','ir',
                 'sensor_grasp','truth_pickup','moving_grasp','transport_success','truth_transport_success')
        roll=np.asarray(self.milestones)
        close=np.asarray([[r['close_request'] for r in group] for group in self.telemetry])
        opening=np.asarray([[r['opening_m'] for r in group] for group in self.telemetry])
        ee=np.asarray([[r['ee_xyz'] for r in group] for group in self.telemetry])
        dist=np.asarray([[r['ee_distance_m'] for r in group] for group in self.telemetry])
        command_v=applied[:,:,0]
        if not self.training_env.c.allow_reverse:
            command_v=(command_v+1)/2
        def mean_or_none(x):
            return float(np.mean(x)) if x.size else None
        append_jsonl(self.directory/'approach_events.jsonl',dict(steps=self.model.num_timesteps,
            labels=ordered,step_counts=roll.sum((0,1)).tolist(),rising_counts=self.rising_counts[0].tolist(),
            collision_free_step_rising_counts=self.rising_counts[1].tolist(),
            collision_free_completed_episode_counts=self.clean_episode_counts.tolist(),
            closing_changes=int((np.diff(close,axis=0)[consecutive]!=0).sum()),
            measured_aperture_open_close_crossings=int((np.diff(opening>=self.training_env.c.opening-.005,axis=0)[consecutive]!=0).sum()),
            command_speed_m_s=mean_or_none(command_v*self.training_env.c.max_speed),
            measured_speed_m_s=mean_or_none(features[:,0]),
            measured_joint_speed_abs_mean=np.abs([[r['joint_velocity_rad_s'] for r in batch] for batch in self.telemetry]).mean((0,1)).tolist(),
            reference_joint_speed_abs_mean=np.abs([[r['arm_reference_velocity_rad_s'] for r in batch] for batch in self.telemetry]).mean((0,1)).tolist(),
            ee_travel_m=float(np.linalg.norm(np.diff(ee,axis=0),axis=-1)[consecutive].sum()),
            approach_m_positive=float(np.maximum(0.,-np.diff(dist,axis=0))[consecutive].sum()),
            noise_resampled_steps=self.noise_resampled_steps))
        for t,batch in enumerate(self.telemetry):
            for lane,row in enumerate(batch):
                status=row['reason']
                success=status=='success'
                if status=='running' or (self.saved_success if success else self.saved_failure):
                    continue
                start=t
                while start>0 and not buffer.episode_starts[start,lane] and t-start<63:
                    start-=1
                append_jsonl(self.directory/'representative_rollout.jsonl',dict(
                    rollout_end=self.model.num_timesteps,lane=lane,status=status,
                    clipped_at_rollout_start=not bool(buffer.episode_starts[start,lane]),
                    steps=[dict(observation=buffer.observations[j,lane].tolist(),
                                applied_action=applied[j,lane].tolist(),
                                raw_action=buffer.actions[j,lane].tolist(),
                                actual_gae=float(buffer.advantages[j,lane]),
                                reward=float(buffer.rewards[j,lane]),events=roll[j,lane].tolist(),
                                physical_state=physical[j,lane].tolist(),**self.telemetry[j][lane])
                           for j in range(start,t+1)]))
                if success:self.saved_success=True
                else:self.saved_failure=True
        append_jsonl(self.directory/'action_sequences.jsonl',dict(steps=self.model.num_timesteps,
            applied_lane0=applied[:,0,:].tolist(),physical_lane0=physical[:,0,:].tolist(),
            physical_delta_abs_mean=physical_delta.mean(0).tolist() if len(physical_delta) else None))
        lag=[]
        for axis in range(applied.shape[-1]):
            old,new=applied[:-1,:,axis][consecutive],applied[1:,:,axis][consecutive]
            lag.append(float(np.corrcoef(old,new)[0,1]) if len(old)>1 and old.std()>0 and new.std()>0 else None)
        append_jsonl(self.directory/'value_advantage.jsonl',dict(steps=self.model.num_timesteps,
            action_sign_flip_fraction=((applied[1:]*applied[:-1])[consecutive]<0).mean(0).tolist() if consecutive.any() else None,
            action_mean=actions.mean(0).tolist(),action_std=actions.std(0).tolist(),
            action_saturation_fraction=(abs(applied)>=.999).mean((0,1)).tolist(),
            action_lag1_within_episode=lag,gaussian_std=self.model.policy.log_std.detach().exp().cpu().tolist(),
            advantage_quantiles=np.quantile(advantage,[0,.1,.5,.9,1]).tolist(),
            value_target_mae=float(np.mean(abs(error))),positive_advantage_fraction=float(np.mean(positive)),
            positive_advantage_features=feature_mean(positive),
            nonpositive_advantage_features=feature_mean(~positive),
            positive_advantage_action_mean=actions[positive].mean(0).tolist() if positive.any() else None,
            nonpositive_advantage_action_mean=actions[~positive].mean(0).tolist() if (~positive).any() else None))
        episodes=self.training_env.completed[self.episode_offset:]
        count=sum(row['sensor_grasp_ever'] for row in episodes)
        self.rollouts+=1
        self.positive+=int(self.capture_events>0)
        append_jsonl(self.directory/'transport_rollouts.jsonl',dict(steps=self.model.num_timesteps,
            mode='stochastic_training',episodes=len(episodes),sensor_pickups_in_finished_episodes=count,
            sensor_capture_events=self.capture_events,grasp_reward_total=self.grasp_reward_amount,
            truth_pickups=sum(row['pickup_success'] for row in episodes),
            reward_sign_totals=self.sign_totals,positive_rollout_fraction=self.positive/self.rollouts))



def validation_fingerprint(config,region):
    data=dict(config=asdict(config),region=numeric(np.asarray(region)))
    return hashlib.sha256(json.dumps(numeric(data),sort_keys=True).encode()).hexdigest()


def require_matching_validation(reports,config,region,rewards,sensors):
    from .state import numeric

    fingerprint=validation_fingerprint(config,region)
    for reward in rewards:
        report=reports.get(reward.variant)
        if report is None:
            reason='検証結果がありません'
        elif not report.get('success_better_than_stop_collision'):
            reason='停止・衝突との比較で搬送成功を確認できていません'
        elif report.get('environment_sha256')!=fingerprint:
            reason='環境設定または把持候補領域が一致しません'
        elif numeric(report.get('reward'))!=numeric(asdict(reward)):
            reason='報酬設定が一致しません'
        elif numeric(report.get('sensors'))!=numeric(asdict(sensors)):
            reason='センサ設定が一致しません'
        else:
            continue
        raise ValueError(f'{reward.variant}: {reason}。同じ設定で RUN_REWARD_VALIDATION=True を実行するか、'
                         '対応する reward_validation.json を VALIDATION_REPORT_PATH に指定してください。')


def estimator_metrics(report):
    n=report['sensor_confusion']
    def ratio(a,b):
        return a/b if b else None
    return dict(trace_steps=n,accuracy=ratio(n['tp']+n['tn'],sum(n.values())),
       false_positive_rate=ratio(n['fp'],n['fp']+n['tn']),miss_rate=ratio(n['fn'],n['fn']+n['tp']),
       false_success_episodes=report['false_success_episodes'],
       dual_confirmed_goal_trajectories=report['confirmed_success_trajectories'],
       sample_unit='Control steps of correlated validation trajectories')

def setup_env(c,n,device,region,reward,sensors,**kwargs):
    return TransportEnv(c,n,device,region,reward,sensors,**kwargs)


def rollout(env, actions, gamma, cap=None, value_model=None):
    observation=env.observation().cpu().numpy()
    trace=[]
    while cap is None or len(trace)<cap:
        try:
            action=actions(observation,len(trace),env)
        except StopIteration:
            break
        value=None
        if value_model is not None:
            with torch.no_grad():
                value=float(value_model.policy.predict_values(value_model.policy.obs_to_tensor(observation)[0]).item())
        observation,reward,done,infos=env.step(np.asarray(action).reshape(1,5))
        row={k:v for k,v in infos[0].items() if k!='terminal_observation'}
        row.update(reward=float(reward[0]),action_vector=np.asarray(action).reshape(5).tolist(),drive_command=float(np.asarray(action).reshape(5)[0]),base_pose=env.pose[0].cpu().tolist())
        if value is not None:
            row['value']=value
        trace.append(row)
        if done[0]:
            break
    g=0.
    for row in reversed(trace):
        g=row['reward']+gamma*g
        row['discounted_return_to_go']=g
    return trace


def check_goal(env):
    sample=[]
    for distance in (0.,env.reward_cfg.radius):
        for direction in np.arange(32)*2*np.pi/32:
            for yaw in np.arange(32)*2*np.pi/32:
                x,y=env.reward_cfg.goal
                sample.append([x+distance*np.cos(direction),y+distance*np.sin(direction),yaw])
    poses=env.geometry.tensor(sample)
    vel=torch.zeros_like(poses[:,:2])
    h=vel[:,0]
    hits=env.geometry.collision(poses,vel,h).any()
    xmin,xmax,ymin,ymax=env.c.workspace
    x,y=env.reward_cfg.goal;r=env.reward_cfg.radius
    feasible=xmin<x-r<x+r<xmax and ymin<y-r<y+r<ymax
    if hits or not feasible:
        raise ValueError('Goal disk lacks chassis clearance or crosses workspace')
    return len(sample)


def action_controller(mode,witness=None):
    replay=[] if witness is None else witness['replay_actions']
    if mode in ('pre_entry','wrong_heading'):
        replay=replay[:-3]
    def control(obs,k,env):
        if k<len(replay):
            return replay[k]
        turn=0.
        drive=0.
        if mode in ('goal','approach','reverse_goal','oscillate','side','collision'):
            pose=env.pose[0].cpu().numpy()
            if mode in ('goal','approach'):
                # Leave the source table to the south before steering to the goal.
                target=(pose[0],-.85) if pose[1]>-.75 and abs(pose[0]-.15)<.85 else env.reward_cfg.goal
                if mode=='approach' and np.linalg.norm(np.asarray(env.reward_cfg.goal)-pose[:2])<.6:
                    target=pose[:2]
            elif mode in ('reverse_goal','oscillate'):
                target=(-1.6,-1.4) if mode=='reverse_goal' or (k//12)%2 else env.reward_cfg.goal
            else:
                target=env.c.table_pose[:2] if mode=='collision' else (-.2,-.6)
            delta=np.asarray(target)-pose[:2]
            if np.linalg.norm(delta)>.06:
                heading=np.arctan2(delta[1],delta[0])-pose[2]
                heading=np.arctan2(np.sin(heading),np.cos(heading))
                turn=np.clip(heading*2/env.c.max_yaw_rate,-1,1)
                drive=.55 if abs(heading)<.38 else 0.
        command=2*drive/env.c.max_speed-1 if not env.c.allow_reverse else drive/env.c.max_speed
        if mode=='drop' and env.flags['held'][0] and not env._validation_drop:
            env.carrying[0]=False
            env.object_xy[0]=env.geometry.tensor((4.,2.))
            env._validation_drop=True
        arm=2*(env.u[0]-env.lower)/(env.upper-env.lower)-1
        if mode=='wrong_heading':
            arm[0]=-.7
        return [command,turn,*arm.cpu().tolist()]
    return control


def validate(config,region,witnesses,device='cpu',reward=None,sensors=None,extended=True):
    sensors=sensors or Sensors()
    reward=reward or Reward()
    tests={}
    confusion=dict(tp=0,tn=0,fp=0,fn=0)
    cases=[('stop','stop',None),('collision','collision',None)]
    if extended:
        cases.append(('side_pass','side',None))
        for witness in witnesses:
            label=witness['origin']
            cases.append((label+'/goal','goal',witness))
        if witnesses:
            w=next((row for row in witnesses if row['seed']==90016),witnesses[0])
            cases.extend((name,mode,w) for name,mode in [('hold_stop','stop'),('hold_approach','approach'),
                         ('hold_reverse','reverse_goal'),('hold_oscillate','oscillate'),('forced_drop','drop'),
                         ('pre_entry_attempt','pre_entry'),('wrong_heading_attempt','wrong_heading')])
    for label,mode,witness in cases:
        print(f'[reward validation] {reward.variant}: {label}',flush=True)
        env=setup_env(config,1,device,region,reward,sensors,auto_reset=False,evaluation=True,capture_trace=True)
        env._validation_drop=False
        try:
            env._reset_indices([0],[int(witness['seed']) if witness else 20000])
            if label=='stop':
                goal_samples=check_goal(env)
            if witness is not None:
                # Replay-prefix restoration is for reward validation only.
                restore(env.references[0],witness)
                env.sync_from_reference([0]);env._read_arms()
                env.previous_ee[0]=env.state()[3][0]
                env._sense(torch.ones_like(env.flags['ir']),torch.zeros_like(env.time),reset=True)
                env.previous_phi[0]=env._potential()[0]
                env.previous_distance[0]=env.relative_cache[0].norm()
                env.reset_progress([0])
            initial_phi=env.previous_phi[0].cpu().tolist()
            trace=rollout(env,action_controller(mode,witness),config.gamma)
            for row in trace:
                key={ (True,True):'tp',(False,False):'tn',(True,False):'fp',(False,True):'fn'}[row['sensor_grasp'],row['truth_held']]
                confusion[key]+=1
                if abs(sum(row['reward_components'].values())-row['reward'])>1e-4:
                    raise AssertionError('Reward component accounting failed')
            end=trace[-1]
            discounted={key:sum(config.gamma**i*row['reward_components'][key] for i,row in enumerate(trace))
                        for key in env.reward_names}
            if end['reason']!='running':
                for i,key in enumerate(env.reward_names[:6]):
                    if (reward.variant=='R0' and key=='ee') or (reward.variant in ('R2','R3','R3-stop','R4a','R4b','R5a','R5b','R5c') and i<5):
                        continue
                    if not np.isclose(discounted[key],-initial_phi[i],atol=1e-5):
                        raise AssertionError('Terminal PBRS telescoping failed')
            tests[label]=dict(trace=trace,steps=len(trace),end=end['reason'],truth_goal=end['truth_goal'],
                sensor_grasp=end['sensor_grasp_ever'],undiscounted=sum(row['reward'] for row in trace),
                discounted=trace[0]['discounted_return_to_go'],discounted_components=discounted,
                initial_potential=initial_phi)
        finally:
            env.close()
    both=[r for r in tests.values() if r['end']=='success' and r['truth_goal']]
    safe_returns=[tests[k]['discounted'] for k in ('stop','collision')]
    return dict(reward=asdict(reward),sensors=asdict(sensors),goal_clearance_samples=goal_samples,
                environment_sha256=validation_fingerprint(config,region),
                false_success_episodes=sum(r['end']=='success' and not r['truth_goal'] for r in tests.values()),
                sensor_confusion=confusion,confirmed_success_trajectories=len(both),
                success_better_than_stop_collision=bool(both) and tests['collision']['end']=='body_collision' and all(r['discounted']>max(safe_returns) for r in both),
                cases=tests)


def evaluate(model,config,region,reward,sensors,seeds,device):
    episodes=[]
    for seed in seeds:
        env=setup_env(config,1,device,region,reward,sensors,auto_reset=False,evaluation=True,capture_trace=True)
        try:
            env._reset_indices([0],[int(seed)])
            trace=rollout(env,lambda obs,*_:model.predict(obs,deterministic=True)[0],config.gamma,value_model=model)
            closest=min(trace,key=lambda a:a['grasp_distance_m'])
            row=dict(trace[-1],evaluation_seed=seed,mode='deterministic_evaluation',
                base_reach_gap_m=float(trace[-1]['region_error']),
                value_error_mae=float(np.mean([abs(a['value']-a['discounted_return_to_go']) for a in trace])),
                discounted_episode_return=trace[0]['discounted_return_to_go'],
                deterministic_action_mean=np.mean([a['action_vector'] for a in trace],axis=0).tolist(),
                saturated_drive_fraction=float(np.mean([abs(a['drive_command'])>=.999 for a in trace])),
                stopped_seconds=sum(abs(a['base_speed'])<.01 for a in trace)*config.dt,
                minimum_grasp_distance_m=closest['grasp_distance_m'],
                closest_grasp_relative_xy=closest['grasp_relative_xy'],
                minimum_ee_m=min(a['ee_distance_m'] for a in trace),
                camera_detected_ever=any(a['camera_detected'] for a in trace),
                ir_tip_ever=any(a['ir_tip_detected'] for a in trace),
                ir_rear_ever=any(a['ir_rear_detected'] for a in trace),
                dual_confirmed_success=trace[-1]['success'] and trace[-1]['truth_goal'],
                min_goal_gap_after_grasp_m=min((a['base_goal_gap_m'] for a in trace if a['sensor_grasp_ever']),default=None),
                ir_detected_ever=any(a['ir_break_detected'] for a in trace),
                projection_step_fraction=float(np.mean([a['reference_diagnostics'].get('goal_projection_scale',1.)<.999 for a in trace])),
                reward_component_totals={key:sum(a['reward_components'][key] for a in trace) for key in env.reward_names},
                discounted_components={key:sum(config.gamma**i*a['reward_components'][key] for i,a in enumerate(trace))
                                       for key in env.reward_names})
            before=next((i for i,a in enumerate(trace) if a['sensor_grasp_this_step']),None)
            if before is not None:
                previous=trace[max(0,before-20):before+1]
                after=trace[before:min(before+21,len(trace))]
                v0=float(np.mean([abs(a['base_speed']) for a in previous]))
                v1=float(np.mean([abs(a['base_speed']) for a in after]))
                row['grasp_motion']=dict(before_mean_m_s=v0,after_mean_m_s=v1,
                     minimum_m_s=min(abs(a['base_speed']) for a in previous+after),
                     decrease_fraction=1-v1/max(v0,1e-9),retention_fraction=v1/max(v0,1e-9),
                     ee_world_target_relative_in_gripper_axes=trace[before]['ee_relative_target_velocity'])
            near=[a for a in trace if a['lidar_clearance_m']<env.sensor_cfg.safe_clearance]
            row['near_obstacle_steps']=len(near)
            row['near_obstacle_speed_mean_m_s']=float(np.mean([abs(a['base_speed']) for a in near])) if near else None
            row['near_obstacle_closing_mean_m_s']=float(np.mean([a['obstacle_approach_m_s'] for a in near])) if near else None
            x,y=row['closest_grasp_relative_xy']
            row['closest_grasp_sector']='front' if x>=abs(y) else 'rear' if x<=-abs(y) else 'side'
            row['ee_positive_during_entry']=sum(max(0.,a['reward_components']['ee'])
                                                 for a in trace if a['entry_increment'][0]>1e-8)
            index=3 if reward.grasp_metric else 0
            totals=np.asarray([a['recovery_audit'] for a in trace]).sum(0)
            row['recovery_distance_m']=float(totals[index+2])
            row['worsening_distance_m']=float(-totals[index+1])
            row['recovery_fraction_of_worsening']=float(totals[index+2]/-totals[index+1]) if totals[index+1]<-1e-8 else None
            row['collision_time_s']=trace[-1]['duration_s'] if row['collision'] else None
            metric='grasp_distance_m' if reward.grasp_metric else 'ee_distance_m'
            t_min=min(range(len(trace)),key=lambda i:trace[i][metric])
            after=trace[t_min:]
            row['post_minimum_departure_m']=after[-1][metric]-after[0][metric]
            row['post_minimum_approaching_s']=config.dt*sum(b[metric]<a[metric] for a,b in zip(after,after[1:]))
            row['near_object_seconds']=config.dt*sum(a['ee_distance_m']<=.15 for a in trace)
            row['closing_changes']=sum(a['close_request']!=b['close_request'] for a,b in zip(trace,trace[1:]))
            row['joint_travel_rad']=np.abs(np.diff([a['exploration_state'][3:-1] for a in trace],axis=0)).sum(0).tolist()
            for sensor in ('ever_normal_entry','ir_break_detected','sensor_grasp_this_step'):
                sequence=[bool(a.get(sensor,False)) for a in trace]
                row[sensor+'_rising_count']=sum(x and (i==0 or not sequence[i-1]) for i,x in enumerate(sequence))
            row['mean_drive_m_s']=float(np.mean([abs(a['base_speed']) for a in trace]))
            row['max_drive_m_s']=max(abs(a['base_speed']) for a in trace)
            row['discounted_return']=trace[0]['discounted_return_to_go']
            row['predicted_clearance_min_m']=min(a['predicted_clearance_m'] for a in trace)
            predicted=[a for a in trace if a['prediction_risk']>0.]
            row['forecast_hit']=bool(predicted)
            row['forecast_lead_s']=trace[-1]['duration_s']-predicted[0]['duration_s'] if row['collision'] and predicted else None
            row['stop_fraction']=row['stopped_seconds']/max(row['duration_s'],config.dt)
            row['collision_free_reach']=row['region_reached'] and not row['collision']
            row['collision_free_fast_approach']=row['collision_free_reach'] and any(
                a['region_error']<=1e-6 and abs(a['base_speed'])>=.4 for a in trace)
            for label in ('lidar_clearance_m','predicted_clearance_m','prediction_risk','directional_risk','obstacle_approach_m_s','obstacle_tangent_m_s'):
                row[label+'_quantiles']=np.quantile([a[label] for a in trace],[0,.25,.5,.75,1]).tolist()
            row['reward_sign_totals']={key:dict(positive=sum(max(0,a['reward_components'][key]) for a in trace),
                negative=sum(min(0,a['reward_components'][key]) for a in trace)) for key in env.reward_names}
            episodes.append(row)
        finally:
            env.close()
    metrics=summarize(episodes)
    metrics['sensor_success_rate']=metrics['placement_success_rate']
    metrics['dual_confirmed_success_rate']=float(np.mean([e['dual_confirmed_success'] for e in episodes]))
    metrics['truth_success_rate']=float(np.mean([e['truth_goal'] for e in episodes]))
    metrics['collision_parts']={k:sum(k in row['collision_parts'] for row in episodes)
        for k in sorted({p for row in episodes for p in row['collision_parts']})}
    for key in ('mean_drive_m_s','max_drive_m_s','discounted_return','predicted_clearance_min_m','stop_fraction','collision_free_reach','collision_free_fast_approach'):
        metrics[key+'_mean']=float(np.mean([row[key] for row in episodes]))
    metrics['forecast_episode_counts']={k:sum((bool(row['collision']),row['forecast_hit'])==v for row in episodes)
        for k,v in dict(tp=(True,True),fp=(False,True),fn=(True,False),tn=(False,False)).items()}
    metrics['discounted_return_by_reason']={reason:dict(
        count=sum(row['reason']==reason for row in episodes),
        mean=float(np.mean([row['discounted_return'] for row in episodes if row['reason']==reason])))
        for reason in sorted({row['reason'] for row in episodes})}
    for key in ('progress_cancel','success_time','grasp_time'):
        metrics[key+'_mean']=float(np.mean([row['reward_component_totals'][key] for row in episodes]))
    metrics['value_error_mae_mean']=float(np.mean([row['value_error_mae'] for row in episodes]))
    metrics['closest_grasp_front_fraction']=float(np.mean([e['closest_grasp_sector']=='front' for e in episodes]))
    for key in ('recovery_fraction_of_worsening','collision_time_s'):
        samples=[e[key] for e in episodes if e[key] is not None]
        metrics[key+'_mean']=float(np.mean(samples)) if samples else None
    metrics['ee_reward_sign_mean']={sign:float(np.mean([e['reward_sign_totals']['ee'][sign] for e in episodes]))
                                   for sign in ('positive','negative')}
    metrics['truth_pickup_rate']=float(np.mean([e['pickup_success'] for e in episodes]))
    successes=[e['duration_s'] for e in episodes if e['success']]
    metrics['success_duration_mean_s']=float(np.mean(successes)) if successes else None
    metrics['false_success_count']=sum(e['success'] and not e['truth_goal'] for e in episodes)
    count=sum(e['sensor_grasp_ever'] for e in episodes)
    distances=[e['min_goal_gap_after_grasp_m'] for e in episodes if e['min_goal_gap_after_grasp_m'] is not None]
    metrics['min_goal_gap_after_grasp_mean_m']=float(np.mean(distances)) if distances else None
    metrics['success_given_grasp']=sum(e['success'] for e in episodes)/count if count else None
    for key in ('stopped_seconds','minimum_ee_m','minimum_grasp_distance_m','camera_detected_ever','ir_detected_ever',
                'ir_tip_ever','ir_rear_ever','ever_normal_entry','region_reached','projection_step_fraction','duration_s'):
        metrics[key+'_mean']=float(np.mean([e[key] for e in episodes]))
    return dict(metrics=metrics,episodes=episodes)


def fit(config,region,reward,sensors,path,device,*,seed=42,rollouts=32,_steps=64,smoke=False,sde_freq=0):
    config=replace(config,seed=seed,learning_rate=1e-4,n_epochs=3,release_at_delivery=False)
    path=Path(path)
    phase=replace(DEFAULT_PHASES[0],name='transport',pickup_only=False,min_steps=0,
                  max_steps=rollouts*64*_steps,advance_rule='steps')
    def factory(c,n,dev,phase,bank,**options):
        options['collect']=False
        return setup_env(c,n,dev,region,reward,sensors,**options)
    def assess(model,c,bank,seeds,dev,**options):
        result=evaluate(model,c,region,reward,sensors,seeds,dev)
        result['policy_std']=model.policy.log_std.detach().exp().cpu().tolist()
        result['training_timesteps']=model.num_timesteps
        return dict(original_start=result,pickup_probe=result)
    dump(path.with_name(path.name+'_task.json'),dict(reward=asdict(reward),sensors=asdict(sensors),rng_seed=seed,
         transitions=rollouts*64*_steps,gamma=config.gamma,environment_sha256=validation_fingerprint(config,region),observation_dimension=53+sensors.lidar_beams+int(reward.variant.startswith(("R3","R4","R5"))),action_dimension=5))
    return train(config,[],[],[phase],path,seed=seed,device=device,rollout_steps=_steps,eval_updates=8,
                 selection_seeds=[20000,20001] if smoke else list(range(20000,20020)),
                 evaluation_mode='integration_smoke' if smoke else 'curriculum',environment_factory=factory,
                 evaluation_factory=assess,diagnostics_factory=TransportDiagnostics,sde_freq=sde_freq)


def paired_validation(config,region,witnesses,reward,sensors,device,*,modes=None):
    w=next(x for x in witnesses if x['seed']==90016)
    traces={}
    modes=modes or ('stop','approach_only','entry_attempt','hold_stop','goal','collision','side','forced_drop','reverse_goal')
    for mode in modes:
        e=TransportEnv(config,1,device,region,reward,sensors,auto_reset=False,evaluation=True,capture_trace=True)
        e._validation_drop=False
        try:
            e._reset_indices([0],[w['seed']])
            actions=w['replay_actions']
            replay=dict(w,replay_actions=actions[:-7] if mode=='approach_only' else actions[:-2] if mode=='entry_attempt' else actions)
            behavior={'hold_stop':'stop','approach_only':'stop','entry_attempt':'stop','forced_drop':'drop'}.get(mode,mode)
            initial=e.observation()[0].cpu().tolist()
            trace=rollout(e,action_controller(behavior,None if mode in ('stop','collision','side') else replay),config.gamma)
            traces[mode]=dict(initial=initial,end=trace[-1]['reason'],
                discounted=trace[0]['discounted_return_to_go'], trace=trace)
            print(reward.variant,mode,traces[mode]['end'],traces[mode]['discounted'],flush=True)
        finally:
            e.close()
    reference=traces['stop']['initial']
    assert all(t['initial']==reference for t in traces.values())
    return traces


def detector_validation(config,region,witnesses,device):
    result={}
    for mode in ('single','dual'):
        report=validate(config,region,witnesses,device,Reward(),Sensors(ir_mode=mode))
        events=[]
        for name,case in report['cases'].items():
            seq=case['trace']
            truth=next((q for q in seq if q['truth_held']),None)
            inferred=next((q for q in seq if q['sensor_grasp']),None)
            events.append(dict(case=name,truth=bool(truth),inferred=bool(inferred),
                delay_s=(inferred['duration_s']-truth['duration_s']) if truth and inferred else None,
                premature_release=any(x['sensor_grasp_ever'] and x['truth_held'] and not x['sensor_grasp'] for x in seq),
                false_success=case['end']=='success' and not case['truth_goal']))
        result[mode]=dict(metrics=estimator_metrics(report),events=events)
    return result
