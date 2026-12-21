"""Torch rollout storage and standard clipped PPO. Reuse SB3 policy definitions."""
from dataclasses import dataclass
import torch
from stable_baselines3.common.policies import ActorCriticPolicy


@dataclass
class Config:
    steps: int
    batch: int
    epochs: int
    lr: float
    gamma: float
    clip: float
    network: list
    mode: str
    gae: float = .95


def policy_for(env, config, device):
    return ActorCriticPolicy(
        env.observation_space, env.action_space, lambda _: config.lr,
        net_arch=dict(pi=config.network, vf=config.network),
        activation_fn=torch.nn.LeakyReLU if config.mode == 'A' else torch.nn.Tanh,
    ).to(device)


def gae(reward, value, next_value, terminated, truncated, gamma, lam):
    advantages = torch.empty_like(value)
    acc = torch.zeros_like(value[0])
    for t in reversed(range(len(value))):
        delta = reward[t] + gamma * next_value[t] * (~terminated[t]) - value[t]
        acc = delta + gamma * lam * (~(terminated[t] | truncated[t])) * acc
        advantages[t] = acc
    return advantages, advantages + value


def loss(policy, obs, raw_action, old_logp, advantage, returns, clip, *, return_log_ratio=False):
    values, logp, entropy = policy.evaluate_actions(obs, raw_action)
    if len(advantage) > 1:
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    log_ratio = logp - old_logp
    ratio = log_ratio.exp()
    policy_loss = -torch.minimum(ratio * advantage, ratio.clamp(1-clip, 1+clip) * advantage).mean()
    value_loss = (returns - values.flatten()).square().mean()
    result = (policy_loss, value_loss, ratio, entropy)
    return (*result, log_ratio.detach()) if return_log_ratio else result


class Trainer:
    def __init__(self, env, config, device, seed):
        self.env, self.config, self.device = env, config, torch.device(device)
        torch.manual_seed(seed)
        self.policy = policy_for(env, config, self.device)
        self.obs = env.reset(seed)
        self.steps = self.rollouts = 0
        self.window = []
        self.level = .1 if config.mode == 'A' else 1.

    @torch.no_grad()
    def collect(self):
        if getattr(self.env.env,'execution_backend','EAGER')=='FULL_GRAPH':
            if not hasattr(self,'rollout_graph'):
                self.rollout_graph=RolloutGraph(self)
            return self.rollout_graph.collect()
        cfg, env = self.config, self.env
        device = self.device
        t, n = cfg.steps, env.num_envs
        shapes = {'obs': (t, n, *env.observation_space.shape),
                  'action': (t, n, *env.action_space.shape)}
        float_fields = ('reward', 'value', 'logp', 'next_value')
        shapes.update({key: (t,n) for key in float_fields})
        if not hasattr(self,'rollout_storage'):
            self.rollout_storage={key: torch.empty(shape,device=device) for key,shape in shapes.items()}
            for key in ('terminated','truncated'):
                self.rollout_storage[key]=torch.empty((t,n),device=device,dtype=torch.bool)
        storage=self.rollout_storage
        self.policy.set_training_mode(False)
        episodes = []
        for i in range(t):
            obs = self.obs.to(device, dtype=torch.float32)
            action, value, logp = self.policy(obs)
            future = env.step(action.clamp(-1, 1))
            self.obs, reward, terminated, truncated, final_obs, rows = future
            next_value = self.policy.predict_values(final_obs.to(device)).flatten()
            for key, data in zip(
                ('obs','action','value','logp','reward','terminated','truncated','next_value'),
                (obs,action,value.flatten(),logp,reward,terminated,truncated,next_value),
            ):
                storage[key][i].copy_(data)
            self.steps += n
            episodes.extend(dict(row, steps=self.steps, level=self.level) for row in rows)
        if getattr(env.env,'execution_backend','EAGER')=='FUSED':
            advantage,returns=triton_gae(storage,cfg.gamma,cfg.gae)
        else:
            advantage, returns = gae(
            *(storage[k] for k in ('reward','value','next_value','terminated','truncated')),
            cfg.gamma, cfg.gae,
        )
        self.rollouts += 1
        if cfg.mode == 'A':
            self.window.extend(episodes)
            if self.rollouts % 50 == 0:
                size = len(self.window)
                if size >= 20 and sum(r['success'] for r in self.window)/size >= .85 and sum(r['pickup'] for r in self.window)/size >= .9:
                    self.level = min(1., self.level + .01)
                    env.set_level(self.level)
                self.window.clear()
        return storage, advantage, returns, episodes

    def update(self, storage, advantage, returns):
        cfg = self.config
        self.policy.set_training_mode(True)
        obs, actions, logp = (storage[k].flatten(0, 1) for k in ('obs','action','logp'))
        adv, ret = advantage.flatten(), returns.flatten()
        optimizer = self.policy.optimizer
        for _ in range(cfg.epochs):
            for idx in torch.randperm(len(obs), device=obs.device).split(cfg.batch):
                p, v, _, _ = loss(self.policy, obs[idx], actions[idx], logp[idx], adv[idx], ret[idx], cfg.clip)
                optimizer.zero_grad()
                (p + .5*v).backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), .5)
                optimizer.step()

    def checkpoint(self, path):
        torch.save(dict(policy=self.policy.state_dict(), optimizer=self.policy.optimizer.state_dict(),
                        steps=self.steps, rollouts=self.rollouts, level=self.level, window=self.window,
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else None,
                        config=vars(self.config), backend=self.env.backend,
                        environment=None), path)

"""PPO adapter, device validation, checkpoints and evaluation."""
from pathlib import Path
from time import perf_counter
import json
import os
import torch


class PPOEnvironment:
    def __init__(self,env):
        self.env=env
        self.num_envs,self.action_space,self.observation_space=env.num_envs,env.action_space,env.observation_space
        self.stats=torch.zeros(10+1+6+5,device=env.device,dtype=torch.float64)
        env=self.env
        self.reason_categories=torch.arange(10,device=env.device)
        self.grasp_categories=torch.arange(5,device=env.device)
        self.speed_bins=torch.tensor([.05,.2,.5,.8],device=env.device,dtype=torch.float64)
        self.audit_events=False
        self.audit_physics=False
        self._init_rollout_buffers()
        self.begin_rollout()

    def _init_rollout_buffers(self):
        env=self.env
        self.stats.zero_()
        self.arm_counts=torch.zeros(4,device=env.device,dtype=torch.long)
        self.arm_errors=torch.zeros(3,device=env.device,dtype=torch.float64)
        self.histogram=torch.zeros(5,device=env.device,dtype=torch.long)
        self.events=torch.zeros(6,device=env.device,dtype=torch.long)
        self.fault_code=torch.zeros(env.num_envs,device=env.device,dtype=torch.long)
        self.fault_step=torch.full_like(self.fault_code,-1)
        self.fault_action=torch.zeros(env.num_envs,*env.action_space.shape,device=env.device)
        self.before_fault=capture(env)
        self.after_fault=capture(env)
        self.grasp_speed_sum=env.drive.time.new_zeros(())
        self.minimum_speed=env.drive.time.new_full((),float('inf'))
        self.negative_speed_substeps=torch.zeros((),device=env.device,dtype=torch.long)
        self.gripper_counts=torch.zeros(2,device=env.device,dtype=torch.long)

    def begin_rollout(self):
        self.stats.zero_()
        for name in ('arm_counts','arm_errors','histogram','events','fault_code',
                     'fault_action','grasp_speed_sum','negative_speed_substeps','gripper_counts'):
            getattr(self,name).zero_()
        self.fault_step.fill_(-1)
        self.minimum_speed.fill_(float('inf'))
        self.rollout_start=capture(self.env)
        self.rollout_rng=self.env.generator.get_state()
        for group,values in self.rollout_start.items():
            for key,value in values.items():
                self.before_fault[group][key].copy_(value)
                self.after_fault[group][key].copy_(value)
        self.index=0

    def reset(self,seed):
        return self.env.reset(seed=seed)

    def step(self,action):
        prior=capture(self.env)
        obs,reward,term,trunc,final,extras=self.env.step(action,record_fault=True)
        done=term|trunc
        reason=extras['reason']
        self.minimum_speed.copy_(torch.minimum(self.minimum_speed,extras['min_speed'].amin()))
        self.negative_speed_substeps+=extras['negative_speed_substeps'].sum()
        self.grasp_speed_sum+=torch.where(extras['new_normal_grasp'],extras['pick_speed'],0.).sum()
        self.gripper_counts+=torch.stack((extras['automatic_closure_starts'].sum(),
                                          extras['new_normal_grasp'].sum()))
        self.stats[:10]+=(reason[:,None]==self.reason_categories).mul(done[:,None]).sum(0)
        self.stats[10]+=(extras['grasped']&done).sum()
        self.stats[11:17]+=(extras['components']*done[:,None]).sum(0)
        self.stats[17:]+=torch.stack([done.sum(),(extras['episode_return']*done).sum(),
            (extras['time']*done).sum(),(extras['stopped_seconds']*done).sum(),
            (extras['episode_steps']*done).sum()])
        self.arm_counts+=extras['arm_counts']
        self.arm_errors.copy_(torch.maximum(self.arm_errors,extras['arm_errors']))
        speeds=torch.bucketize(extras['pick_speed'].abs(),self.speed_bins,right=True)
        self.histogram+=(speeds[:,None]==self.grasp_categories).mul(extras['new_normal_grasp'][:,None]).sum(0)
        after=extras['collision_after_grasp']
        self.events+=torch.stack((((reason==1)&~after).sum(),after.sum(),
            ((reason==4)&extras['phase']).sum(),((reason==6)&extras['phase']).sum(),
            extras['grasp_with_unsafe'].sum(),
            extras['reset_failed'].sum()+((reason==9)&(self.index==0)).sum()))
        finite=obs.isfinite().all(-1)&final.isfinite().all(-1)&reward.isfinite()
        code=torch.where(reason>=7,reason,torch.where(extras['reset_failed'],9,torch.where(finite,0,10)))
        code=torch.where(extras['negative_speed_substeps']>0,10,code)
        first=(code!=0)&(self.fault_code==0)
        for target,source in ((self.before_fault,prior),(self.after_fault,extras['before_reset'])):
            for group in target:
                for key,value in source[group].items():
                    mask=first.reshape(-1,*([1]*(value.ndim-1)))
                    buf=target[group][key]
                    buf.copy_(torch.where(mask,value,buf))
        self.fault_code.copy_(torch.where(first,code,self.fault_code))
        self.fault_step.copy_(torch.where(first,self.index,self.fault_step))
        self.fault_action.copy_(torch.where(first[:,None],action,self.fault_action))
        if self.audit_events:
            self.last_event=torch.stack(tuple(x.to(torch.float64) for x in (
                done,reason,extras['new_normal_grasp'],extras['grasped'],after,extras['phase'],
                extras['pick_speed'],extras['stopped_seconds'],extras['time'],code,
                extras['reset_failed'])),dim=-1)
        if self.audit_physics:
            self.last_physics=physics_snapshot(self.env,extras['before_reset'],final,obs)
        self.index=self.index+1
        return obs,reward,term,trunc,final,[]

    def diagnostics(self):
        attempted,projected,brake,infeasible=self.arm_counts.cpu().tolist()
        stats=self.stats.cpu().tolist()
        events=self.events.cpu().tolist()
        normal_completed=int(stats[10])
        closure_count,grasp_count=self.gripper_counts.cpu().tolist()
        return dict(minimum_speed_m_s=float(self.minimum_speed),negative_speed_substeps=int(self.negative_speed_substeps),automatic_closure_starts=closure_count,normal_grasp_starts=grasp_count,
            arm_attempts=attempted,arm_projection_fraction=projected/attempted if attempted else None,
            saved_brake_fraction=brake/attempted if attempted else None,arm_infeasible=infeasible,
            arm_max_violation=dict(zip(('position_rad','velocity_rad_s','acceleration_rad_s2'),
                                       self.arm_errors.cpu().tolist())),
            reset_candidate_limit=events[5],finger_sweep_limit=int(stats[8]),
            normal_grasp_abs_speed_histogram=self.histogram.cpu().tolist(),
            speed_bin_lower_bounds_m_s=[0,.05,.2,.5,.8],
            collisions_before_grasp=events[0],collisions_after_grasp=events[1],
            lost_after_grasp=events[2],timeout_after_grasp=events[3],grasp_with_unsafe=events[4],
            conditional_retreat_success=stats[5]/normal_completed
                if self.env.mode.startswith('C_IR_AUTO_FORWARD') and normal_completed else None)

    def save_fault(self,trainer,out,storage):
        idx=torch.nonzero(self.fault_code,as_tuple=True)[0]
        def selected(state):
            return {g:{k:x[idx].cpu() for k,x in group.items()} for g,group in state.items()}
        torch.save(dict(lanes=idx.cpu(),reason_codes=self.fault_code[idx].cpu(),
            reasons=(*self.env.REASONS,'nonfinite_environment_io'),
            control_step=self.fault_step[idx].cpu(),
            transition=trainer.steps-self.index*self.num_envs+self.fault_step[idx].cpu()*self.num_envs+idx.cpu()+1,
            action=self.fault_action[idx].cpu(),before=selected(self.before_fault),
            before_reset=selected(self.after_fault),rollout_initial_state=self.rollout_start,
            rollout_initial_generator=self.rollout_rng,
            rollout_actions=storage['action'].clamp(-1,1).cpu(),
            physics_settings=vars(self.env.c),retreat_settings=vars(self.env.retreat),
            mode=self.env.mode,ppo_settings=vars(trainer.config)),out/'fault_replay.pt')
        checkpoint(trainer,out/'diagnostic_stop.pt')


class LoggedTrainer(Trainer):
    def update(self, storage, advantage, returns):
        cfg=self.config
        self.policy.set_training_mode(True)
        obs,actions,old=(storage[k].flatten(0,1) for k in ('obs','action','logp'))
        adv,ret=advantage.flatten(),returns.flatten()
        optimizer=self.policy.optimizer
        graph=getattr(self,'graph_optimizer',None)
        if graph is not None:
            source=(obs,actions,old,adv,ret)
            if not hasattr(self,'optimizer_data'):
                self.optimizer_data=tuple(x.clone() for x in source)
            else:
                for dst,src in zip(self.optimizer_data,source):
                    dst.copy_(src)
        sums=obs.new_zeros(5)
        for _ in range(cfg.epochs):
            for idx in torch.randperm(len(obs),device=obs.device).split(cfg.batch):
                if graph is None:
                    sums+=optimizer_minibatch(self,(obs[idx],actions[idx],old[idx],adv[idx],ret[idx]))
                else:
                    sums+=optimizer_minibatch(self,None,indices=idx)
        variance=ret.var(unbiased=False)
        ev=torch.where(variance>0,1-(ret-storage['value'].flatten()).var(unbiased=False)/variance,0.)
        return torch.cat((sums/(cfg.epochs*((len(obs)+cfg.batch-1)//cfg.batch)),ev[None]))


ENV_FIELDS=('opening','object_pose','attached_pose','grasp_base','pick_speed','pick_omega',
            'pick_time','phi','episode_return','elapsed_stop','episode_steps','episode_components',
            'reason','invalid_total','projection_total','entry','departing','grasped','normal_grasp','phase','automatic_closure_count',
            'closing_prev','ir_broken','approach_phi')
DRIVE_FIELDS=('pose','wheels','velocity','time')
ARM_FIELDS=('q','full','velocity','acceleration','brake_origin','brake_velocity',
            'brake_length','brake_dt','brake_age','brake_ready')


def capture(env):
    return {key:{n:getattr(obj,n).clone() for n in names}
            for key,obj,names in (('env',env,ENV_FIELDS),('drive',env.drive,DRIVE_FIELDS),
                                  ('arm',env.arm,ARM_FIELDS))}


def restore(env,state):
    for key,obj in (('env',env),('drive',env.drive),('arm',env.arm)):
        for name,value in state[key].items():
            setattr(obj,name,value.to(env.device).clone())


TRAINING_PRESETS = {
    'STANDARD': (64,200),
    'FAST': (256,50),
    'THROUGHPUT': (1024,50),
    'THROUGHPUT2048': (2048,50),
    'THROUGHPUT4096': (4096,50),
    'THROUGHPUT8192': (8192,50),
    'THROUGHPUT16384': (16384,50),
    'FAST256': (256,50),
    'FAST512': (512,25),
}


def preset_settings(name):
    from dataclasses import replace
    if name not in TRAINING_PRESETS:
        raise ValueError(f'Unknown TRAINING_PRESET: {name}')
    lanes,steps=TRAINING_PRESETS[name]
    return lanes,replace(standard_ppo(),steps=steps,batch=1024 if name.startswith('THROUGHPUT') else 200)


def rollout_settings(trainer):
    n,steps=trainer.env.num_envs,trainer.config.steps
    matching=next((name for name,shape in TRAINING_PRESETS.items() if shape==(n,steps)),None)
    minibatches=math.ceil(n*steps/trainer.config.batch)
    return dict(training_preset=matching,num_envs=n,rollout_steps=steps,rollout_size=n*steps,
                minibatches_per_epoch=minibatches,optimizer_updates_per_rollout=minibatches*trainer.config.epochs)


def checkpoint(trainer,path):
    env=trainer.env.env
    tmp=path.with_suffix('.tmp')
    torch.save(dict(model=trainer.policy.state_dict(),optimizer=trainer.policy.optimizer.state_dict(),
                    steps=trainer.steps,rollouts=trainer.rollouts,
                    physics=capture(env),generator=env.generator.get_state(),rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if env.device.type=='cuda' else None,
                    settings=vars(trainer.config),mode=env.mode,lanes=env.num_envs,backend=getattr(env,'execution_backend','EAGER'),
                    rollout_settings=rollout_settings(trainer)),tmp)
    os.replace(tmp,path)


def load_checkpoint(trainer,path):
    env=trainer.env.env
    data=torch.load(path,map_location='cpu',weights_only=True)
    actual=rollout_settings(trainer)
    saved=data.get('rollout_settings',dict(num_envs=data['lanes'],rollout_steps=data['settings']['steps']))
    if ((data['settings'],data['mode'],data['lanes'])!=(vars(trainer.config),env.mode,env.num_envs)
            or any(actual.get(key)!=value for key,value in saved.items())):
        raise ValueError(f'Checkpoint settings do not match: saved {saved}, selected {actual}')
    trainer.policy.load_state_dict(data['model'])
    trainer.policy.optimizer.load_state_dict(data['optimizer'])
    restore(env,data['physics'])
    env.generator.set_state(data['generator'])
    torch.set_rng_state(data['rng'])
    if env.device.type=='cuda' and data['cuda_rng'] is not None:
        torch.cuda.set_rng_state_all(data['cuda_rng'])
    trainer.obs=env.observe()
    trainer.steps,trainer.rollouts=data['steps'],data['rollouts']


def standard_ppo():
    return Config(steps=200,batch=200,epochs=10,lr=5e-5,gamma=.99,
                  clip=.3,network=[256,256],mode='C',gae=.95)


def sync(device):
    if torch.device(device).type=='cuda':
        torch.cuda.synchronize(device)


def run_training(ctx,out):
    device=ctx['DEVICE']
    if torch.device(device).type!='cuda' or not torch.cuda.is_available():
        raise RuntimeError('GPU本学習にはCUDAが必要です')
    if not ctx.get('CUDA_VALIDATED'):
        raise RuntimeError('CUDA検証セルを先に実行してください')
    if not ctx.get('STANDARD_STATISTICS_PASSED'):
        raise RuntimeError('通常サイズのCUDA統計照合を先に通過してください')
    if not ctx.get('TRAINING_SMOKE_PASSED'):
        raise RuntimeError('学習構成の短縮CUDA検証を先に通過してください')
    n,ppo_config=preset_settings(ctx['TRAINING_PRESET'])
    env=ctx['make_batch'](n,device,ctx['TASK_MODE'],ctx['SEED'])
    trainer=LoggedTrainer(PPOEnvironment(env),ppo_config,device,ctx['SEED'])
    backend=ctx.get('SELECTED_BACKEND','EAGER')
    if ctx['RESUME_TRAINING']:
        load_checkpoint(trainer,Path(ctx['CHECKPOINT_PATH']))
    enable_backend(env,backend)
    enable_optimizer(trainer,backend)
    next_save=((trainer.steps//100000)+1)*100000
    next_eval=((trainer.steps//250000)+1)*250000
    device_metadata=dict(torch=str(torch.__version__),device=device,gpu=torch.cuda.get_device_name(device),
                         cuda=torch.version.cuda,task=env.mode,num_envs=n,ppo=vars(trainer.config),
                         seed=ctx['SEED'],budget=ctx['TOTAL_TIMESTEPS'],retreat=vars(env.retreat))
    layout=rollout_settings(trainer)
    device_metadata.update(layout,backend=backend)
    (out/'settings.json').write_text(json.dumps(device_metadata,indent=2))
    wall_start=perf_counter()
    with (out/'learning.jsonl').open('a') as log:
        while trainer.steps<ctx['TOTAL_TIMESTEPS']:
            trainer.env.begin_rollout()
            t0=perf_counter()
            storage,adv,ret,_=trainer.collect()
            sync(device)
            collect=perf_counter()-t0
            stats=trainer.env.stats.cpu().tolist()
            diagnostics=trainer.env.diagnostics()
            if bool(trainer.env.fault_code.any()):
                trainer.env.save_fault(trainer,out,storage)
                (out/'fault_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
                raise RuntimeError(f'Invalid environment rollout: see {out}/fault_replay.pt')
            if not all(bool(x.isfinite().all()) for x in (*storage.values(),adv,ret)):
                trainer.env.save_fault(trainer,out,storage)
                raise RuntimeError(f'Nonfinite PPO inputs: see {out}/fault_replay.pt')
            try:
                check_rollout_statistics(trainer.env,storage)
            except RuntimeError:
                trainer.env.save_fault(trainer,out,storage)
                (out/'fault_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
                raise
            update_start=perf_counter()
            metrics=trainer.update(storage,adv,ret).detach().cpu().tolist()
            update_seconds=perf_counter()-update_start
            if not all(math.isfinite(x) for x in metrics):
                checkpoint(trainer,out/'diagnostic_stop.pt')
                raise RuntimeError(f'Invalid environment/optimizer rollout: {stats[:10]}, {metrics}')
            trainer.env.stats.zero_()
            elapsed=perf_counter()-t0
            rate=n*trainer.config.steps/elapsed
            row=dict(zip(('policy_loss','value_loss','entropy','kl','clip_fraction','explained_variance'),metrics))
            row.update(steps=trainer.steps,seconds=elapsed,collect_seconds=collect,
                       transitions_per_second=rate,episode_counts=stats[:10],grasp_count=stats[10],
                       component_sums=stats[11:17],episode_sums=stats[17:],
                       gpu_memory_bytes=torch.cuda.max_memory_allocated(device), diagnostics=diagnostics)
            row.update(layout,backend=backend,update_seconds=update_seconds,wall_seconds=perf_counter()-wall_start,ppo_updates=trainer.rollouts,
                       optimizer_updates=trainer.rollouts*layout['optimizer_updates_per_rollout'])
            completed=int(stats[17])
            starts=diagnostics['normal_grasp_starts']
            row.update(eta_seconds=max(0,ctx['TOTAL_TIMESTEPS']-trainer.steps)/rate,
                       completed_episodes=completed,
                       grasp_rate=stats[10]/completed if completed else None,
                       retreat_success_rate=stats[5]/completed if completed else None,
                       mean_grasp_speed_m_s=float(trainer.env.grasp_speed_sum)/starts if starts else None,
                       stopped_seconds=stats[20],
                       stopped_fraction=stats[20]/stats[19] if stats[19] else None,
                       abnormal_terminations=int(sum(stats[7:10])))
            log.write(json.dumps(row)+'\n')
            log.flush()
            print(f"{trainer.steps:,}: {rate:.1f} transitions/s, ETA {max(0,ctx['TOTAL_TIMESTEPS']-trainer.steps)/rate/3600:.2f} h",flush=True)
            if trainer.steps>=next_save:
                checkpoint(trainer,out/f'checkpoint_{trainer.steps}.pt')
                next_save=((trainer.steps//100000)+1)*100000
            if trainer.steps>=next_eval:
                evaluate(ctx,trainer,out/f'evaluation_{trainer.steps}.json',20,False,False)
                next_eval=((trainer.steps//250000)+1)*250000
    checkpoint(trainer,out/'final.pt')
    return trainer


@torch.no_grad()
def evaluate(ctx,trainer,path,episodes,stochastic,video):
    env=ctx['make_batch'](1,ctx['DEVICE'],ctx['TASK_MODE'],ctx['SEED'])
    records=[]
    witnesses={}
    if not stochastic and not video:
        records=evaluate_deterministic_batch(ctx,trainer.policy,episodes)
    else:
        with torch.random.fork_rng(devices=[env.device.index or 0] if env.device.type=='cuda' else []):
            for i in range(episodes):
                seed=31000+i
                torch.manual_seed(41000+i)
                obs=env.reset(seed=seed)
                trace=[]
                speed_history=[]
                min_speed=torch.full((),float('inf'),device=env.device)
                negatives=torch.zeros((),dtype=torch.long,device=env.device)
                trainer.policy.set_training_mode(False)
                while True:
                    action,_,_=trainer.policy(obs,deterministic=not stochastic)
                    obs,_,term,trunc,_,info=env.step(action)
                    speed_history.append(info['velocity'][0].clone())
                    min_speed=torch.minimum(min_speed,info['min_speed'][0])
                    negatives+=info['negative_speed_substeps'][0]
                    if video:
                        trace.append({k:info[k][0].detach().cpu().tolist() for k in
                                      ('time','base','ee','joints','object_pose','opening','velocity','reason',
                                       'grasped','held','grasp_base','displacement','clearance','pick_speed','automatic_closure_starts')})
                    if bool((term|trunc)[0]):
                        break
                row={k:v[0].detach().cpu().tolist() for k,v in info.items()
                     if k not in ('arm_counts','arm_errors')}
                speeds=torch.stack(speed_history).cpu().tolist()
                grasp_index=round(row['pick_time']/env.c.dt)-1
                delta=None
                if row['grasped'] and 0<=grasp_index<len(speeds)-1:
                    delta=row['pick_speed']-speeds[grasp_index+1][0]
                row.update(seed=seed,deterministic=not stochastic,velocity_history=speeds,
                           minimum_speed_m_s=float(min_speed),negative_speed_substeps=int(negatives),
                           grasp_to_next_control_speed_reduction_m_s=delta)
                row['outcome']=env.REASONS[row['reason']]
                row['grasp_motion']=('moving' if abs(row['pick_speed'])>=.05 else 'stopped') if row['grasped'] else None
                row['retreat_success']=env.mode.startswith('C_IR_AUTO_FORWARD') and row['reason']==5
                records.append(row)
                if video:
                    category=(row['outcome'],row['grasp_motion'],row['collision_after_grasp'])
                    if category not in witnesses:
                        witnesses[category]=seed
                        folder=path.parent/'witnesses'
                        folder.mkdir(exist_ok=True)
                        stem=f'{"sample" if stochastic else "det"}_{row["outcome"]}_{seed}'
                        (folder/(stem+'.json')).write_text(json.dumps(trace))
                        render_trace(env,trace,folder/(stem+'.mp4'))
    grasps=[r for r in records if r['grasped']]
    success=sum(r['reason']==5 for r in records)
    result=dict(episodes=records,grasp_count=len(grasps),success_count=success,
                automatic_closure_starts=sum(r['automatic_closure_count'] for r in records),
                normal_grasp_speeds_m_s=[r['pick_speed'] for r in grasps],
                stopped_grasp_count=sum(r['grasp_motion']=='stopped' for r in records),
                moving_grasp_count=sum(r['grasp_motion']=='moving' for r in records),
                post_grasp_body_collision_count=sum(r['collision_after_grasp'] for r in records),
                retreat_success_count=sum(r['retreat_success'] for r in records),
                conditional_success=success/len(grasps) if grasps and env.mode.startswith('C_IR_AUTO_FORWARD') else None,
                grasp_speed_abs_histogram=np.histogram([abs(r['pick_speed']) for r in grasps],
                                                       bins=[0,.05,.2,.5,.8,np.inf])[0].tolist())
    path.write_text(json.dumps(result,indent=2))
    return result

def plot_learning(out):
    import matplotlib.pyplot as plt
    path=out/'learning.jsonl'
    if not path.exists():
        return
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    window=[]
    for start in range(0,len(rows),20):
        chunk=rows[start:start+20]
        count=sum(r['episode_sums'][0] for r in chunk)
        if count:
            window.append((chunk[-1]['steps'],sum(r['grasp_count'] for r in chunk)/count,
                           sum(r['episode_counts'][5] for r in chunk)/count))
    fig,ax=plt.subplots()
    if window:
        x,y,z=np.asarray(window).T
        ax.plot(x,y,label='training normal grasp')
        ax.plot(x,z,label='training success')
    for point in sorted(out.glob('evaluation_[0-9]*.json')):
        v=json.loads(point.read_text())
        ax.scatter(int(point.stem.split('_')[-1]),v['success_count']/len(v['episodes']),color='black')
    ax.set(xlabel='transitions',ylabel='episode fraction')
    if window:
        ax.legend()
    fig.savefig(out/'learning_curve.png',dpi=140)
    plt.close(fig)


def measure_rollout(ctx,n,steps,*,update,save_dir=None):
    """Fresh policy and optimizer for each measurement configuration."""
    from dataclasses import replace
    device=ctx['DEVICE']
    env=ctx['make_batch'](n,device,ctx['TASK_MODE'],ctx['SEED'])
    settings=replace(standard_ppo(),steps=steps)
    trainer=LoggedTrainer(PPOEnvironment(env),settings,device,ctx['SEED'])
    trainer.env.begin_rollout()
    sync(device)
    if env.device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    start=perf_counter()
    storage,adv,ret,_=trainer.collect()
    sync(device)
    collected=perf_counter()
    finite={name:bool(x.isfinite().all()) for name,x in
            dict(observation=storage['obs'],reward=storage['reward'],advantage=adv,
                 returns=ret,actions=storage['action'],log_probability=storage['logp'],
                 terminal_value=storage['next_value'],value=storage['value']).items()}
    abnormalities=int((trainer.env.fault_code!=0).sum())
    updated=False
    metrics=None
    update_started=perf_counter()
    if update and all(finite.values()) and not abnormalities:
        metrics=trainer.update(storage,adv,ret)
        updated=True
    sync(device)
    finished=perf_counter()
    if updated:
        finite.update(parameters=all(bool(p.detach().isfinite().all()) for p in trainer.policy.parameters()),
                      optimizer_metrics=bool(metrics.isfinite().all()))
    if abnormalities and save_dir is not None:
        save_dir.mkdir(parents=True,exist_ok=True)
        trainer.env.save_fault(trainer,save_dir,storage)
    batches=math.ceil(n*steps/settings.batch)
    return dict(lanes=n,rollout_steps=steps,rollout_size=n*steps,minibatch_size=settings.batch,
                minibatches_per_epoch=batches,epochs=settings.epochs,
                optimizer_minibatches=batches*settings.epochs if updated else 0,
                finite=finite,environment_fault_lanes=abnormalities,ppo_updated=updated,
                collect_s=collected-start,
                training_tps=n*steps/((collected-start)+(finished-update_started))
                    if updated else None,
                update_s=finished-update_started if updated else None,
                gpu_memory_peak_bytes=torch.cuda.max_memory_allocated(device)
                    if env.device.type=='cuda' else None,diagnostics=trainer.env.diagnostics())


def profile_cuda(ctx,path):
    device=ctx['DEVICE']
    env=ctx['make_batch'](64,device,ctx['TASK_MODE'],ctx['SEED'])
    action=torch.zeros((64,4),dtype=torch.float32,device=device)
    adapter=PPOEnvironment(env)
    adapter.step(action)
    adapter.begin_rollout()
    sync(device)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                             torch.profiler.ProfilerActivity.CUDA]) as profiler:
        for _ in range(3):
            adapter.step(action)
        sync(device)
    profiler.export_chrome_trace(str(path))
    return {'trace':path.name,'steps':3,'lanes':64}

"""A full rollout is one driver graph launch, with one reusable child per tick."""
import ctypes
from contextlib import contextmanager


class RepeatedCudaGraph:
    def __init__(self, child_graph, steps):
        self.driver=ctypes.CDLL('libcuda.so.1')
        self.graph=ctypes.c_void_p()
        self.executable=ctypes.c_void_p()
        ptr=ctypes.c_void_p
        size=ctypes.c_size_t
        self._call('cuGraphCreate',[ctypes.POINTER(ptr),ctypes.c_uint],
                   ctypes.byref(self.graph),0)
        try:
            previous=None
            for _ in range(steps):
                node=ptr()
                self._call('cuGraphAddChildGraphNode',
                           [ctypes.POINTER(ptr),ptr,ctypes.POINTER(ptr),size,ptr],
                           ctypes.byref(node),self.graph,
                           ctypes.byref(previous) if previous is not None else None,
                           int(previous is not None),ptr(child_graph))
                previous=node
            self._call('cuGraphInstantiateWithFlags',[ctypes.POINTER(ptr),ptr,ctypes.c_ulonglong],
                       ctypes.byref(self.executable),self.graph,0)
        except BaseException:
            self.close()
            raise

    def _call(self,name,types,*args):
        fn=getattr(self.driver,name)
        fn.argtypes=types
        fn.restype=ctypes.c_int
        result=fn(*args)
        if result:
            raise RuntimeError(f'{name} failed with CUDA driver error {result}')

    def launch(self,stream):
        ptr=ctypes.c_void_p
        self._call('cuGraphLaunch',[ptr,ptr],self.executable,ptr(stream.cuda_stream))

    def close(self):
        ptr=ctypes.c_void_p
        if self.executable:
            self._call('cuGraphExecDestroy',[ptr],self.executable)
            self.executable=ptr()
        if self.graph:
            self._call('cuGraphDestroy',[ptr],self.graph)
            self.graph=ptr()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class RolloutGraph:
    ADAPTER_FIELDS=('stats','arm_counts','arm_errors','histogram','events',
                    'fault_code','fault_step','fault_action','gripper_counts',
                    'minimum_speed','negative_speed_substeps','grasp_speed_sum')

    def __init__(self,trainer):
        self.trainer=trainer
        self.adapter=trainer.env
        self.env=self.adapter.env
        device=trainer.device
        steps=trainer.config.steps
        lanes=self.env.num_envs
        self.policy_noise=torch.empty((steps,lanes,*self.env.action_space.shape),device=device)
        self.reset_noise=torch.empty((steps,lanes,32,6),device=device,dtype=torch.float64)
        self.index=torch.zeros(1,device=device,dtype=torch.long)
        self.observation=trainer.obs.clone()
        self.storage={
            'obs':torch.empty((steps,*trainer.obs.shape),device=device),
            'action':torch.empty_like(self.policy_noise),
        }
        for key in ('reward','value','logp','next_value','terminated','truncated'):
            self.storage[key]=torch.empty((steps,lanes),device=device,
                dtype=torch.bool if key in ('terminated','truncated') else torch.float32)
        self.event_tape=(torch.empty((steps,lanes,len(TRACE_NAMES)),device=device,dtype=torch.float64)
                         if self.adapter.audit_events else None)
        self.physics_tape={}
        if self.adapter.audit_physics:
            layout=physics_snapshot(self.env,capture(self.env),trainer.obs,trainer.obs)
            self.physics_tape={name:torch.empty((steps,*value.shape),device=device,dtype=value.dtype)
                               for name,value in layout.items()}
        self.slots=state_slots(self.env)+[(self.adapter,k) for k in self.ADAPTER_FIELDS]
        self.inputs=[getattr(obj,key).clone() for obj,key in self.slots]
        self.diagnostics={name:clone_tree(getattr(self.adapter,name))
                          for name in ('before_fault','after_fault')}
        self.graph=None
        self.forced_actions=None

    @contextmanager
    def bound_state(self):
        original=[getattr(obj,key) for obj,key in self.slots]
        diagnostics={name:getattr(self.adapter,name) for name in self.diagnostics}
        original_index=self.adapter.index
        for (obj,key),value in zip(self.slots,self.inputs):
            setattr(obj,key,value)
        for name,value in self.diagnostics.items():
            setattr(self.adapter,name,{g:dict(row) for g,row in value.items()})
        self.adapter.index=self.index.reshape(())
        try:
            yield
        finally:
            self.env.rollout_reset_noise=None
            for (obj,key),value in zip(self.slots,original):
                setattr(obj,key,value)
            for name,value in diagnostics.items():
                setattr(self.adapter,name,value)
            self.adapter.index=original_index

    def tick(self):
        trainer=self.trainer
        obs=self.observation
        noise=torch.index_select(self.policy_noise,0,self.index)[0]
        self.env.rollout_reset_noise=torch.index_select(self.reset_noise,0,self.index)[0]
        policy=trainer.policy
        latent_pi,latent_vf=policy.mlp_extractor(policy.extract_features(obs))
        mean=policy.action_net(latent_pi)
        std=policy.log_std.exp()
        action=mean+std*noise
        if self.forced_actions is not None:
            action=torch.index_select(self.forced_actions,0,self.index)[0]
        logp=(-(action-mean).square()/(2*std.square())-policy.log_std
              -math.log(math.sqrt(2*math.pi))).sum(-1)
        value=policy.value_net(latent_vf).flatten()
        future,reward,terminated,truncated,terminal,_=self.adapter.step(action.clamp(-1,1))
        next_value=policy.predict_values(terminal).flatten()
        # adapter.index aliases the device counter but step advances by out-of-place addition.
        for name,val in zip(('obs','action','value','logp','reward','terminated',
                             'truncated','next_value'),
                            (obs,action,value,logp,reward,terminated,truncated,next_value)):
            self.storage[name].index_copy_(0,self.index,val.unsqueeze(0))
        if self.event_tape is not None:
            self.event_tape.index_copy_(0,self.index,self.adapter.last_event.unsqueeze(0))
        for name,buffer in self.physics_tape.items():
            buffer.index_copy_(0,self.index,self.adapter.last_physics[name].unsqueeze(0))
        self.observation.copy_(future)
        for (obj,key),dest in zip(self.slots,self.inputs):
            source=getattr(obj,key)
            if source is not dest:
                dest.copy_(source)
                setattr(obj,key,dest)
        for name,groups in self.diagnostics.items():
            source=getattr(self.adapter,name)
            for group,row in groups.items():
                for key,dest in row.items():
                    if source[group][key] is not dest:
                        dest.copy_(source[group][key])
                        source[group][key]=dest
        self.index.add_(1)
        self.adapter.index=self.index.reshape(())

    def seed_buffers(self):
        self.index.zero_()
        self.observation.copy_(self.trainer.obs)
        for (obj,key),dest in zip(self.slots,self.inputs):
            dest.copy_(getattr(obj,key))
        for name,groups in self.diagnostics.items():
            source=getattr(self.adapter,name)
            for group,row in groups.items():
                for key,dest in row.items():
                    dest.copy_(source[group][key])

    def capture(self):
        device=self.env.device
        active=torch.cuda.current_stream(device)
        stream=torch.cuda.Stream(device=device)
        stream.wait_stream(active)
        with torch.cuda.stream(stream):
            self.seed_buffers()
            with self.bound_state():
                self.tick()
        active.wait_stream(stream)
        self.seed_buffers()
        capture_started=perf_counter()
        child=torch.cuda.CUDAGraph(keep_graph=True)
        with self.bound_state(),torch.cuda.graph(child,stream=stream):
            self.tick()
        self.child=child
        with torch.cuda.device(device):
            self.graph=RepeatedCudaGraph(child.raw_cuda_graph(),self.trainer.config.steps)
        self.capture_seconds=perf_counter()-capture_started

    @torch.no_grad()
    def collect(self, *, policy_noise=None, reset_noise=None, capture=True, states=None):
        trainer=self.trainer
        device=self.env.device
        trainer.policy.set_training_mode(False)
        if policy_noise is None:
            self.policy_noise.normal_()
        else:
            self.policy_noise.copy_(policy_noise)
        if reset_noise is None:
            self.reset_noise.uniform_(-1.,1.,generator=self.env.generator)
        else:
            self.reset_noise.copy_(reset_noise)
        if capture and self.graph is None:
            self.capture()
        self.seed_buffers()
        if capture:
            self.graph.launch(torch.cuda.current_stream(device))
        else:
            with self.bound_state():
                for _ in range(trainer.config.steps):
                    if states is not None:
                        # Reference state before each step, for the one-step check.
                        states.append((reference_snapshot(self.env),self.observation.clone()))
                    self.tick()
        for (obj,key),value in zip(self.slots,self.inputs):
            getattr(obj,key).copy_(value)
        for name,groups in self.diagnostics.items():
            target=getattr(self.adapter,name)
            for group,row in groups.items():
                for key,val in row.items():
                    target[group][key].copy_(val)
        trainer.obs.copy_(self.observation)
        trainer.steps+=trainer.config.steps*self.env.num_envs
        trainer.rollouts+=1
        self.adapter.index=trainer.config.steps
        adv,ret=triton_gae(self.storage,trainer.config.gamma,trainer.config.gae) if capture else gae(
            *(self.storage[k] for k in ('reward','value','next_value','terminated','truncated')),
            trainer.config.gamma,trainer.config.gae)
        return self.storage,adv,ret,[]

@torch.no_grad()
def evaluate_deterministic_batch(ctx,policy,episodes):
    """Use the original seed-to-initial-state mapping, with parallel rollouts."""
    device=ctx['DEVICE']
    make=ctx['make_batch']
    mode=ctx['TASK_MODE']
    single=make(1,device,mode,ctx['SEED'])
    env=make(episodes,device,mode,ctx['SEED'])
    initial=[]
    for seed in range(31000,31000+episodes):
        single.reset(seed=seed)
        initial.append(capture(single))
    restore(env,{group:{key:torch.cat([state[group][key] for state in initial])
                        for key in values} for group,values in initial[0].items()})
    policy.set_training_mode(False)
    obs=env.observe()
    done=torch.zeros(episodes,device=device,dtype=torch.bool)
    minimum=env.drive.time.new_full((episodes,),float('inf'))
    negatives=torch.zeros_like(env.reason)
    history=[]
    final={}
    # Later states in a completed lane do not contribute any statistics.
    for _ in range(math.ceil(env.c.duration/env.c.dt)+1):
        active=~done
        action,_,_=policy(obs,deterministic=True)
        obs,_,term,trunc,_,info=env.step(action)
        history.append(info['velocity'].clone())
        minimum=torch.where(active,torch.minimum(minimum,info['min_speed']),minimum)
        negatives+=torch.where(active,info['negative_speed_substeps'],0)
        for key,value in info.items():
            if key in ('arm_counts','arm_errors'):
                continue
            mask=active.reshape(episodes,*([1]*(value.ndim-1)))
            final[key]=torch.where(mask,value,final.get(key,torch.zeros_like(value)))
        done|=term|trunc
    if not bool(done.all()):
        raise RuntimeError('Evaluation did not terminate within the configured time limit')
    columns={k:v.cpu().tolist() for k,v in final.items()}
    speeds=torch.stack(history,dim=1).cpu().tolist()
    minimum=minimum.cpu().tolist()
    negatives=negatives.cpu().tolist()
    records=[]
    for i in range(episodes):
        row={k:v[i] for k,v in columns.items()}
        series=speeds[i][:row['episode_steps']]
        grasp_index=round(row['pick_time']/env.c.dt)-1
        reduction=(row['pick_speed']-series[grasp_index+1][0]
                   if row['grasped'] and 0<=grasp_index<len(series)-1 else None)
        row.update(seed=31000+i,deterministic=True,velocity_history=series,
                   minimum_speed_m_s=minimum[i],negative_speed_substeps=negatives[i],
                   grasp_to_next_control_speed_reduction_m_s=reduction,
                   outcome=env.REASONS[row['reason']],retreat_success=row['reason']==5,
                   grasp_motion=('moving' if abs(row['pick_speed'])>=.05 else 'stopped')
                   if row['grasped'] else None)
        records.append(row)
    return records

"""Independent, rollout-boundary checks on captured statistics."""
TRACE_NAMES=('done','reason','new_normal_grasp','grasped','collision_after_grasp',
             'phase','pick_speed','stopped_seconds','time','fault','reset_failed')


def check_rollout_statistics(adapter,storage):
    """Use the optimizer buffer as the independent count of episode ends."""
    s=adapter.stats
    done=(storage['terminated']|storage['truncated']).sum()
    starts=adapter.gripper_counts[1]
    checks=torch.stack((s[:10].sum()==done,s[17]==done,
                        adapter.histogram.sum()==starts,s[5]<=s[10],
                        adapter.events[0]+adapter.events[1]==s[1],
                        s[20]<=s[19],s[0]==0))
    if not bool(checks.all()):
        names=('reasons_vs_rollout','completed_vs_rollout','histogram_vs_grasps',
               'success_vs_grasped','collision_split','stopped_seconds','running_reason')
        failed=[key for key,ok in zip(names,checks.cpu().tolist()) if not ok]
        raise RuntimeError(f'Inconsistent rollout statistics: {failed}')


def check_event_tape(graph,storage):
    """Recount individual events independently of the hot-path reductions."""
    check_rollout_statistics(graph.adapter,storage)
    trace=graph.event_tape.cpu()
    data=dict(zip(TRACE_NAMES,trace.unbind(-1)))
    done=data['done'].bool()
    reason=data['reason'].long()
    starts=data['new_normal_grasp'].bool()
    held=data['grasped'].bool()
    phase=data['phase'].bool()
    after=data['collision_after_grasp'].bool()
    torch.testing.assert_close(done,(storage['terminated']|storage['truncated']).cpu())
    stats=graph.adapter.stats.cpu()
    expected=torch.bincount(reason[done],minlength=10)
    torch.testing.assert_close(stats[:10].long(),expected)
    torch.testing.assert_close(stats[10].long(),(held&done).sum())
    speed=data['pick_speed'][starts].abs()
    hist=torch.bincount(torch.bucketize(speed,speed.new_tensor([.05,.2,.5,.8]),right=True),minlength=5)
    torch.testing.assert_close(graph.adapter.histogram.cpu(),hist)
    torch.testing.assert_close(graph.adapter.events[:4].cpu(),torch.stack((
        ((reason==1)&~after).sum(),after.sum(),((reason==4)&phase).sum(),((reason==6)&phase).sum())))
    torch.testing.assert_close(stats[20],data['stopped_seconds'][done].sum(),atol=1e-8,rtol=0)
    torch.testing.assert_close(stats[19],data['time'][done].sum(),atol=1e-8,rtol=0)
    # The first fault in each lane survives subsequent steps and partial resets.
    fault=data['fault'].long()
    for lane in range(fault.shape[1]):
        steps=fault[:,lane].nonzero().flatten()
        first=int(steps[0]) if len(steps) else -1
        assert int(graph.adapter.fault_step[lane])==first
        assert int(graph.adapter.fault_code[lane])==(int(fault[first,lane]) if first>=0 else 0)
    return dict(completed=int(done.sum()),grasps=int(starts.sum()),success=int(expected[5]),
                faults=int((fault!=0).sum()))


PHYSICS_TRACE_FIELDS={
    'drive':('pose','velocity'),
    'arm':('q','full','velocity','acceleration','brake_ready','brake_age','brake_length','brake_velocity'),
    'env':('opening','object_pose','entry','departing','grasped','grasp_base','phi'),
}

def physics_snapshot(env,before_reset,terminal,next_obs):
    result=dict(terminal_obs=terminal,next_obs=next_obs)
    for group,obj in (('drive',env.drive),('arm',env.arm),('env',env)):
        for name in PHYSICS_TRACE_FIELDS[group]:
            result[f'pre_reset.{group}.{name}']=before_reset[group][name]
            result[f'post_reset.{group}.{name}']=getattr(obj,name)
    return result
