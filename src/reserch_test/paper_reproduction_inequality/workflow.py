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
        self.begin_rollout()

    def begin_rollout(self):
        env=self.env
        self.stats.zero_()
        self.arm_counts=torch.zeros(4,device=env.device,dtype=torch.long)
        self.arm_errors=torch.zeros(3,device=env.device,dtype=torch.float64)
        self.histogram=torch.zeros(5,device=env.device,dtype=torch.long)
        self.speed_bins=torch.tensor([.05,.2,.5,.8],device=env.device,dtype=torch.float64)
        self.events=torch.zeros(6,device=env.device,dtype=torch.long)
        self.fault_code=torch.zeros(env.num_envs,device=env.device,dtype=torch.long)
        self.fault_step=torch.full_like(self.fault_code,-1)
        self.fault_action=torch.zeros(env.num_envs,5,device=env.device)
        self.before_fault=capture(env)
        self.after_fault=capture(env)
        self.rollout_start=capture(env)
        self.rollout_rng=env.generator.get_state()
        self.index=0

    def reset(self,seed):
        return self.env.reset(seed=seed)

    def step(self,action):
        prior=capture(self.env)
        obs,reward,term,trunc,final,extras=self.env.step(action,record_fault=True)
        done=term|trunc
        reason=extras['reason']
        self.stats[:10]+=torch.nn.functional.one_hot(reason,10).mul(done[:,None]).sum(0)
        self.stats[10]+=(extras['grasped']&done).sum()
        self.stats[11:17]+=(extras['components']*done[:,None]).sum(0)
        self.stats[17:]+=torch.stack([done.sum(),(extras['episode_return']*done).sum(),
            (extras['time']*done).sum(),(extras['stopped_seconds']*done).sum(),
            (extras['episode_steps']*done).sum()])
        self.arm_counts+=extras['arm_counts']
        self.arm_errors=torch.maximum(self.arm_errors,extras['arm_errors'])
        speeds=torch.bucketize(extras['pick_speed'].abs(),self.speed_bins,right=True)
        self.histogram+=torch.nn.functional.one_hot(speeds,5).mul(extras['new_normal_grasp'][:,None]).sum(0)
        after=extras['collision_after_grasp']
        self.events+=torch.stack((((reason==1)&~after).sum(),after.sum(),
            ((reason==4)&extras['phase']).sum(),((reason==6)&extras['phase']).sum(),
            extras['grasp_with_unsafe'].sum(),
            extras['reset_failed'].sum()+((reason==9)&(self.index==0)).sum()))
        finite=obs.isfinite().all(-1)&final.isfinite().all(-1)&reward.isfinite()
        code=torch.where(reason>=7,reason,torch.where(extras['reset_failed'],9,torch.where(finite,0,10)))
        first=(code!=0)&(self.fault_code==0)
        for target,source in ((self.before_fault,prior),(self.after_fault,extras['before_reset'])):
            for group in target:
                for key,value in source[group].items():
                    mask=first.reshape(-1,*([1]*(value.ndim-1)))
                    target[group][key]=torch.where(mask,value,target[group][key])
        self.fault_code=torch.where(first,code,self.fault_code)
        self.fault_step=torch.where(first,self.index,self.fault_step)
        self.fault_action=torch.where(first[:,None],action,self.fault_action)
        self.index+=1
        return obs,reward,term,trunc,final,[]

    def diagnostics(self):
        attempted,projected,brake,infeasible=self.arm_counts.cpu().tolist()
        stats=self.stats.cpu().tolist()
        events=self.events.cpu().tolist()
        normal_completed=int(stats[10])
        return dict(arm_attempts=attempted,arm_projection_fraction=projected/attempted if attempted else None,
            saved_brake_fraction=brake/attempted if attempted else None,arm_infeasible=infeasible,
            arm_max_violation=dict(zip(('position_rad','velocity_rad_s','acceleration_rad_s2'),
                                       self.arm_errors.cpu().tolist())),
            reset_candidate_limit=events[5],finger_sweep_limit=int(stats[8]),
            normal_grasp_abs_speed_histogram=self.histogram.cpu().tolist(),
            speed_bin_lower_bounds_m_s=[0,.05,.2,.5,.8],
            collisions_before_grasp=events[0],collisions_after_grasp=events[1],
            lost_after_grasp=events[2],timeout_after_grasp=events[3],grasp_with_unsafe=events[4],
            conditional_retreat_success=stats[5]/normal_completed
                if self.env.mode=='C_IR' and normal_completed else None)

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
        sums=obs.new_zeros(5)
        for _ in range(cfg.epochs):
            for idx in torch.randperm(len(obs),device=obs.device).split(cfg.batch):
                p,v,ratio,entropy=loss(self.policy,obs[idx],actions[idx],old[idx],adv[idx],ret[idx],cfg.clip)
                optimizer.zero_grad()
                (p+.5*v).backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(),.5)
                optimizer.step()
                with torch.no_grad():
                    kl=(ratio-1-ratio.log()).mean()
                    clip=(ratio.sub(1.).abs()>cfg.clip).float().mean()
                    sums+=torch.stack((p,v,entropy.mean(),kl,clip))
        variance=ret.var(unbiased=False)
        ev=torch.where(variance>0,1-(ret-storage['value'].flatten()).var(unbiased=False)/variance,0.)
        return torch.cat((sums/(cfg.epochs*((len(obs)+cfg.batch-1)//cfg.batch)),ev[None]))


ENV_FIELDS=('opening','object_pose','attached_pose','grasp_base','pick_speed','pick_omega',
            'pick_time','phi','episode_return','elapsed_stop','episode_steps','episode_components',
            'reason','invalid_total','projection_total','entry','departing','grasped','normal_grasp','phase')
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
    'FAST128': (128,100),
    'FAST256': (256,50),
    'FAST512': (512,25),
}


def preset_settings(name):
    from dataclasses import replace
    if name not in TRAINING_PRESETS:
        raise ValueError(f'Unknown TRAINING_PRESET: {name}')
    lanes,steps=TRAINING_PRESETS[name]
    return lanes,replace(standard_ppo(),steps=steps)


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
                    settings=vars(trainer.config),mode=env.mode,lanes=env.num_envs,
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
    n,ppo_config=preset_settings(ctx['TRAINING_PRESET'])
    env=ctx['make_batch'](n,device,ctx['TASK_MODE'],ctx['SEED'])
    trainer=LoggedTrainer(PPOEnvironment(env),ppo_config,device,ctx['SEED'])
    if ctx['RESUME_TRAINING']:
        load_checkpoint(trainer,Path(ctx['CHECKPOINT_PATH']))
    next_save=((trainer.steps//100000)+1)*100000
    next_eval=((trainer.steps//250000)+1)*250000
    device_metadata=dict(torch=str(torch.__version__),device=device,gpu=torch.cuda.get_device_name(device),
                         cuda=torch.version.cuda,task=env.mode,num_envs=n,ppo=vars(trainer.config),
                         seed=ctx['SEED'],budget=ctx['TOTAL_TIMESTEPS'],retreat=vars(env.retreat))
    layout=rollout_settings(trainer)
    device_metadata.update(layout)
    (out/'settings.json').write_text(json.dumps(device_metadata,indent=2))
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
            metrics=trainer.update(storage,adv,ret).detach().cpu().tolist()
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
            row.update(layout,ppo_updates=trainer.rollouts,
                       optimizer_updates=trainer.rollouts*layout['optimizer_updates_per_rollout'])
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
    with torch.random.fork_rng(devices=[env.device.index or 0] if env.device.type=='cuda' else []):
        for i in range(episodes):
            seed=31000+i
            torch.manual_seed(41000+i)
            obs=env.reset(seed=seed)
            trace=[]
            trainer.policy.set_training_mode(False)
            while True:
                action,_,_=trainer.policy(obs,deterministic=not stochastic)
                obs,_,term,trunc,_,info=env.step(action)
                if video:
                    trace.append({k:info[k][0].detach().cpu().tolist() for k in
                                  ('time','base','ee','joints','object_pose','opening','velocity','reason',
                                   'grasped','held','grasp_base','displacement','clearance','pick_speed')})
                if bool((term|trunc)[0]):
                    break
            row={k:v[0].detach().cpu().tolist() for k,v in info.items()
                 if k not in ('arm_counts','arm_errors')}
            row.update(seed=seed,deterministic=not stochastic)
            row['outcome']=env.REASONS[row['reason']]
            row['grasp_motion']=('moving' if abs(row['pick_speed'])>=.05 else 'stopped') if row['grasped'] else None
            row['retreat_success']=env.mode=='C_IR' and row['reason']==5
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
                normal_grasp_speeds_m_s=[r['pick_speed'] for r in grasps],
                stopped_grasp_count=sum(r['grasp_motion']=='stopped' for r in records),
                moving_grasp_count=sum(r['grasp_motion']=='moving' for r in records),
                post_grasp_body_collision_count=sum(r['collision_after_grasp'] for r in records),
                retreat_success_count=sum(r['retreat_success'] for r in records),
                conditional_success=success/len(grasps) if grasps and env.mode=='C_IR' else None,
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
    action=torch.zeros((64,5),dtype=torch.float32,device=device)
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
