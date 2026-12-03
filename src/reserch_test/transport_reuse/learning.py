"""Opt-in 64-environment training, held-out evaluation, and A/B/C experiments."""
from dataclasses import asdict,replace
from pathlib import Path
import copy,json,time,random
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor
from reuse_grasp.rl.planar_grasp.env import PlanarGraspEnv as GraspEnv
from reuse_transport.rl.planar_grasp.transport_task import goal_state
from .runtime import (CarryEnv,handoff,restore_payload,initialize_carry_bookkeeping,relocate_capture,
    mapped_grasp_action,step_grasp_with_destination_guard,check_physics,dump,state_hash)
from .bank_env import CarryVectorEnv,GraspObservationView
from .transfer import FrozenGraspFeatures,encoder_spec

GAMMAS=(.99,.995,.997)
CURRICULUM=(.3,.7,1.5,None)


def seed_state():return (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
def restore_seed(state):
    random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2])
    if state[3] is not None:torch.cuda.set_rng_state_all(state[3])


def make_learner(env,config,mode,provider,device='cpu',rollout_steps=64):
    if mode not in ('A','B','C'):raise ValueError('Unknown comparison method')
    if abs(env.c.gamma-config.gamma)>1e-12:raise ValueError('Environment potential gamma differs from PPO gamma')
    kwargs={'net_arch':dict(pi=[64,64],vf=[64,64])}
    policy='MlpPolicy'
    if mode=='B':
        policy='MultiInputPolicy'
        # SB3 orthogonal initialization must not overwrite copied encoders.
        kwargs.update(features_extractor_class=FrozenGraspFeatures,
            features_extractor_kwargs={'spec':encoder_spec(provider)},ortho_init=False)
    model=PPO(policy,env,learning_rate=config.learning_rate,n_steps=rollout_steps,batch_size=config.batch_size,
        n_epochs=config.n_epochs,gamma=config.gamma,clip_range=config.clip_range,seed=config.seed,
        policy_kwargs=kwargs,device=device,verbose=1)
    if abs(model.gamma-config.gamma)>1e-12:raise AssertionError('PPO/potential discount mismatch')
    provider.assert_unchanged();return model


def transport_input(env,mode,view=None):
    raw=env.observation()
    if mode=='B':return {'transport':raw,'grasp':view.observe(env)}
    return raw


def aggregate(rows):
    n=len(rows)
    def mean(key):return float(np.mean([bool(r.get(key,False)) for r in rows])) if n else None
    picked=[r for r in rows if r.get('pickup_success')]
    reached=[r for r in rows if r.get('arrived')]
    return {'episodes':n,'pickup_rate':mean('pickup_success'),'arrival_rate':mean('arrived'),
        'placement_rate':mean('placed'),'delivery_success_rate':mean('success'),
        'holding_failure_rate':mean('holding_failure'),
        'conditional_arrival_rate':float(np.mean([r.get('arrived',False) for r in picked])) if picked else None,
        'conditional_placement_rate':float(np.mean([r.get('placed',False) for r in picked])) if picked else None,
        'placement_given_arrival':float(np.mean([r.get('placed',False) for r in reached])) if reached else None,
        'mean_transport_distance_m':float(np.mean([r.get('transport_distance_m',np.nan) for r in rows])) if n else None,
        'termination_counts':{reason:sum(r.get('reason')==reason for r in rows) for reason in sorted({r.get('reason') for r in rows})}}


def evaluate_carry(model,provider,bank,config,distance=None,episodes=20,mode='A',seed=50000):
    if model.gamma!=config.gamma:raise ValueError('Load the transport config matching the learner gamma')
    rng=np.random.default_rng(seed);before=seed_state();rows=[]
    try:
        for index in range(episodes):
            payload=bank.payloads[index%len(bank.payloads)]
            state=relocate_capture(payload,config,distance,rng)
            env=CarryEnv(config);view=GraspObservationView(provider) if mode=='B' else None
            try:
                restore_payload(env,state);initialize_carry_bookkeeping(env,config.duration)
                obs=transport_input(env,mode,view)
                while True:
                    action=model.predict(obs,deterministic=True)[0]
                    _,_,te,tr,info=env.step(action)
                    if te or tr:break
                    obs=transport_input(env,mode,view)
                rows.append({**info,'capture_seed':payload['seed'],'curriculum_distance_m':distance})
            finally:env.close()
    finally:restore_seed(before);provider.assert_unchanged()
    return {'metrics':aggregate(rows),'episodes':rows,'gamma':config.gamma,'mode':mode,'distance_m':distance}


def evaluate_connected(provider,learner,config,seeds,mode='A',record=False):
    if mode not in ('A','B','C'):raise ValueError('Unknown method')
    if learner.gamma!=config.gamma:raise ValueError('Learner and potential gamma must agree')
    before=seed_state();rows=[];switches=[]
    try:
        for seed in seeds:
            if mode=='C':
                env=CarryEnv(config,record=record)
                try:
                    obs,_=env.reset(seed=int(seed))
                    while True:
                        obs,_,te,tr,info=env.step(learner.predict(obs,deterministic=True)[0])
                        if te or tr:break
                    rows.append({**info,'seed':int(seed),'method':'C'})
                finally:env.close()
                continue
            source=GraspEnv(provider.config,record=record);transport=None
            try:
                obs,_=source.reset(seed=int(seed))
                while True:
                    action=provider.predict(obs)
                    obs,_,te,tr,grasp_info=step_grasp_with_destination_guard(source,action,config)
                    if te or tr:break
                if not grasp_info['success']:
                    rows.append({**grasp_info,'seed':int(seed),'method':mode,'pickup_success':False,
                        'success':False,'arrived':False,'placed':False,'holding_failure':False,
                        'transport_distance_m':float(goal_state(config,source.object_xy,source.object_yaw)[0])})
                    continue
                transport=handoff(source,config,carry_horizon=config.duration,record=record)
                view=GraspObservationView(provider) if mode=='B' else None
                carry_obs=transport_input(transport,mode,view)
                previous=mapped_grasp_action(source.previous_action)
                v0=np.array([transport.drive.speed,transport.drive.yaw_rate]);qd0=transport.arm.qd.copy()
                first=True
                while True:
                    carry_action=learner.predict(carry_obs,deterministic=True)[0]
                    _,_,te,tr,info=transport.step(carry_action)
                    if first:
                        dv=np.array([transport.drive.speed,transport.drive.yaw_rate])-v0
                        switch={**transport.handoff_report,'seed':int(seed),'raw_action_delta':float(np.linalg.norm(carry_action-previous)),
                            'actual_speed_jump_m_s':float(abs(dv[0])),'actual_yaw_rate_jump_rad_s':float(abs(dv[1])),
                            'actual_joint_velocity_jump_rad_s':float(np.max(abs(transport.arm.qd-qd0))),
                            'holding_failed_first_step':bool(info['holding_failure'])}
                        switches.append(switch);first=False
                    if te or tr:break
                    carry_obs=transport_input(transport,mode,view)
                rows.append({**info,'seed':int(seed),'method':mode})
            finally:
                source.close()
                if transport is not None:transport.close()
    finally:restore_seed(before);provider.assert_unchanged()
    return {'method':mode,'gamma':config.gamma,'metrics':aggregate(rows),'episodes':rows,'handoffs':switches,
        'grasp_weights_sha256':provider.weight_hash,'no_base_waypoints':True,
        'task_deadline_s':config.duration,'native_grasp_deadline_s':provider.config.duration}


def validate_banks(train_bank,validation_bank,provider):
    if train_bank.purpose!='train' or validation_bank.purpose!='validation':raise ValueError('Separate train and validation capture banks are required')
    for bank in (train_bank,validation_bank):
        if bank.checkpoint_hash!=provider.checkpoint_hash:raise ValueError('Capture bank checkpoint differs')
        if any(s.get('test_only') for s in bank.payloads):raise ValueError('Do not train or select checkpoints using reproduction/test captures')
    if {s['seed'] for s in train_bank.payloads}&{s['seed'] for s in validation_bank.payloads}:
        raise ValueError('Training and validation captures overlap')


def train_curriculum(provider,train_bank,validation_bank,config,directory,mode='A',
        robots=64,total_steps=2_000_000,eval_every_updates=10,eval_episodes=20,
        placement_threshold=.8,device='cuda',certification_device=None):
    if mode not in ('A','B'):raise ValueError('Use the from-scratch runner for C')
    if robots!=64:raise ValueError('Production comparisons use 64 parallel robots')
    validate_banks(train_bank,validation_bank,provider);check_physics(provider.config,config)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    rollout=64*robots;budget=(total_steps//rollout)*rollout
    if budget<4*rollout:raise ValueError('Insufficient budget for four curriculum stages')
    records=[];model=None;used=0;all_passed=True;started=time.perf_counter()
    dump(directory/'protocol.json',{'method':mode,'gamma':config.gamma,'robots':robots,'max_training_steps':budget,
        'curriculum_object_distances_m':CURRICULUM,'placement_threshold':placement_threshold,
        'config':asdict(config),'grasp_checkpoint_sha256':provider.checkpoint_hash,
        'train_capture_seeds':[s['seed'] for s in train_bank.payloads],
        'validation_capture_seeds':[s['seed'] for s in validation_bank.payloads],
        'source_normalization':'native or exact supplied VecNormalize','optuna_enabled':False})
    for stage,distance in enumerate(CURRICULUM):
        raw=CarryVectorEnv(config,robots,device,bank=train_bank,distance=distance,provider=provider,
            feature_transfer=mode=='B',seed=config.seed,certification_device=certification_device or device)
        env=VecMonitor(raw,str(directory/f'stage_{stage}_monitor.csv'))
        passed=False;stage_used=0;best=-1.
        limit=max(rollout,((budget-used)//(len(CURRICULUM)-stage)//rollout)*rollout)
        try:
            if model is None:model=make_learner(raw,config,mode,provider,device)
            model.set_env(env)
            while stage_used<limit:
                chunk=min(eval_every_updates*rollout,limit-stage_used)
                model.learn(total_timesteps=chunk,reset_num_timesteps=False);stage_used+=chunk;used+=chunk
                result=evaluate_carry(model,provider,validation_bank,config,distance,eval_episodes,mode)
                record={'stage':stage,'distance_m':distance,'training_timesteps':used,**result['metrics']};records.append(record)
                dump(directory/'learning_curve.json',records)
                rate=result['metrics']['placement_rate'] if config.release_at_delivery else result['metrics']['delivery_success_rate']
                if rate>best:
                    best=rate;model.save(directory/f'stage_{stage}_best')
                provider.assert_unchanged()
                if rate>=placement_threshold:passed=True;break
            # Continue from the best learner, never from or into the grasp model.
            model=PPO.load(directory/f'stage_{stage}_best.zip',env=env,device=device)
        finally:env.close()
        dump(directory/f'stage_{stage}_result.json',{'passed':passed,'best_placement_rate':best,'training_steps':stage_used})
        if not passed:all_passed=False;break
    model.save(directory/'transport_policy');dump(directory/'transport_config.json',asdict(config))
    report={'method':mode,'gamma':config.gamma,'all_stages_passed':all_passed,'training_steps':used,
        'training_wall_seconds':time.perf_counter()-started,'grasp_unchanged':True,
        'trainable_parameters':sum(p.numel() for p in model.policy.parameters() if p.requires_grad),
        'frozen_parameters':sum(p.numel() for p in model.policy.parameters() if not p.requires_grad),
        'single_policy_integration_performed':False,'full_task_success_verified':False}
    dump(directory/'training_report.json',report);provider.assert_unchanged();return model,report


def train_from_scratch(provider,config,directory,robots=64,total_steps=2_000_000,device='cuda',certification_device=None):
    if robots!=64:raise ValueError('C also uses 64 parallel robots')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    raw=CarryVectorEnv(config,robots,device,bank=None,provider=provider,seed=config.seed,
        certification_device=certification_device or device)
    env=VecMonitor(raw,str(directory/'monitor.csv'));started=time.perf_counter()
    try:
        model=make_learner(raw,config,'C',provider,device);model.set_env(env)
        model.learn(total_timesteps=total_steps)
        model.save(directory/'transport_policy');dump(directory/'transport_config.json',asdict(config))
        report={'method':'C','gamma':config.gamma,'training_steps':model.num_timesteps,
            'training_wall_seconds':time.perf_counter()-started,'grasp_unchanged':True,
            'trainable_parameters':sum(p.numel() for p in model.policy.parameters() if p.requires_grad),
            'frozen_parameters':0,'task_deadline_s':config.duration}
        dump(directory/'training_report.json',report);provider.assert_unchanged();return model,report
    finally:env.close()


def run_comparisons(provider,train_bank,validation_bank,config,directory,modes=('A','B','C'),
                    gammas=GAMMAS,training_seeds=(42,),evaluation_seeds=tuple(range(60000,60020)),
                    total_steps=2_000_000,device='cuda'):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);reports=[]
    used={s['seed'] for bank in (train_bank,validation_bank) for s in bank.payloads}
    if used&set(evaluation_seeds):raise ValueError('Final evaluation seeds overlap curriculum data')
    for gamma in gammas:
        for seed in training_seeds:
            cfg=replace(config,gamma=float(gamma),seed=int(seed))
            for mode in modes:
                run=directory/f'{mode}_gamma_{gamma}_seed_{seed}'
                if mode=='C':model,training=train_from_scratch(provider,cfg,run,total_steps=total_steps,device=device)
                else:model,training=train_curriculum(provider,train_bank,validation_bank,cfg,run,mode,total_steps=total_steps,device=device)
                result=evaluate_connected(provider,model,cfg,evaluation_seeds,mode)
                dump(run/'full_task_evaluation.json',result)
                reports.append({'training':training,'evaluation':result})
                dump(directory/'comparison.json',reports)
                del model
                if torch.cuda.is_available():torch.cuda.empty_cache()
    return reports
