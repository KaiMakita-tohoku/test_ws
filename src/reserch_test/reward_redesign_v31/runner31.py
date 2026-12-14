"""Stage execution for the unmodified V25-A learner."""
from pathlib import Path
from time import perf_counter
import json
import os
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'reward_redesign_v25'))
import runner25 as base
from algorithm23 import Capture23

OUT=HERE/'results'
STAGES=(65536,262144,524288,1048576)
ROLLOUT=4096
SEEDS=tuple(base.SEEDS)
INDEPENDENT=tuple(range(73100,73140))


def write(path,data):
    base.write(Path(path),data)
    return data


def setup(device='cpu',n=64,steps=64):
    _,c,r,s,_=base.load()
    model,env=base.setup('V25-A',c,r,s,n,device,42,steps)
    return model,env,c,r,s


class Capture(Capture23):
    @staticmethod
    def mechanics(env):
        from single_pickplace.velocity import encode_plan
        def dense(plan):
            return json.loads(json.dumps(encode_plan(plan),default=lambda a:a.tolist()))
        return dict(q=env.q.detach().cpu().numpy().copy(),
                    qd=env.qd.detach().cpu().numpy().copy(),qdd=env.qdd.detach().cpu().numpy().copy(),
                    c2_remaining=env.remaining_plan.detach().cpu().numpy().copy(),
                    c2_plan=[dict(elapsed=ref.arm.elapsed,plan=dense(ref.arm.plan)) for ref in env.references])

    def _on_step(self):
        result=super()._on_step()
        infos=self.locals['infos']
        self.rows[-1].update(
            moving_grasp=[i['sensor_grasp_this_step'] and not i['safety_cost'] for i in infos],
            success=[i['success'] for i in infos],
            fallback=[i['reference_diagnostics'].get('continuing_safe_plan',False) for i in infos],
            c2=[{k:i['reference_diagnostics'].get(k) for k in
                 ('projected_goal_rad','accepted_duration_s','continuing_safe_plan','projection_rejections')} for i in infos],
            terminal_grasp_truth=[i.get('truth_held',False) for i in infos],
            **(self.mechanical_state if hasattr(self,'mechanical_state') else self.mechanics(self.training_env)),
        )
        return result


def snapshot(model,env,folder):
    from single_pickplace.training import rng_snapshot
    folder.mkdir(parents=True,exist_ok=True)
    t=model.num_timesteps
    stem=f'checkpoint_{t}'
    model.save(folder/f'.{stem}.zip',exclude=['component_data'])
    fields={k:v for k,v in vars(env).items() if not callable(v) and k not in ('geometry','compute_device','certification_device','references','arm_certifier')}
    dist=model.policy.action_dist
    noise={k:getattr(dist,k) for k in ('exploration_mat','exploration_matrices') if hasattr(dist,k)}
    refs=[(dict((k,v) for k,v in vars(ref).items() if k!='arm'),
           dict((k,v) for k,v in vars(ref.arm).items() if k!='kin')) for ref in env.references]
    state=dict(env=fields,references=refs,noise=noise,rng=rng_snapshot(),last_obs=model._last_obs,
               last_starts=model._last_episode_starts,steps=t,
               torch_version=str(torch.__version__),device=str(model.device),c2='reference',
               protocol=dict(settings=base.SETTINGS, reward=base.SPEC,n=env.n,steps=model.n_steps),history={
                  'rollouts':[p.name for p in folder.glob('rollout_*.json')],
                  'evaluation':[p.name for p in folder.glob('evaluation_*.json')],
                  'events':[p.name for p in folder.glob('events_*.json')]})
    certifier=env.arm_certifier
    if certifier is not None:
        state['certification']=dict(compiled=certifier._compiled_checks,profile=certifier.profile.copy())
    torch.save(state,folder/f'.{stem}.state')
    os.replace(folder/f'.{stem}.zip',folder/f'{stem}.zip')
    os.replace(folder/f'.{stem}.state',folder/f'{stem}.state')
    write(folder/'latest.json',dict(steps=t,checkpoint=f'{stem}.zip',state=f'{stem}.state'))
    return folder/f'{stem}.zip'


def restore(folder,device,n=64,steps=64):
    base.load()
    from single_pickplace.training import rng_restore
    head=base.read(folder/'latest.json')
    state=torch.load(folder/head['state'],map_location=device,weights_only=False)
    if state['torch_version']!=str(torch.__version__) or state['device']!=str(torch.device(device)) or state['c2']!='reference':
        raise ValueError('Resume requires the original Torch version, device and C2 backend')
    requested=dict(settings=base.SETTINGS,reward=base.SPEC,n=n,steps=steps)
    if state.get('protocol',requested)!=requested:
        raise ValueError('Checkpoint experiment parameters differ')
    for members in state.get('history',{}).values():
        if any(not (folder/p).is_file() for p in members):
            raise ValueError('Checkpoint history is incomplete')
    _,env,c,r,s=setup(device,n,steps)
    model=base.StablePPO.load(folder/head['checkpoint'],env=env,device=device,force_reset=False)
    assert model.num_timesteps==head['steps']==state['steps']
    assert state['env']['n']==n and model.n_steps==steps
    for key,value in state['env'].items():
        setattr(env,key,value)
    certificate=state.get('certification')
    if certificate is not None:
        certifier=env.arm_certifier
        if certifier is None:
            raise ValueError('Checkpoint requires a device certifier')
        if not certificate['compiled']:
            certifier._compiled_checks=False
            certifier._check_impl=certifier._check
        certifier.profile.update(certificate['profile'])
    for reference,(fields,arm_fields) in zip(env.references,state['references'],strict=True):
        vars(reference).update(fields)
        vars(reference.arm).update(arm_fields)
    model._last_obs=state['last_obs']
    model._last_episode_starts=state['last_starts']
    for key,value in state['noise'].items():
        setattr(model.policy.action_dist,key,value)
    # RNG states must be on CPU even when tensor environment state is on CUDA.
    rng=torch.load(folder/head['state'],map_location='cpu',weights_only=False)['rng'] if device!='cpu' else state['rng']
    rng_restore(rng)
    return model,env,c,r,s


def learn_one(model,env,folder):
    cb=Capture()
    started=perf_counter()
    before_env=env.profile.copy()
    # Capture exactly the minibatch calls from the existing trainer. There is
    # additionally a 256-row deterministic gradient probe before training.
    likelihood=[]
    original_reset=env._reset_finished
    def remember_terminal(done,observations):
        cb.mechanical_state=cb.mechanics(env)
        return original_reset(done,observations)
    env._reset_finished=remember_terminal
    original=model.policy.evaluate_actions
    def observe(obs,actions):
        result=original(obs,actions)
        if len(obs)==model.batch_size:
            likelihood.append(result[1].detach().cpu().numpy().copy())
        return result
    model.policy.evaluate_actions=observe
    try:
        model.learn(model.n_envs*model.n_steps,reset_num_timesteps=False,callback=cb)
    finally:
        del model.policy.evaluate_actions
        del env._reset_finished
    seconds=perf_counter()-started
    d=cb.data
    indices=d['minibatch_indices']
    used=np.concatenate(likelihood)
    if len(used)!=len(indices):
        raise RuntimeError(f'Expected one likelihood per minibatch row, got {len(used)} / {len(indices)}')
    old=d['log_probs'].swapaxes(0,1).reshape(-1)
    d['minibatch_ratio']=np.exp(used-old[indices])
    adv=d['minibatch_advantage']
    d['minibatch_clip_active']=((adv>0)&(d['minibatch_ratio']>1.2))|((adv<0)&(d['minibatch_ratio']<.8))
    report=dict(timestep=model.num_timesteps,seconds=seconds,transitions_per_second=model.n_envs*model.n_steps/seconds,
                environment_profile_delta={k:v-before_env.get(k,0) for k,v in env.profile.items() if isinstance(v,(int,float))},
                ppo=d['ppo'],gradient=d['gradient'],normalization=d['normalization'])
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/f'rollout_{model.num_timesteps}.npz',
                        **{k:v for k,v in d.items() if isinstance(v,np.ndarray) and v.dtype!=object})
    write(folder/f'rollout_{model.num_timesteps}.json',report)
    return d,report


def cpu_rollout():
    from diagnostics31 import probes, evaluate, retention
    m,e,c,r,s=setup()
    e.seed(42)
    m._last_obs=e.reset()
    m._last_episode_starts=np.ones(e.n,bool)
    folder=OUT/'cpu'
    try:
        initial=snapshot(m,e,folder)
        d,summary=learn_one(m,e,folder)
        full=snapshot(m,e,folder)
        probes(m,d,folder,initial)
        retention(m,folder)
        model0=base.StablePPO.load(initial,device='cpu')
        evaluate(model0,e,c,r,s,folder)
        evaluate(m,e,c,r,s,folder,independent=False)
        return summary
    finally:
        e.close()


def authorise(stage, approved, approved_stage, device):
    if stage not in (1,2,3,4) or approved is not True or approved_stage!=stage:
        raise PermissionError('This exact stage must be authorised')
    if not str(device).startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('This stage requires CUDA; no CPU fallback')
    return STAGES[stage-1]


def gpu_stage(stage,*,approved,approved_stage,device='cuda:0',independent=False,resume_stage1=False):
    from diagnostics31 import evaluate,probes,retention
    target=authorise(stage,approved,approved_stage,device)
    folder=OUT/'gpu'
    previous=STAGES[stage-2] if stage>1 else 0
    if stage>1 and not (folder/f'stage_{stage-1}_complete.json').exists():
        raise RuntimeError('Previous stage must be complete')
    if stage==1:
        if resume_stage1:
            if not (folder/'latest.json').is_file() or (folder/'stage_1_complete.json').exists():
                raise ValueError('Explicit resume requires an unfinished Stage 1 checkpoint')
        else:
            # Atomic reservation also rejects incomplete directories without a latest pointer.
            try:
                folder.mkdir(parents=True,exist_ok=False)
            except FileExistsError as exc:
                detail = ('A checkpoint pointer exists; inspect the run before requesting explicit resume.'
                          if (folder/'latest.json').is_file() else
                          'No checkpoint pointer exists. Inspect the interrupted initialization before retrying.')
                raise FileExistsError(f'Stage 1 output already exists at {folder}. {detail}') from exc
    if (folder/'latest.json').exists():
        saved=base.read(folder/'latest.json')['steps']
        if not previous<=saved<=target:
            raise ValueError('Checkpoint lies outside the approved stage')
        m,e,c,r,s=restore(folder,device)
    elif stage==1:
        m,e,c,r,s=setup(device)
        e.seed(42)
        m._last_obs=e.reset()
        m._last_episode_starts=np.ones(e.n,bool)
        try:
            snapshot(m,e,folder)
        except Exception:
            e.close()
            raise
    else:
        raise RuntimeError('Missing previous stage checkpoint')
    def assess():
        t=m.num_timesteps
        modes=[(False,False)]
        if t in STAGES:
            modes.append((False,True))
            if independent:
                modes.extend(((True,False),(True,True)))
        for ind,sto in modes:
            label=('independent' if ind else 'common')+('_stochastic' if sto else '_deterministic')
            if not (folder/f'evaluation_{t}_{label}.json').exists():
                evaluate(m,e,c,r,s,folder,ind,sto)
    try:
        if m.num_timesteps%16384==0:
            assess()
        while m.num_timesteps<target:
            d,_=learn_one(m,e,folder)
            probes(m,d,folder)
            retention(m,folder,all_events=m.num_timesteps%16384==0)
            snapshot(m,e,folder)
            if m.num_timesteps%16384==0:
                assess()
            print(f'Stage {stage}: {m.num_timesteps:,} / {target:,}',flush=True)
        return write(folder/f'stage_{stage}_complete.json',dict(stage=stage,steps=target))
    finally:
        e.close()
