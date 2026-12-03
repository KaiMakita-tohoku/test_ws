"""Native v2 pickup replay snapshots and v3 reset curriculum."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .env import MixedTaskEnv
from .state import snapshot, restore, numeric, dump
from .training import evaluate, summarize, train
from .stability_diagnostics import StabilityDiagnostics
from .experiment_logs import append_jsonl


MIXES = {'1a': (1,0,0,0), '1b': (.3,.7,0,0), '1c': (.15,.25,.6,0), '1d': (.1,.1,.2,.6)}
KINDS = ('A0','A1','A2','A3')


def make_env(config, device, phase, seed, **kwargs):
    return MixedTaskEnv(config,1,device,phase,(),seed=seed,auto_reset=False,evaluation=True,**kwargs)


def generate(config, phase, candidates, device='cpu', deterministic=True):
    """Candidates are native (checkpoint model, reset seed, trajectory ID) tuples."""
    trajectories = []
    seen_seeds = set()
    for model, seed, trajectory_id in candidates:
        if seed in seen_seeds:
            continue
        env = make_env(config,device,phase,seed,collect=False)
        try:
            env._reset_indices([0],[seed])
            obs = env.observation().cpu().numpy()
            states, actions = [], []
            while True:
                env.sync_to_reference([0])
                ref = env.references[0]
                grip = ref.gripper
                if not grip.normal_entry and not grip.penetration and not grip.entry_state['entry_count']:
                    state = snapshot(ref,trajectory_id,seed,unheld=True)
                    state.update(distance=float(env.state()[-1][0].norm()), action_offset=len(actions),
                                 observation=obs[0].tolist())
                    states.append(state)
                action = model.predict(obs,deterministic=deterministic)[0]
                actions.append(action[0].tolist())
                obs, _, done, infos = env.step(action)
                if done[0]:
                    if infos[0]['reason']=='pickup_complete' and len(states)>=4:
                        trajectories.append(dict(id=trajectory_id,seed=seed,states=states,actions=actions,
                                                 capture_time=float(env.time[0]),device=device))
                        seen_seeds.add(seed)
                    break
        finally:
            env.close()
    return trajectories


def split_bank(trajectories):
    if len(trajectories)<2:
        raise ValueError('Need at least two independently seeded native successful trajectories')
    bank = {'train':{k:[] for k in KINDS[:-1]},'eval':{k:[] for k in KINDS[:-1]},'provenance':[]}
    for index, trajectory in enumerate(sorted(trajectories,key=lambda t:t['seed'])):
        split = 'eval' if index%3==0 else 'train'
        states = trajectory['states']
        # Sample observed approach windows; require earlier states to be farther.
        near = [s for s in states if s['drive']['speed']>=.2]
        if not near:
            continue
        anchor = min(near,key=lambda s:s['distance'])
        earlier = [s for s in states if s['action_offset']<anchor['action_offset'] and s['distance']>anchor['distance']]
        if len(earlier)<2:
            continue
        middle = len(earlier)//2
        windows=([anchor],earlier[middle:],earlier[:middle])
        for kind, window in zip(KINDS,windows):
            # Keep observed endpoints and median without duplicating a snapshot.
            for j in sorted({0,len(window)//2,len(window)-1}):
                state=window[j]
                bank[split][kind].append(dict(state,replay_actions=trajectory['actions'][state['action_offset']:]))
        bank['provenance'].append(dict(id=trajectory['id'],seed=trajectory['seed'],split=split,capture_time=trajectory['capture_time']))
    if any(not rows for split in ('train','eval') for rows in bank[split].values()):
        raise ValueError('Successful trajectories do not cover all approach windows in both splits')
    return bank


def install_state(env, index, state, *, checked=False):
    grip = state['gripper']
    if (state['schema']!=2 or grip['normal_entry'] or grip['geometric_grasp'] or grip['closed']
        or grip['penetration'] is not None or grip['attached_relative'] is not None
        or grip['entry_state']['entry_count'] or (state['drive']['time']+len(state['replay_actions'])*env.c.dt
                                                   >float(env.episode_limit[index])+1e-8)):
        raise ValueError('Invalid unheld snapshot or insufficient remaining time')
    ref = restore(env.references[index], state)
    env.sync_from_reference([index])
    env._read_arms()
    if checked:
        from .manipulator_environment import motion_collisions
        from .rl.planar_grasp.fingers import audit
        if motion_collisions(ref.robot,ref.drive,ref.scene,0.,0.,ref.c.arm_dt)['collision']:
            raise ValueError('Snapshot chassis collision')
        relative = env.state()[-1][index].cpu().numpy()
        yaw = float(env.object_yaw[index]-env.state()[-2][index])
        if audit(ref.c,relative,yaw,relative,yaw,ref.gripper.opening,False,{})[1] is not None:
            raise ValueError('Snapshot finger penetration')
        if not np.isfinite(np.r_[ref.arm.q, ref.arm.qd, ref.arm.qdd]).all():
            raise ValueError('Nonfinite joint state')
        if max(abs(ref.arm.qd))>ref.c.joint_speed+1e-8 or max(abs(ref.arm.qdd))>ref.c.joint_acceleration+1e-8:
            raise ValueError('Derivative limit exceeded')
        if ref.arm.plan is not None:
            if not 0 <= ref.arm.elapsed <= ref.arm.plan.duration+1e-8 or not ref.arm.certify(ref.arm.plan)[0]:
                raise ValueError('Snapshot plan certificate or elapsed failed')
            for actual, expected in zip((ref.arm.reference.q,ref.arm.reference.velocity,ref.arm.reference.acceleration),
                                        ref.arm.plan.at(ref.arm.elapsed)):
                np.testing.assert_allclose(actual,expected,atol=1e-8,rtol=0)
        np.testing.assert_allclose(env.observation()[index].cpu(),state['observation'],atol=1e-6,rtol=0)


def validate_bank(config,phase,bank,device):
    report = []
    origins = [{x['origin'] for rows in bank[split].values() for x in rows} for split in ('train','eval')]
    if origins[0]&origins[1]:
        raise ValueError('Trajectory leakage')
    for split in ('train','eval'):
        for kind, rows in bank[split].items():
            for state in rows:
                env = make_env(config,device,phase,state['seed'],collect=False)
                try:
                    install_state(env,0,state,checked=True)
                    done = False
                    for action in state['replay_actions']:
                        _,_,dones,infos = env.step(np.array([action]))
                        done = bool(dones[0])
                        if done:
                            break
                    if not done or infos[0]['reason']!='pickup_complete':
                        raise ValueError(f'Replay failed for {state["origin"]}/{kind}')
                    report.append(dict(split=split,kind=kind,origin=state['origin'],distance=state['distance'],
                                       time=state['drive']['time'],speed=state['drive']['speed'],passed=True))
                finally:
                    env.close()
    return report


class PickupEnv(MixedTaskEnv):
    def __init__(self,*args,pickup_bank,mixtures,forced=None,**kwargs):
        self.pickup_bank=pickup_bank
        self.mixtures=mixtures
        self.forced=forced
        self.pending_stats={}
        self.difficulty=None
        super().__init__(*args,**kwargs)

    def _reset_indices(self,indices,seeds=None):
        super()._reset_indices(indices,seeds)
        if self.difficulty is None:
            self.difficulty=np.full(self.n,'A3',dtype=object)
        for i in indices:
            self.difficulty[i]='A3'
            if self.reset_kinds[i]!='A':
                self.difficulty[i]=str(self.reset_kinds[i])
                continue
            seed=self.initial_metadata[i]['evaluation_seed']
            rng=np.random.default_rng(seed)
            weights=self.mixtures.get(self.phase.name,(0,0,0,1))
            kind=self.choose_kind(i,rng,weights)
            if kind!='A3':
                rows=self.pickup_bank[kind]
                state=rows[int(rng.integers(len(rows)))]
                install_state(self,i,state)
                self.initial_metadata[i].update(source=state['origin'],initial_time_s=float(self.time[i]),
                    remaining_time_s=float(self.episode_limit[i]-self.time[i]),base_pose=state['drive']['base_pose'],
                    joint_q=state['arm']['q'], initial_state_hash=hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest())
            self.difficulty[i]=kind
            self.initial_metadata[i]['pickup_difficulty']=kind
            self.reset_infos[i].update(self.initial_metadata[i])
            self._stats(kind)['resets']+=1

    def choose_kind(self,index,rng,weights):
        return self.forced or str(rng.choice(KINDS,p=weights))

    def _stats(self,kind):
        return self.pending_stats.setdefault(kind,dict(resets=0,transitions=0,episodes=0,pickups=0))

    def step_wait(self):
        kinds=self.difficulty.copy()
        live=(self.reason==0).cpu().numpy()
        for kind in set(kinds[live]):
            self._stats(kind)['transitions']+=int((live&(kinds==kind)).sum())
        result=super().step_wait()
        for i,info in enumerate(result[3]):
            if live[i] and result[2][i]:
                counts=self._stats(kinds[i])
                counts['episodes']+=1
                counts['pickups']+=int(info['normal_pickup_new'])
        return result


class PickupDiagnostics(StabilityDiagnostics):
    def __init__(self,directory):
        super().__init__(directory)
        self.rollouts=0
        self.positive=0
        self.streak=0
        self.longest=0

    def _on_rollout_end(self):
        super()._on_rollout_end()
        env=self.training_env
        stats=env.pending_stats
        for row in stats.values():
            row['pickup_rate']=row['pickups']/row['episodes'] if row['episodes'] else None
        positive=any(row['pickups'] for row in stats.values())
        self.rollouts+=1
        self.positive+=int(positive)
        self.streak=0 if positive else self.streak+1
        self.longest=max(self.longest,self.streak)
        append_jsonl(self.directory/'pickup_rollouts.jsonl',dict(steps=self.model.num_timesteps,
            phase=env.phase.name,difficulties=stats,positive_rollout_fraction=self.positive/self.rollouts,
            consecutive_zero=self.streak,longest_zero=self.longest))
        env.pending_stats={}


def evaluation_for(env,model,config,seeds,kind,device,deterministic=True):
    rows=[]
    for seed in seeds:
        trial=PickupEnv(config,1,device,env.phase,(),seed=seed,evaluation=True,auto_reset=False,
                        collect=False,pickup_bank=env.eval_pickup_bank,mixtures={},forced=kind)
        try:
            trial._reset_indices([0],[seed])
            obs=trial.observation().cpu().numpy()
            import torch
            with torch.no_grad():
                tensor=model.policy.obs_to_tensor(obs)[0]
                distribution=model.policy.get_distribution(tensor).distribution
                initial_policy=dict(mean=distribution.mean[0].cpu().tolist(),
                    std=distribution.stddev[0].cpu().tolist(),
                    value=float(model.policy.predict_values(tensor)[0]))
            components={}
            discounted_components={}
            discounted_return=0.
            episode_step=0
            stopped=0.
            nearest=float(trial.state()[-1][0].norm())
            detected=False
            scales=[]
            endpoint_rejections={}
            failed_replans=0
            arm=trial.references[0].arm
            finish=arm.finish_replan
            def log_replan(*args,**kwargs):
                finish(*args,**kwargs)
                nonlocal failed_replans
                scales.append(float(arm.audit['goal_projection_scale']))
                failed_replans+=int(not arm.audit['replan_accepted'])
                for reason in arm.audit.get('projection_rejections',[]):
                    endpoint_rejections[reason]=endpoint_rejections.get(reason,0)+1
            arm.finish_replan=log_replan
            last_time=float(trial.time[0])
            while True:
                obs,reward,done,infos=trial.step(model.predict(obs,deterministic=deterministic)[0])
                discount=config.gamma**episode_step
                discounted_return+=discount*float(reward[0])
                for key,value in infos[0]['reward_components'].items():
                    components[key]=components.get(key,0.)+value
                    discounted_components[key]=discounted_components.get(key,0.)+discount*value
                episode_step+=1
                now=float(trial.time[0])
                stopped+=(now-last_time)*float(abs(float(trial.velocity[0,0]))<.01)
                last_time=now
                nearest=min(nearest,float(trial.state()[-1][0].norm()))
                detected|=bool(trial.detected[0])
                if done[0]:
                    info={k:v for k,v in infos[0].items() if k!='terminal_observation'}
                    info.update(stopped_seconds=stopped,min_ee_distance=nearest,ever_detected=detected,
                                difficulty=kind,evaluation_seed=seed,
                                ever_normal_entry=bool(trial.references[0].gripper.entry_state['entry_count']),
                                geometric_grasp=bool(trial.references[0].gripper.geometric_grasp),
                                episode_reward_components=components, discounted_return=discounted_return,
                                discounted_reward_components=discounted_components, initial_policy=initial_policy,
                                projection_scales=scales, endpoint_rejections=endpoint_rejections, failed_replans=failed_replans,
                                projection_fraction=float(np.mean(np.array(scales)<.999)) if scales else None)
                    rows.append(info)
                    break
        finally:
            trial.close()
    metrics=summarize(rows)
    for key in ('stopped_seconds','min_ee_distance','ever_detected','ever_normal_entry','geometric_grasp','projection_fraction'):
        values=[r[key] for r in rows if r[key] is not None]
        metrics[key+'_mean']=float(np.mean(values)) if values else None
    return dict(metrics=metrics,episodes=rows)


def run(config, phases, held_train, held_eval, bank, directory, *, device, seed,
        mixtures=MIXES, comparison=False, control=False, smoke=False):
    config=replace(config,learning_rate=1e-4,n_epochs=3)
    base=phases[0]
    if not control:
        if bank is None:
            raise ValueError('Generate and validate a pickup bank before curriculum training')
        for name,weights in mixtures.items():
            if len(weights)!=4 or not np.isfinite(weights).all() or min(weights)<0 or not np.isclose(sum(weights),1):
                raise ValueError(f'Invalid mixture {name}')
    budgets=(24,24,24,25)
    names=list(MIXES) if not control else ['control']
    first=[]
    for i,name in enumerate(names):
        steps=(2 if smoke else 97 if control else budgets[i])*4096
        first.append(replace(base,name=name,min_steps=0 if comparison or smoke else base.min_steps,
                             max_steps=steps if comparison or smoke else base.max_steps,
                             advance_rule='steps' if comparison or smoke else 'evaluation'))
    planned=first if comparison or smoke else first+list(phases[1:])
    if all(phase.pickup_only for phase in planned):
        held_train, held_eval = (), ()
    elif not held_train or not held_eval:
        raise ValueError('Transport phases require separate training and evaluation held-state banks')

    active=None
    def factory(*args,**kwargs):
        nonlocal active
        active=PickupEnv(*args,pickup_bank={} if control else bank['train'],mixtures={} if control else mixtures,**kwargs)
        active.eval_pickup_bank={} if control else bank['eval']
        return active
    def assess(model,c,held,seeds,dev,**kwargs):
        if not active.phase.pickup_only:
            return evaluate(model,c,held,seeds,dev,**kwargs)
        target={'1a':'A0','1b':'A1','1c':'A2'}.get(active.phase.name,'A3')
        normal=evaluation_for(active,model,c,seeds,'A3',dev)
        result=dict(pickup_probe=normal)
        if target!='A3':
            result['normal_A']=normal
            result['pickup_probe']=evaluation_for(active,model,c,seeds,target,dev)
        return result
    return train(config,held_train,held_eval,planned,directory,seed=seed,device=device,
                 rollout_steps=64,environment_factory=factory,diagnostics_factory=PickupDiagnostics,
                 evaluation_factory=assess,evaluation_mode='integration_smoke' if smoke else 'curriculum')
