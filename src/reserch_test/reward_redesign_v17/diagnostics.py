"""CPU verification routines for the standalone notebook."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .off_policy_v17 import evaluate, make_env, train, load
from .replay_v17 import Replay, transition_end
from .sac_v17 import SAC
from .state import dump


def units(output):
    output=Path(output)
    obs=np.zeros((64,90),np.float32)
    action=np.zeros((64,5),np.float32)
    replay=Replay(65,90,17)
    replay.add(obs=obs,next_obs=obs,action=action,reward=np.ones(64),
               cost=np.linspace(0,1,64),mask=np.zeros(64),transition=np.arange(64))
    replay.add(obs=obs,next_obs=obs,action=action,transition=np.arange(64,128))
    assert replay.size==65 and replay.cursor==63 and set(replay.data['transition'])==set(range(63,128))
    info=dict(reason='timeout',terminal_observation=np.ones(90),**{'TimeLimit.truncated':True})
    terminal=transition_end(obs[0],True,info)
    assert terminal[1:]==(True,False,0.) and terminal[0].sum()==90
    assert transition_end(obs[0],True,dict(info,reason='external'))[1:]==(False,True,1.)
    replay.priorities([3,3,5],[1.,8.,float('nan')])
    ids,batch,weights,probs=replay.sample(40000,.4,True)
    measured=np.bincount(ids,minlength=65)/len(ids)
    theoretical=replay.tree[replay.leaves:replay.leaves+65]/replay.tree[1]
    error=float(abs(measured-theoretical).max())
    assert error<.006 and weights.max()==1
    np.testing.assert_allclose(weights,(probs.min()/probs)**.4,rtol=1e-6)
    uniform=Replay(65,90,17,0)
    uniform.add(obs=obs)
    uniform.priorities([1,3],[2,1e40])
    left=uniform.sample(40,prioritized=True)[0]
    uniform.rng=np.random.default_rng(17)
    np.testing.assert_array_equal(left,uniform.sample(40)[0])
    plain=SAC()
    constrained=SAC(constrained=True)
    constrained.multiplier=0.
    _,batch,weights,_=replay.sample(32)
    torch_batch={k:plain.tensor(v) for k,v in batch.items()}
    y,c=constrained.targets(torch_batch,torch.tensor(1.))
    constrained.rng.set_state(plain.rng.get_state())
    assert c.min()>=0 and c.max()<=1
    assert torch.equal(y[torch_batch['mask']==0],torch_batch['reward'][torch_batch['mask']==0])
    mean,logstd=plain.actor.network(plain.tensor(obs)).chunk(2,-1)
    noise=torch.full_like(mean,.5)
    output_action,logp,_=plain.actor(plain.tensor(obs),noise)
    normal=torch.distributions.Normal(mean,logstd.clamp(-20,2).exp())
    raw=mean+normal.scale*noise
    expected=(normal.log_prob(raw)-torch.log1p(-output_action.square())).sum(-1)
    torch.testing.assert_close(logp,expected)
    for _ in range(3):
        plain.update(batch,weights,batch['obs'])
        constrained.update(batch,weights,batch['obs'])
    for first,second in ((plain.actor,constrained.actor),(plain.reward,constrained.reward)):
        for p,q in zip(first.parameters(),second.parameters()):
            torch.testing.assert_close(p,q,rtol=0,atol=0)
    constrained.dual([1.]*100)
    raised=constrained.multiplier
    constrained.dual([0.]*100)
    assert constrained.multiplier<raised
    constrained.dual([])
    assert constrained.dual_updates==2
    for _ in range(100):
        constrained.dual([1.])
    assert constrained.multiplier==40.
    for _ in range(100):
        constrained.dual([0.])
    assert constrained.multiplier==0.
    dump(output/'sac_validation.json',dict(tanh_log_prob=True,terminal_target=True,updates=plain.updates))
    constrained_choice=constraint_choice()
    dump(output/'constrained_sac_validation.json',dict(lambda_zero_exact=True,cost_bounds=True,
         multiplier_increase_decrease=True,multiplier_caps=True,no_completion_skip=True,
         terminal_choice=constrained_choice))
    dump(output/'replay_buffer_validation.json',dict(lanes=64,wrap=True,terminal_observation=True,
         timeout_no_bootstrap=True,external_bootstrap=True))
    dump(output/'per_validation.json',dict(max_probability_error=error,batch=40000,
         alpha_zero_exact=True,duplicate_max=True,finite_priority=True,importance_weights=True))


def constraint_choice():
    """One-step continuous control with distinct safe, unsafe and idle choices."""
    def outcome(action):
        directed=action[:,0]>.15
        safe=directed & (abs(action[:,1])<.35)
        costly=directed & ~safe
        reward=np.where(safe,3.,np.where(costly,5.+2.*action[:,1],0.))
        return reward,costly,safe

    model=SAC(obs_dim=3,constrained=True)
    replay=Replay(16384,3,17)
    obs=np.ones((64,3),np.float32)
    measured=[]
    blocks=[]
    for step in range(256):
        action=model.action(obs)
        reward,cost,safe=outcome(action)
        replay.add(obs=obs,next_obs=obs,action=action,reward=reward,cost=cost,mask=np.zeros(64))
        measured.extend(cost.tolist())
        if (step+1)%64==0:
            model.dual(measured)
            phases=np.asarray(measured)
            blocks.append(dict(steps=(step+1)*64,cost=float(phases.mean()),
                               multiplier=model.multiplier))
            measured.clear()
        if step>=16:
            for _ in range(4):
                _,batch,w,_=replay.sample(128)
                model.update(batch,w,batch['obs'],False)
    grid=np.linspace(-1,1,41)
    actions=np.zeros((len(grid)**2,5),np.float32)
    actions[:,:2]=np.stack(np.meshgrid(grid,grid),-1).reshape(-1,2)
    _,truth,_=outcome(actions)
    with torch.no_grad():
        q=model.cost(model.tensor(np.ones((len(actions),3))),model.tensor(actions)).mean(-1).cpu().numpy()
    deterministic=model.action(obs,deterministic=True)
    reward,cost,safe=outcome(deterministic)
    return dict(training=blocks,deterministic_reward=float(reward.mean()),
                deterministic_violation=float(cost.mean()),deterministic_safe_success=float(safe.mean()),
                cost_mae=float(abs(q-truth).mean()),updates=model.updates)


def smoke(config, region, sensors, output):
    output=Path(output)
    results={}
    for name in ('V17-B','V17-C','V17-D'):
        path=output/name
        row=train(name,replace(config,duration=.4),region,sensors,path,steps=128,lanes=16,warmup=32,
                  capacity=256,batch_size=32,dual_interval=32,checkpoints=(),smoke=True)
        assert row['updates']==24
        if name!='V17-B':
            assert row['dual_updates']>=2
        a,r,c=load(path/'checkpoint_final.pt','cpu')
        b,s,_=load(path/'checkpoint_final.pt','cpu')
        for i in range(2):
            ids,batch,weights,_=r.sample(32,prioritized=name=='V17-D')
            other,_,_,_=s.sample(32,prioritized=name=='V17-D')
            np.testing.assert_array_equal(ids,other)
            left,_=a.update(batch,weights,batch['obs'])
            right,_=b.update(batch,weights,batch['obs'])
            np.testing.assert_array_equal(left,right)
        row.update(restored_steps=c['steps'],restored_updates=a.updates,exact_resampled_update=True)
        results[name]=row
    assert len({tuple(r['initial'].values()) for r in results.values()})==1
    dump(output/'cpu_smoke.json',results)


def markov(config, region, sensors, output):
    env=make_env(config,region,sensors,2,'cpu',False)
    try:
        env._reset_indices([0,1],[20000,20000])
        original=env.observation().cpu().numpy().copy()
        env.grasp_best[1]+=0.2
        modified=env.observation().cpu().numpy()
        changed=np.flatnonzero(original[1]!=modified[1]).tolist()
        assert changed==[89]
        env.grasp_best[1]-=.2
        from .velocity import update_reference
        arm=env.references[0].arm
        before=env.observation().cpu().numpy().copy()
        ref=arm.reference
        baseline=ref.q.copy() if arm.plan is None else arm.plan.at(arm.elapsed+config.dt)[0].copy()
        update_reference(arm,np.array([.10,.08,.05]),True)
        certified=arm.audit.get('reference_fallback') is False
        advanced=baseline if not certified else arm.plan.at(config.dt)[0]
        effect=float(np.linalg.norm(advanced-baseline))
        identical=bool(np.array_equal(before,env.observation().cpu().numpy()))
        assert identical and certified and effect>0
    finally:
        env.close()
    dump(Path(output)/'markov_validation.json',dict(observation_dim=90,
         grasp_record_indices=changed, augmented=False,
         certified_reference_alias=dict(equal_observation=identical,
              next_reference_position_difference_rad=effect,when_previous_plan_is_retained=True),
         observed_records=['best_progress','best_ee_linear','grasp_best'],
         observed_timing=['remaining_time','dwell','missing'], unresolved=[
             'C2 polynomial suffix, reference acceleration and time remaining',
             'sensor sample phase and raw debounce counters',
             'physical contacts']))

def exploration(config,region,sensors,output,trial=None,mode=None):
    results=[]
    for policy in (('gaussian','uniform','hold4','gsde4') if mode is None else (mode,)):
        for index in ((0,1) if trial is None else (trial,)):
            model=SAC()
            if policy=='gsde4':
                from stable_baselines3.sac.policies import SACPolicy
                import gymnasium as gym
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(42)
                    model=SACPolicy(gym.spaces.Box(-np.inf,np.inf,shape=(90,),dtype=np.float32),
                                    gym.spaces.Box(-1.,1.,shape=(5,),dtype=np.float32),
                                    lambda _:3e-4,use_sde=True)
            result=evaluate(model,config,region,sensors,'cpu',True,exploration=policy,trial=index,
                            representative=True)
            results.append(result)
    dump(Path(output)/('exploration_validation.json' if mode is None else f'explore_{mode}_{trial}.json'),results)


def benchmark(config,region,sensors,output):
    output=Path(output)
    results={}
    for ratio in (.125,.25,.5,1.):
        started=perf_counter()
        row=train('V17-D',replace(config,duration=.8),region,sensors,output/f'utd_{ratio:g}',
                  steps=256,lanes=16,warmup=32,capacity=256,batch_size=32,utd=ratio,
                  dual_interval=64,checkpoints=())
        results[str(ratio)]=dict(row,total_s=perf_counter()-started)
    dump(output/'utd_benchmark.json',results)


def rare(output):
    # Small diagnostic sensorimotor process with a narrow intermediate reward.
    # Actions are always sampled from the live actor.
    output=Path(output)
    rows={}
    replay_diagnostic={}
    for mode in ('uniform','constrained','per'):
        model=SAC(obs_dim=3,constrained=mode!='uniform',penalty=3. if mode=='uniform' else 0.)
        replay=Replay(4096,3,3)
        position=np.zeros(16)
        last=np.zeros(16,dtype=int)
        completed=[]
        curve=[]
        for step in range(256):
            obs=np.column_stack([position,last/20.,np.ones(16)])
            action=model.action(obs)
            after=np.maximum(0.,position+.16*action[:,0])
            danger=(after>.3)&(abs(action[:,1])>.7)
            crossed=(position<.45)&(after>=.45)
            success=(after>=.8)&~danger
            done=danger|success|(last==19)
            reward=2.*crossed+10.*success-.02
            following=np.column_stack([after,(last+1)/20.,np.ones(16)])
            replay.add(obs=obs,action=action,next_obs=following,reward=reward,cost=danger,mask=~done,
                       events=(crossed.astype(int)+2*success),transition=np.arange(step*16,(step+1)*16))
            completed.extend(danger[done].tolist())
            position=np.where(done,0,after)
            last=np.where(done,0,last+1)
            if step%32==31:
                model.dual(completed) if model.constrained else None
                completed.clear()
            if step>=8:
                ids,batch,w,_=replay.sample(64,.4+.6*step/256,mode=='per',track=True)
                _,unif,_,_=replay.sample(64)
                td,_=model.update(batch,w,unif['obs'],False)
                if mode=='per':
                    replay.priorities(ids,td)
            if step%16==15:
                n=replay.size
                samples=replay.data['uses'][:n]
                events=replay.data['events'][:n]
                curve.append(dict(transitions=n,multiplier=model.multiplier,
                    intermediate=int(np.count_nonzero(events&1)),success=int(np.count_nonzero(events&2)),
                    intermediate_samples=int(samples[(events&1)>0].sum()),
                    success_samples=int(samples[(events&2)>0].sum()),
                    cost_samples=int(samples[replay.data['cost'][:n]>0].sum())))
        rows[mode]=curve
        if mode=='per':
            indices=np.arange(replay.size)
            b={key:model.tensor(value[:replay.size]) for key,value in replay.data.items()}
            with torch.no_grad():
                yr,yc=model.targets(b,model.log_alpha.exp())
                qr=model.reward(b['obs'],b['action'])
                qc=model.cost(b['obs'],b['action'])
                dr=(qr-yr[:,None]).abs().amax(-1).cpu().numpy()
                dc=(qc-yc[:,None]).abs().amax(-1).cpu().numpy()
            masks={'intermediate':(replay.data['events'][:replay.size]&1)>0,
                   'terminal_violation':replay.data['cost'][:replay.size]>0}
            for key,score in [('reward',dr),('reward_plus_cost',dr+dc),
                              ('normalized',dr/max(dr.mean(),1e-6)+dc/max(dc.mean(),1e-6))]:
                replay.priorities(indices,score)
                probability=replay.tree[replay.leaves:replay.leaves+replay.size]/replay.tree[1]
                replay_diagnostic[key]=dict(ess=float(1/np.square(probability).sum()),
                    **{k:float(probability[v].sum()) for k,v in masks.items()})
    import gymnasium as gym
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv

    class Toy(gym.Env):
        observation_space=gym.spaces.Box(0.,1.,shape=(3,),dtype=np.float32)
        action_space=gym.spaces.Box(-1.,1.,shape=(5,),dtype=np.float32)

        def observation(self):
            return np.array([self.position,self.step_number/20.,1.],np.float32)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.position=0.
            self.step_number=0
            return self.observation(),{}

        def step(self,action):
            after=max(0.,self.position+.16*float(action[0]))
            danger=after>.3 and abs(action[1])>.7
            crossed=self.position<.45<=after
            success=after>=.8 and not danger
            self.position=after
            self.step_number+=1
            return self.observation(),float(2*crossed+10*success-.02-3*danger),bool(
                danger or success or self.step_number==20),False,dict(
                intermediate=crossed,success=success,cost=danger)

    class Collection(BaseCallback):
        def __init__(self):
            super().__init__()
            self.counts=dict(intermediate=0,success=0,cost=0)
            self.curve=[]
        def _on_step(self):
            for key in self.counts:
                self.counts[key]+=sum(info[key] for info in self.locals['infos'])
            if self.num_timesteps%256==0:
                self.curve.append(dict(transitions=self.num_timesteps,**self.counts))
            return True

    env=DummyVecEnv([Toy]*16)
    callback=Collection()
    try:
        PPO('MlpPolicy',env,n_steps=16,batch_size=64,n_epochs=3,seed=42,gamma=.995,
            device='cpu').learn(4096,callback=callback)
    finally:
        env.close()
    rows['ppo']=callback.curve
    dump(output/'rare_event_benchmark.json',rows)
    dump(output/'per_priority_diagnostic.json',replay_diagnostic)
    # Fixed behaviour prefix for a diagnostic of delayed reward and cost.
    # The return below assumes known trajectory rewards and zero entropy; it
    # measures the propagation horizon, not a corrected multi-step SAC update.
    reward=np.array([0,0,1,0,3],float)
    cost=np.array([0,0,0,0,1],float)
    dump(output/'credit_assignment_diagnostic.json',{
         str(n):dict(reward=float(reward[:n]@(.995**np.arange(n))),cost=float(cost[:n].sum()))
         for n in (1,3,5)})
