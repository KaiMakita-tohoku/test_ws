from pathlib import Path
import json
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'reward_redesign_v27'))
from runner27 import v25, environment, Settings
from algorithm23 import Capture23, ScaledHeads, StablePolicy, StablePPO
from core import gae
from novelty28 import Counts, RND, encode, gate

OUT=HERE/'results'
CONDITIONS=('A','B','C')


def save(name,result):
    p=OUT/name
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return result


class IntrinsicHead(ScaledHeads):
    def __init__(self,width):
        # One independent PopArt output, with zero initial value.
        torch.nn.Linear.__init__(self,width,1)
        for key,val in [('mu',torch.zeros(1)),('sigma',torch.ones(1)),('seen',torch.zeros(()))]:
            self.register_buffer(key,val)
        with torch.no_grad():
            self.weight.zero_()
            self.bias.zero_()


class IntrinsicPolicy(StablePolicy):
    def _build(self,schedule):
        super()._build(schedule)
        self.exploration_head=IntrinsicHead(self.value_net.in_features)
        self.exploration_optimizer=torch.optim.Adam(self.exploration_head.parameters(),lr=3e-4)

    def groups(self):
        actor,critic=super().groups()
        intrinsic={id(p) for p in getattr(self,'exploration_head',torch.nn.Module()).parameters()}
        return actor,[p for p in critic if id(p) not in intrinsic]

    def exploration_value(self,obs):
        # The auxiliary value loss cannot alter the four external heads
        # or their feature trunk. Only the auxiliary output is updated.
        with torch.no_grad():
            features=self.extract_features(obs,self.vf_features_extractor)
            latent=self.mlp_extractor.forward_critic(features)
        return self.exploration_head.components(latent)


class Capture28(Capture23):
    def __init__(self,kind,alpha=.1,gamma=.995):
        super().__init__()
        self.kind,self.alpha,self.gamma=kind,alpha,gamma
        self.intrinsic=None

    def _on_training_start(self):
        if self.intrinsic is None:
            if self.kind=='B':
                self.intrinsic=Counts(self.model.n_envs)
            elif self.kind=='C':
                self.intrinsic=RND(device=self.model.device)

    def _on_step(self):
        result=super()._on_step()
        row=self.rows[-1]
        infos=self.locals['infos']
        obs=row['next_obs'].copy()
        done=row['done']
        for i in np.flatnonzero(done):
            obs[i]=infos[i]['terminal_observation']
        x=encode(obs)
        if self.kind=='A':
            novelty=np.zeros(len(x),np.float32)
            error=novelty
        elif self.kind=='B':
            novelty=self.intrinsic.score(x,done)
            error=novelty
        else:
            novelty,error=self.intrinsic.score(x)
        # Terminal observation's held bit describes the terminal transition,
        # not the first observation of the next episode.
        held=np.asarray(row['held'],bool)|getattr(self,'held_once',np.zeros(len(x),bool))
        self.held_once=held&~done
        intrinsic=gate(novelty,obs,np.asarray(row['safety'])>0,held)
        row.update(novelty_x=x,intrinsic_reward=intrinsic,intrinsic_raw=error,
                   next_held=held,clipped_novelty=novelty)
        if self.kind!='A':
            p=self.model.policy
            with torch.no_grad():
                value=p.exploration_value(p.obs_to_tensor(row['observations'])[0]).cpu().numpy()
                next_value=p.exploration_value(p.obs_to_tensor(obs)[0]).cpu().numpy()
            next_value[done&~np.asarray(row['truncated'],bool)]=0
            row.update(exploration_value=value,exploration_next_value=next_value)
        return result

    def _on_rollout_end(self):
        super()._on_rollout_end()
        if self.kind=='A':
            return
        d=self.data
        intrinsic=d['intrinsic_reward'][...,None]
        adv,td=gae(intrinsic,d['exploration_value'],d['exploration_next_value'],d['done'],self.gamma)
        # An explicit floor preserves small signals when beta is small.
        normal=np.clip((adv-adv.mean())/max(float(adv.std()),.1),-5,5)
        mixed=normal*self.alpha
        d.update(exploration_advantage=adv,exploration_td=td,exploration_return=adv+d['exploration_value'],
                 exploration_normalized=normal,exploration_mixed=mixed)
        if self.alpha!=0.0:
            d['mixed_heads']=np.concatenate((d['mixed_heads'],mixed),-1)
            d['actor_advantage']=d['mixed_heads'].sum(-1)


def build(kind,device='cpu',backend='numba',n_envs=64):
    from runner27 import build as old, PROFILES
    model,env,cfg=old(PROFILES['E0'],n_envs,backend,device,True)
    if kind=='A':
        return model,env,cfg
    from update28 import IntrinsicPPO
    from single_pickplace.training import rng_snapshot,rng_restore
    rng=rng_snapshot()
    options=v25.SETTINGS
    aux=IntrinsicPPO(IntrinsicPolicy,env,learning_rate=options['lr'],n_steps=64,batch_size=options['batch_size'],
        n_epochs=options['epochs'],gamma=options['gamma'],gae_lambda=options['gae_lambda'],clip_range=.2,
        seed=42,policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64])),device=device,use_sde=True,sde_sample_freq=4)
    aux.policy.load_state_dict(model.policy.state_dict(),strict=False)
    rng_restore(rng)
    for k in ('mixing','critic_config','normalizer','event_history','surgery','projection_strength'):
        setattr(aux,k,getattr(model,k))
    return aux,env,cfg


def train(kind,backend='numba',device='cpu',budget=4096,tag='cpu_matched',evaluation=True):
    if budget<=0 or budget%4096:
        raise ValueError('Use complete 4096-transition rollouts')
    if tag=='gpu' and (not device.startswith('cuda') or not torch.cuda.is_available()):
        raise RuntimeError('GPU comparison requires CUDA')
    model,env,cfg=build(kind,device,backend)
    folder=OUT/tag/kind
    folder.mkdir(parents=True,exist_ok=False)
    cb=Capture28(kind)
    model.c2_backend=env.c2_backend
    model.intrinsic_config=dict(kind=kind,features='Z2',alpha=cb.alpha,gamma=cb.gamma,
                                gate='terminal and post-grasp',scale=1.)
    from runner23 import actor_hash
    actor_initial=actor_hash(model.policy)
    env.seed(42)
    try:
        v25.atomic_save(model,folder)
        for i in range(4096,budget+1,4096):
            print(kind,i,flush=True)
            start=time.perf_counter()
            model.learn(4096,reset_num_timesteps=False,callback=cb)
            elapsed=time.perf_counter()-start
            data=cb.data
            rnd_check=None
            rnd_s=0.
            if kind=='C':
                frozen=data['intrinsic_reward'].copy()
                t=time.perf_counter()
                cb.intrinsic.fit(data['novelty_x'].reshape(-1,data['novelty_x'].shape[-1]))
                rnd_s=time.perf_counter()-t
                np.testing.assert_array_equal(frozen,data['intrinsic_reward'])
                rnd_check=dict(rollout_reward_immutable=True)
            model.intrinsic_seen=cb.held_once
            state=(dict(global_counts=cb.intrinsic.global_counts,local=cb.intrinsic.local) if kind=='B'
                   else cb.intrinsic.snapshot() if kind=='C' else None)
            if state is not None:
                torch.save(state,folder/f'novelty_{i}.pt')
            v25.atomic_save(model,folder)
            timing=dict(seconds=elapsed,rnd_fit_seconds=rnd_s,throughput=4096/(elapsed+rnd_s),
                        arm_seconds=env.profile.get('cpu_arm_s'))
            save(f'{tag}/{kind}/summary_{i}.json',dict(condition=kind,transitions=i,config=model.intrinsic_config,
                 c2=env.c2_backend,actor_initial=actor_initial,rnd_check=rnd_check,ppo=data['ppo'],performance=timing))
            np.savez_compressed(folder/f'rollout_{i}.npz',**{k:v for k,v in data.items() if isinstance(v,np.ndarray)})
        if evaluation:
            _,c,r,s,_=v25.load()
            # The same stochastic and deterministic evaluation seeds are held
            # out from optimization. No novelty module is invoked in evaluation.
            out={mode:v25.evaluate(model,'V25-A',list(range(88200,88220)),stochastic,c,r,s,device)
                 for mode,stochastic in [('deterministic',False),('stochastic',True)]}
            save(f'{tag}/{kind}/evaluation_{budget}.json',out)
        return v25.read(folder/f'summary_{budget}.json')
    finally:
        env.close()
