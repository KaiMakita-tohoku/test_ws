"""Numerical and learning receipts for the adapter and constrained update."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from .action_space import DEFAULT_SCALE, DAMPING, YAW_LEVER, command, jacobian
from .constrained import LagrangianPPO, cost_gae, dual_update
from .factorial import condition
from .state import dump
from .transport import TransportEnv


class Choice(gym.Env):
    """Three choices, including a dangerous high intermediate reward."""
    observation_space=gym.spaces.Box(0.,1.,(2,),dtype=np.float32)
    action_space=gym.spaces.Discrete(3)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self.danger=False
        return np.array([1.,0.],np.float32),{}

    def step(self,action):
        if self.danger:
            return np.array([0.,1.],np.float32),0.,True,False,{'reason':'body_collision'}
        if action==2:
            self.danger=True
            return np.array([0.,1.],np.float32),4.2,False,False,{'reason':'running'}
        return np.array([1.,0.],np.float32),4. if action==1 else .1,True,False,{'reason':'success' if action==1 else 'timeout'}


def state_equal(a,b):
    return all(torch.equal(value,b[key]) for key,value in a.items())


def constrained_checks(output,training_steps=16384):
    torch.set_num_threads(1)
    kwargs=dict(n_steps=16,batch_size=64,n_epochs=3,seed=42,device='cpu',gamma=.995,learning_rate=.001)
    ordinary=PPO('MlpPolicy',DummyVecEnv([Choice]*8),**kwargs)
    ordinary.learn(128)
    zero=LagrangianPPO('MlpPolicy',DummyVecEnv([Choice]*8),initial_multiplier=0.,dual_lr=0.,**kwargs)
    zero.learn(128)
    assert state_equal(zero.policy.state_dict(),ordinary.policy.state_dict())
    estimates={}
    for limit in (.1,.3,.5):
        model=LagrangianPPO('MlpPolicy',DummyVecEnv([Choice]*8),cost_limit=limit,initial_multiplier=3.,
                             dual_lr=.25,**kwargs)
        rows=[]
        with torch.no_grad():
            prior=model.policy.get_distribution(torch.tensor([[1.,0.]])).distribution.probs[0].tolist()
        before={k:v.clone() for k,v in model.cost_critic.state_dict().items()}
        reward_before={k:v.clone() for k,v in model.policy.value_net.state_dict().items()}
        for _ in range(training_steps//1024):
            model.learn(1024,reset_num_timesteps=False)
            rows.append(model.constraint_update)
        assert not state_equal(before,model.cost_critic.state_dict())
        assert not state_equal(reward_before,model.policy.value_net.state_dict())
        with torch.no_grad():
            probs=model.policy.get_distribution(torch.tensor([[1.,0.]])).distribution.probs[0].tolist()
            values=model.cost_values(np.array([[1.,0.],[0.,1.]],np.float32)).tolist()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'learner'
            model.save(path)
            restored=LagrangianPPO.load(path,device='cpu')
            assert restored.multiplier==model.multiplier
            assert state_equal(model.cost_critic.state_dict(),restored.cost_critic.state_dict())
            assert state_equal(model.policy.state_dict(),restored.policy.state_dict())
            for left,right in ((model.policy.optimizer,restored.policy.optimizer),(model.cost_optimizer,restored.cost_optimizer)):
                a,b=left.state_dict(),right.state_dict()
                assert a['param_groups']==b['param_groups'] and a['state'].keys()==b['state'].keys()
                for key in a['state']:
                    assert state_equal(a['state'][key],b['state'][key])
        estimates[str(limit)]=dict(initial_action_probabilities=prior,final_action_probabilities=probs,
             cost_values=values,updates=rows,terminal_test_greedy_action=int(np.argmax(probs)),checkpoint_roundtrip=True)
    assert estimates['0.3']['terminal_test_greedy_action']==1
    assert estimates['0.3']['final_action_probabilities'][2]<=.3
    assert dual_update(1.,2.,.7,.3,40)>1.
    assert dual_update(1.,2.,.2,.3,40)<1.
    assert dual_update(.1,2.,0.,.3,40)==0.
    x=np.array([[0.],[1.],[0.]],np.float32)
    a,ret=cost_gae(x,np.zeros_like(x),np.array([[.0],[.0],[.4]]),np.array([[False],[True],[False]]),1.)
    assert np.allclose(ret[:,0],[1.,1.,.4])
    data=dict(zero_multiplier_actor_update_exact=True,critic_updates=True,dual_bounds=True,
              episodic_costs_and_bootstrap=True,toy=estimates)
    dump(Path(output)/'constrained_ppo_validation.json',data)
    return data


def validate_action(config,region,sensors,output):
    gamma,reward,_=condition('V12-D')
    config=replace(config,gamma=gamma)
    env=TransportEnv(config,20,'cpu',region,reward,sensors,evaluation=True,capture_trace=True)
    try:
        env._reset_indices(list(range(20)),list(range(20000,20020)))
        kin=env.references[0].arm.kin
        trials=[]
        rng=np.random.default_rng(22)
        for _ in range(120):
            candidate=rng.uniform(env.lower.cpu().numpy(),env.upper.cpu().numpy())
            try:
                trials.append(kin.full(candidate))
            except ValueError:
                pass
        trials=np.asarray(trials)
        q=env.geometry.tensor(trials)
        j,_,valid=jacobian(env.geometry,q)
        errors=[]
        eps=1e-5
        for i,state in enumerate(trials):
            if not valid[i]:
                continue
            u=state[[0,1,3]]
            for k in range(3):
                d=np.eye(3)[k]*eps
                try:
                    adjacent=[kin.full(u+d),kin.full(u-d)]
                except ValueError:
                    continue
                tool,yaw,_=env.geometry.fk(env.geometry.tensor(adjacent))
                delta=yaw[0]-yaw[1]
                fd=torch.cat((tool[0,:2]-tool[1,:2],torch.atan2(delta.sin(),delta.cos()).reshape(1)))/(2*eps)
                errors.append(float((fd-j[i,:,k]).abs().max()))
        assert len(errors)>=24 and max(errors)<2e-5
        results={}
        rng=np.random.default_rng(78)
        actions=np.clip(rng.normal(0,1,(24,20,5)),-1,1)
        actions[:,:,:2]=[-1.,0.]
        for use_workspace in (False,True):
            env.workspace=use_workspace
            env._reset_indices(list(range(20)),list(range(20000,20020)))
            raw=[]
            prior=env.qd.clone()
            for controls in actions:
                _,_,_,infos=env.step(controls)
                acceleration=(env.qd-prior).abs()/config.dt
                prior=env.qd.clone()
                for lane,row in enumerate(infos):
                    ref=row['reference_diagnostics']
                    raw.append(dict(**row['action_adapter'],joint_speed=row['joint_velocity_rad_s'],
                        acceleration_proxy=acceleration[lane].tolist(),
                        model_certified_acceleration=ref['max_joint_acceleration_rad_s2'],
                        model_certified_speed=ref['max_joint_speed_rad_s'],
                        acceleration_limited=ref['acceleration_restriction_rad_s2']>1e-8))
            recorded=np.asarray([r['actual_ee'] for r in raw])
            rate=np.linalg.norm(recorded[:,:2],axis=1)
            hints=[r for r in raw if 'tracking_error' in r]
            results['workspace' if use_workspace else 'joint']=dict(n=len(raw),
                ee_rms_m_s=float(np.sqrt(np.mean(rate**2))),yaw_rms_rad_s=float(np.sqrt(np.mean(recorded[:,2]**2))),
                ee_speed_quantiles_m_s=np.quantile(rate,[.05,.5,.95]).tolist(),
                mean_abs_joint_speed=np.abs([r['joint_speed'] for r in raw]).mean(0).tolist(),
                joint_speed_limit_rate=float(np.mean([r['model_certified_speed']>=config.joint_speed*.99 for r in raw])),
                joint_acceleration_limit_rate=float(np.mean([r['model_certified_acceleration']>=config.joint_acceleration*.99 for r in raw])),
                acceleration_intent_limit_rate=float(np.mean([r['acceleration_limited'] for r in raw])),
                speed_command_limit_rate=float(np.mean([r['speed_saturated'] for r in hints])) if hints else None,
                position_command_limit_rate=float(np.mean([r['limit_saturated'] for r in hints])) if hints else None,
                rows=raw)
            assert max(r['model_certified_speed'] for r in raw)<=config.joint_speed+1e-6
            assert max(r['model_certified_acceleration'] for r in raw)<=config.joint_acceleration+1e-5
        data=dict(validated_derivatives=len(errors),max_jacobian_error=max(errors),
                  yaw_lever_m=YAW_LEVER,scale=DEFAULT_SCALE,damping=DAMPING,results=results)
        dump(Path(output)/'action_space_validation.json',data)
        return data
    finally:
        env.close()
