"""PPO-Lagrangian and SAC-Lagrangian experiments on the shared transport runtime."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .constrained import LagrangianPPO
from .integration_v15 import settings
from .integration_v16 import VelocityDiagnostics
from .off_policy_v17 import train, load, make_env
from .state import dump
from .training import model_hash
from .workflow import evaluate, fit

MODES={'V18-A':'qp','V18-B':'qp_observed','V18-C':'jerk','V18-D':'jerk'}


def run(config,region,sensors,out,device,names=tuple(MODES),smoke=False):
    out=Path(out)
    out.mkdir(exist_ok=False)
    gamma,reward,freq,_,_=settings('V15-B')
    config=replace(config,gamma=gamma,duration=.4 if smoke else config.duration)
    receipts={}
    for name in names:
        mode=MODES[name]
        path=out/name
        if name=='V18-D':
            short=dict(steps=128,lanes=16,warmup=32,capacity=256,batch_size=32,dual_interval=32,
                       checkpoints=(),smoke=True) if smoke else {}
            row=train('V17-C',config,region,sensors,path,device,velocity_mode=mode,**short)
            row['condition']=name
            if smoke:
                model,replay,_=load(path/'checkpoint_final.pt',device)
                _,batch,weights,_=replay.sample(32)
                model.update(batch,weights,batch['obs'])
                assert replay.data['obs'].shape[1]==141
                assert row['steps']==128 and row['updates']==24 and row['dual_updates']>=2
                row['restored_updates']=model.updates
                row['observation_dim']=141
        else:
            count,rollout=(4,4) if smoke and name in ('V18-B','V18-C') else ((1,4) if smoke else (16,64))
            model,report=fit(config,region,reward,sensors,path,device,seed=42,rollouts=count,_steps=rollout,
                sde_freq=freq,smoke=smoke,settle_failure_time=True,cost_options={'cost_limit':.30},
                velocity_mode=mode,diagnostics_factory=VelocityDiagnostics)
            row=dict(initial=report['initial_weight_hash'],final=model_hash(model),steps=model.num_timesteps,
                updates=model._n_updates,multiplier=model.multiplier,observation_dim=model.observation_space.shape[0])
            if smoke:
                checkpoint=path/'1_transport_single_ppo.zip'
                env=make_env(config,region,sensors,64,device,True,mode)
                try:
                    restored=LagrangianPPO.load(checkpoint,env=env,device=device)
                    initial=model_hash(restored)
                    before=restored.num_timesteps
                    restored.learn(64*rollout,reset_num_timesteps=False)
                    assert restored.num_timesteps==before+64*rollout and model_hash(restored)!=initial
                    row['restored_steps']=restored.num_timesteps
                finally:
                    env.close()
        receipts[name]=row
        dump(out/'receipts.json',receipts)
    if {'V18-B','V18-C'}<=receipts.keys():
        assert receipts['V18-B']['initial']==receipts['V18-C']['initial']
    return receipts


def final(config,region,sensors,path,name,device,stochastic):
    from .off_policy_v17 import evaluate as evaluate_sac
    mode=MODES[name]
    if name=='V18-D':
        model,_,_=load(path,device)
        return evaluate_sac(model,config,region,sensors,device,stochastic,velocity_mode=mode)
    gamma,reward,_,_,_=settings('V15-B')
    seeds=range(20000,20020)
    model=LagrangianPPO.load(path,device=device)
    return evaluate(model,replace(config,gamma=gamma),region,reward,sensors,seeds,device,
                    settle_failure_time=True,stochastic=stochastic,velocity_mode=mode)
