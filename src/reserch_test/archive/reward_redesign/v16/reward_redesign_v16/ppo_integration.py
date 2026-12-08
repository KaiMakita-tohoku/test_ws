"""Check on-policy likelihood, noise cadence and checkpoint roundtrip with V16-D."""
from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

here=Path(__file__).resolve().parent
sys.argv=[sys.argv[0],'ppo_check']
import run_cpu as runtime
from single_pickplace.constrained import LagrangianPPO
from single_pickplace.integration_v15 import settings
from single_pickplace.state import dump
from single_pickplace.training import make_model
from single_pickplace.transport import TransportEnv


class Receipt(BaseCallback):
    def _on_rollout_start(self):
        self.noise=[]
        self.previous=None

    def _on_step(self):
        matrix=self.model.policy.action_dist.exploration_matrices
        self.noise.append(matrix is not self.previous)
        self.previous=matrix
        return True

    def _on_rollout_end(self):
        buf=self.model.rollout_buffer
        o=torch.as_tensor(buf.observations.reshape(-1,90),device=self.model.device)
        a=torch.as_tensor(buf.actions.reshape(-1,5),device=self.model.device)
        with torch.no_grad():
            _,log,_=self.model.policy.evaluate_actions(o,a)
        self.ratio_error=float(np.max(np.abs(np.exp(log.numpy()-buf.log_probs.ravel())-1)))
        assert self.ratio_error<1e-4
        assert np.flatnonzero(self.noise).tolist()==[0,4]


gamma,reward,freq,_,_=settings('V15-B')
cfg=replace(runtime.cfg,gamma=gamma,duration=.4,learning_rate=1e-4,n_epochs=3,batch_size=16)
env=TransportEnv(cfg,4,'cpu',runtime.reg,reward,runtime.sensors,velocity_mode='qp',
    cost_options={'cost_limit':.30},settle_failure_time=True)
try:
    model=make_model(env,cfg,42,'cpu',rollout_steps=8,sde_freq=freq)
    receipt=Receipt()
    model.learn(32,callback=receipt)
    model_dump={}
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'model.zip'
        model.save(path)
        clone=LagrangianPPO.load(path,device='cpu')
        assert clone.multiplier==model.multiplier and clone.num_timesteps==32
        for key in ('policy','cost_critic'):
            assert all(torch.equal(t,getattr(clone,key).state_dict()[n])
                       for n,t in getattr(model,key).state_dict().items())
        for key in ('policy.optimizer','cost_optimizer'):
            def optimizer(obj):
                return obj.policy.optimizer if key=='policy.optimizer' else obj.cost_optimizer
            a,b=(optimizer(x).state_dict() for x in (model,clone))
            assert a['param_groups']==b['param_groups'] and a['state'].keys()==b['state'].keys()
            for parameter in a['state']:
                assert all(torch.equal(t,b['state'][parameter][n]) for n,t in a['state'][parameter].items())
    dump(here/'ppo_integration.json',dict(actor_ratio_max_error=receipt.ratio_error,
        gsde_resampling=[0,4],restored_model_and_optimizers=True,multiplier=model.multiplier,steps=model.num_timesteps))
finally:
    env.close()
