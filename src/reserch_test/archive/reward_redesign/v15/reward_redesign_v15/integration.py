"""The two experimental factors and paired default evaluation."""
from dataclasses import replace
from pathlib import Path

import numpy as np

from .extension import EventWindows
from .factorial import condition
from .experiment_logs import append_jsonl
from .state import dump
from .workflow import fit, evaluate
from .training import model_hash, rng_snapshot, rng_restore

CONDITIONS={'V15-A':(False,False),'V15-B':(True,False),'V15-C':(False,True),'V15-D':(True,True)}
SEEDS=tuple(range(20000,20020))


def settings(name):
    constrained,workspace=CONDITIONS[name]
    gamma,reward,freq=condition('V12-D')
    if constrained:
        reward=replace(reward,collision=0.,penetration=0.,outside=0.)
    return gamma,reward,freq,constrained,workspace


class Diagnostics(EventWindows):
    def _on_rollout_start(self):
        super()._on_rollout_start()
        self.action_summary=[]
        self.action_example=[]

    def _on_step(self):
        if not super()._on_step():
            return False
        for lane,row in enumerate(self.locals['infos']):
            adapter=row['action_adapter']
            actual=adapter['actual_ee']
            ref=row['reference_diagnostics']
            self.action_summary.append([float(np.linalg.norm(actual[:2])),abs(actual[2]),
                float(ref['max_joint_speed_rad_s']),float(ref['max_joint_acceleration_rad_s2']),
                float(adapter.get('speed_saturated',False)),float(adapter.get('limit_saturated',False))])
            if lane in (0,1) and len(self.telemetry)%8==1:
                self.action_example.append(dict(lane=lane,steps=self.model.num_timesteps,adapter=adapter,
                    actual_joint=row['joint_velocity_rad_s'],reference_diagnostics=ref))
        return True

    def _on_rollout_end(self):
        super()._on_rollout_end()
        values=np.asarray(self.action_summary)
        labels=('ee_m_s','ee_yaw_abs_rad_s','joint_max_rad_s','acceleration_max_rad_s2',
                'dls_speed_saturation','dls_limit_saturation')
        append_jsonl(self.directory/'workspace_updates.jsonl',dict(steps=self.model.num_timesteps,
            workspace=self.training_env.workspace,mean=dict(zip(labels,values.mean(0).tolist())),
            quantiles=dict(zip(labels,np.quantile(values,[.05,.5,.95],axis=0).T.tolist())),
            sampled_commands=self.action_example))

    def capture(self):
        count=len(self.rows)
        super().capture()
        if len(self.rows)>count and hasattr(self.model,'constraint_update'):
            append_jsonl(self.directory/'constraint_updates.jsonl',self.model.constraint_update)



def run(config,region,sensors,output,device,names=CONDITIONS,*,smoke=False,cost_limit=.3):
    output=Path(output)
    output.mkdir()
    receipts={}
    for name in names:
        gamma,reward,freq,constrained,workspace=settings(name)
        model,report=fit(replace(config,gamma=gamma),region,reward,sensors,output/name,device,
             seed=42,rollouts=1 if smoke else 16,_steps=2 if smoke else 64,sde_freq=freq,
             smoke=smoke,settle_failure_time=constrained,workspace=workspace,
             cost_options={'cost_limit':cost_limit} if constrained else None,diagnostics_factory=Diagnostics)
        receipts[name]=dict(initial=report['initial_weight_hash'],final=model_hash(model),
            steps=model.num_timesteps,epochs=model._n_updates)
        dump(output/'comparison_receipts.json',receipts)
        assert len({r['initial'] for r in receipts.values()})==1
    return receipts


def evaluate_checkpoint(config,region,sensors,path,name,device,*,stochastic=False):
    from stable_baselines3 import PPO
    from .constrained import LagrangianPPO
    gamma,reward,_,constrained,workspace=settings(name)
    model=(LagrangianPPO if constrained else PPO).load(path,device=device)
    saved=rng_snapshot()
    try:
        return evaluate(model,replace(config,gamma=gamma),region,reward,sensors,SEEDS,device,
                        settle_failure_time=constrained,workspace=workspace,stochastic=stochastic)
    finally:
        rng_restore(saved)
