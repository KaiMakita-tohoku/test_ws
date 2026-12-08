from dataclasses import replace
from pathlib import Path
from collections import defaultdict

import numpy as np

from .constrained import LagrangianPPO
from .integration_v15 import Diagnostics,SEEDS,settings
from .state import dump
from .experiment_logs import append_jsonl
from .training import model_hash
from .workflow import evaluate,fit

MODES={'V16-A':'angle','V16-B':'joint_rate','V16-C':'dls','V16-D':'qp'}


class VelocityDiagnostics(Diagnostics):
    def _on_rollout_start(self):
        super()._on_rollout_start()
        self.certification=[]
        self.ended=defaultdict(list)
        self.control=[]

    def _on_step(self):
        if not super()._on_step():
            return False
        infos,dones=self.locals['infos'],self.locals['dones']
        self.unfinished=len(dones)-int(np.sum(dones))
        for row,done in zip(infos,dones):
            if done and 'episode' in row:
                self.ended[row['reason']].append(row['episode']['l'])
            audit=row['reference_diagnostics']
            self.certification.append([audit.get('goal_projection_scale',1.)<.999,
                                        audit.get('reference_fallback',False),
                                        audit.get('replan_accepted',False)])
            a=row['action_adapter']
            if 'solver_converged' in a:
                self.control.append([a['solver_converged'],a['solver_infeasible'],
                                     a['numerical_fault'],a['solver_wall_s']])
        return True

    def _on_rollout_end(self):
        super()._on_rollout_end()
        ended=[v for rows in self.ended.values() for v in rows]
        arr=np.asarray(self.control)
        append_jsonl(self.directory/'velocity_updates.jsonl',dict(
            steps=self.model.num_timesteps,mode=self.training_env.velocity_mode,
            finished_lengths_by_reason=dict(self.ended),complete_episode_lengths=ended,
            unfinished_lanes_at_boundary=self.unfinished,
            projected_fallback_accepted_rates=np.asarray(self.certification).mean(0).tolist(),
            solver_convergence_infeasibility_fault_mean_s=arr.mean(0).tolist() if len(arr) else None))


def run(config,region,sensors,out,device,names=MODES,rollouts=16,steps=64,smoke=False):
    out=Path(out);out.mkdir()
    gamma,reward,freq,_,_=settings('V15-B')
    reports={}
    for name in names:
        model,report=fit(replace(config,gamma=gamma),region,reward,sensors,out/name,device,
            seed=42,rollouts=rollouts,_steps=steps,sde_freq=freq,smoke=smoke,
            settle_failure_time=True,workspace=MODES[name]=='dls',velocity_mode=MODES[name],
            cost_options={'cost_limit':.30},diagnostics_factory=VelocityDiagnostics)
        reports[name]=dict(initial=report['initial_weight_hash'],final=model_hash(model),
                           steps=model.num_timesteps,epochs=model._n_updates,multiplier=model.multiplier)
        dump(out/'comparison_receipts.json',reports)
        assert len({r['initial'] for r in reports.values()})==1
    return reports


def final(config,region,sensors,checkpoint,name,device,stochastic):
    gamma,reward,_,_,_=settings('V15-B')
    model=LagrangianPPO.load(checkpoint,device=device)
    mode=MODES[name]
    return evaluate(model,replace(config,gamma=gamma),region,reward,sensors,SEEDS,device,
                    settle_failure_time=True,workspace=mode=='dls',stochastic=stochastic,velocity_mode=mode)
