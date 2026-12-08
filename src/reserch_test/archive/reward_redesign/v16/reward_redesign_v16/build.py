"""Rebuild the deployable v16 notebook from preserved v15 runtime and v16 modules."""
import ast
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
V15='planar_grasp_colab_single_ppo_reward_redesign_v15.ipynb'
OUT=ROOT/V15.replace('v15','v16')


def sub(source,old,new,n=1):
    assert source.count(old)==n,old
    return source.replace(old,new)


def build():
    path=ROOT/V15
    if not path.is_file():
        path=ROOT/'archive/reward_redesign/v15'/V15
    nb=json.loads(path.read_text())
    load=''.join(nb['cells'][1]['source'])
    archive=json.loads(ast.literal_eval(ast.parse(load).body[1].value.args[0]))
    sources=archive['sources']
    for name in ('velocity','validation_v16','exploration_v16','archive_analysis','integration'):
        tag='integration_v16' if name=='integration' else name
        sources['single_pickplace.'+tag]=(HERE/(name+'.py')).read_text()
    transport=sources['single_pickplace.transport']
    transport=sub(transport,'workspace=False,cost_options=None,**kwargs','workspace=False,cost_options=None,velocity_mode="angle",**kwargs')
    transport=sub(transport,'        self.workspace=workspace','        self.velocity_mode=velocity_mode\n        self.workspace=workspace')
    transport=sub(transport,'    def _decode_actions(self, actions):','''    def _local_limits(self):
        if hasattr(self,"velocity_angle_lower"):
            return
        limits=self.references[0].arm.model
        self.velocity_angle_lower=self.geometry.tensor(limits.lower[:4]).clone()
        self.velocity_angle_upper=self.geometry.tensor(limits.upper[:4]).clone()
        indices=[0,1,3]
        self.velocity_angle_lower[indices]=torch.maximum(self.velocity_angle_lower[indices],self.lower)
        self.velocity_angle_upper[indices]=torch.minimum(self.velocity_angle_upper[indices],self.upper)

    def _update_arm(self,active_ids,target_cpu,h_cpu):
        if self.velocity_mode not in ("joint_rate","qp"):
            return super()._update_arm(active_ids,target_cpu,h_cpu)
        from .velocity import update_reference
        from time import perf_counter
        started=perf_counter()
        for i in active_ids:
            arm=self.references[i].arm
            if not self.local_updated[i]:
                update_reference(arm,target_cpu[i],self.local_solved[i])
                self.local_updated[i]=True
            arm.advance(float(h_cpu[i]))
        self.profile['cpu_arm_s']+=perf_counter()-started
        self._read_arms()

    def _decode_actions(self, actions):''')
    transport=sub(transport,'        if self.workspace:\n            from .action_space import command','''        if self.velocity_mode in ("joint_rate","qp"):
            from .velocity import velocity_command
            from time import perf_counter
            self._local_limits()
            started=perf_counter()
            target,solved,self.workspace_command=velocity_command(self,actions[:,2:],self.velocity_mode=="qp")
            targets=target.cpu().numpy()
            self.local_solved=solved.cpu().tolist()
            self.local_updated=[False]*self.n
            self.workspace_command['solver_wall_s']=torch.full_like(solved,perf_counter()-started,dtype=self.q.dtype)
        elif self.workspace:
            from .action_space import command''')
    transport=sub(transport,"                stats['tracking_error']=ee-stats['requested']",
        '''                actual=self.qd[:,[0,1,3]] if self.velocity_mode=="joint_rate" else ee
                stats['tracking_error']=actual-stats['requested']
                stats['tracking_magnitude_error']=actual.norm(dim=-1)-stats['requested'].norm(dim=-1)
                dot=(actual*stats['requested']).sum(-1)
                product=actual.norm(dim=-1)*stats['requested'].norm(dim=-1)
                stats['tracking_angle_error']=torch.where(product>1e-9,
                    (dot/product.clamp_min(1e-9)).clamp(-1,1).acos(),-1.)
                if self.workspace or self.velocity_mode in ("joint_rate","qp"):
                    target=stats['predicted'][:,:2] if self.velocity_mode=="joint_rate" else stats['requested'][:,:2]
                    measured=ee[:,:2]
                    denom=target.norm(dim=1)*measured.norm(dim=1)
                    cosine=(target*measured).sum(dim=1)/denom.clamp_min(1e-9)
                    stats['ee_planar_direction_error']=torch.where(denom>1e-9,cosine.clamp(-1,1).acos(),-1.)
                    stats['ee_planar_magnitude_error']=measured.norm(dim=1)-target.norm(dim=1)''')
    transport=sub(transport,"            info['action_adapter']={key:value[index] for key,value in self.action_stats.items()}",
        """            info['action_adapter']={key:value[index] for key,value in self.action_stats.items()}
            info['action_adapter'].update(mode=self.velocity_mode,reference_position=self.u[index].cpu().tolist(),
                reference_velocity=self.ud[index].cpu().tolist(),reference_acceleration=self.ua[index].cpu().tolist(),
                actual_joint_acceleration=self.qdd[index].cpu().tolist())""")
    sources['single_pickplace.transport']=transport
    workflow=sources['single_pickplace.workflow']
    workflow=sub(workflow,'workspace=False,stochastic=False):','workspace=False,stochastic=False,velocity_mode="angle"):')
    workflow=sub(workflow,'settle_failure_time=settle_failure_time,workspace=workspace)','settle_failure_time=settle_failure_time,workspace=workspace,velocity_mode=velocity_mode)')
    workflow=sub(workflow,'workspace=False,cost_options=None):','workspace=False,cost_options=None,velocity_mode="angle"):')
    workflow=sub(workflow,'workspace=workspace,cost_options=cost_options,**options','workspace=workspace,cost_options=cost_options,velocity_mode=velocity_mode,**options')
    workflow=sub(workflow,'seeds,dev,distance_mode,settle_failure_time,workspace)','seeds,dev,distance_mode,settle_failure_time,workspace,velocity_mode=velocity_mode)')
    workflow=sub(workflow,'workspace=workspace,cost_options=cost_options,\n','workspace=workspace,cost_options=cost_options,velocity_mode=velocity_mode,\n')
    sources['single_pickplace.workflow']=workflow
    # Store variable event windows without changing the PPO buffers.
    event=sources['single_pickplace.extension']
    event=sub(event,"'collision', 'penetration')","'collision', 'penetration', 'holding_failure')")
    event=sub(event,"bool(info['finger_penetration']))))","bool(info['finger_penetration']),info['reason']=='holding_failure')))")
    event=sub(event,'deque(maxlen=radius)','deque(maxlen=max(radius,20))')
    event=sub(event,"rows=[*self.history[lane],row]))",
        "rows=[*(list(self.history[lane])[-20:] if set(rising)&{'moving_grasp','truth_pickup'} else list(self.history[lane])[-self.radius:]),row],post=50 if set(rising)&{'moving_grasp','truth_pickup'} else self.radius))")
    event=sub(event,"event['center']+self.radius","event['center']+event['post']")
    event=sub(event,"row['actual_gae'] = float(advantages.flat[offset])",
              "row['actual_gae'] = float(advantages.flat[offset])\n                row['actor_sample_log_probability'] = float(self.model.rollout_buffer.log_probs.flat[offset])")
    sources['single_pickplace.extension']=event
    # The compact reset metadata is still backed by the legacy single-plan codec.
    env=sources['single_pickplace.env']
    env=sub(env,"'coeff':ref.arm.plan.coeff.tolist(),'elapsed':ref.arm.elapsed",
             "'coeff':ref.arm.plan.coeff.tolist() if hasattr(ref.arm.plan,'coeff') else [ref.arm.plan.first.coeff.tolist(),ref.arm.plan.brake.coeff.tolist()],'elapsed':ref.arm.elapsed")
    sources['single_pickplace.env']=env
    state=sources['single_pickplace.state']
    state=sub(state,"'plan':None if arm.plan is None else {'coeff':arm.plan.coeff.copy(),'goal':arm.plan.goal.copy(),'duration':arm.plan.duration}",
              "'plan':encode_plan(arm.plan)")
    state=sub(state,"    env.state();grip=env.gripper;arm=env.arm",
              "    from .velocity import encode_plan\n    env.state();grip=env.gripper;arm=env.arm")
    a=state.index("    arm.plan=None\n    if state['plan'] is not None:")
    b=state.index("    for key,value in state['gripper'].items():",a)
    state=state[:a]+"    from .velocity import decode_plan\n    arm.plan=decode_plan(state['plan'])\n"+state[b:]
    sources['single_pickplace.state']=state
    for key,code in sources.items():
        compile(code,key,'exec')
    loader="import json\nARCHIVE=json.loads("+repr(json.dumps(archive))+")\n_loader={}\n"+load.split('_loader={}\n',1)[1]
    for i,text in ((1,loader),(2,(HERE/'cell.py').read_text())):
        compile(text,f'cell {i}','exec')
        nb['cells'][i].update(source=text.splitlines(True),id=f'v16-{i}',outputs=[],execution_count=None)
    OUT.write_text(json.dumps(nb,ensure_ascii=False))


if __name__=='__main__':
    build()
