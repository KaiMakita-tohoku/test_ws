"""Extend the v14 embedded runtime. No external files are used on Colab."""
import ast
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
V14='planar_grasp_colab_single_ppo_reward_redesign_v14.ipynb'
OUT=ROOT/V14.replace('v14','v15')


def sub(source,old,new,n=1):
    assert source.count(old)==n,old
    return source.replace(old,new)


def build():
    path=ROOT/V14
    if not path.is_file():
        path=ROOT/'archive/reward_redesign/v14'/V14
    nb=json.loads(path.read_text())
    load=''.join(nb['cells'][1]['source'])
    archive=json.loads(ast.literal_eval(ast.parse(load).body[1].value.args[0]))
    sources=archive['sources']
    for name in ('constrained','action_space','integration','validation_v15','exploration_v15','baseline'):
        target='integration_v15' if name=='integration' else name
        sources['single_pickplace.'+target]=(HERE/(name+'.py')).read_text()

    transport=sources['single_pickplace.transport']
    transport=sub(transport,'settle_failure_time=False,**kwargs','settle_failure_time=False,workspace=False,cost_options=None,**kwargs')
    transport=sub(transport,'        self.distance_mode=distance_mode','''        self.workspace=workspace
        self.cost_options=cost_options
        self.distance_mode=distance_mode''')
    transport=sub(transport,'    def _augment_info(self,index,info,done):','''    def _decode_actions(self, actions):
        applied, targets, duration, totals=super()._decode_actions(actions)
        self.workspace_command=None
        if self.capture_trace:
            self.action_start_tool,self.action_start_yaw,_=self.geometry.fk(self.q)
            self.action_elapsed=self.time.clone()
            self.normalized_command=actions
        if self.workspace:
            from .action_space import command
            target,self.workspace_command=command(self,actions[:,2:])
            targets=target.cpu().numpy()
        return applied,targets,duration,totals

    def _build_infos(self,state,totals):
        if self.capture_trace:
            tool,yaw,_=self.geometry.fk(self.q)
            dyaw=yaw-self.action_start_yaw
            elapsed=(self.time-self.action_elapsed).clamp_min(1e-10)
            ee=torch.cat((tool[:,:2]-self.action_start_tool[:,:2],
                          torch.atan2(dyaw.sin(),dyaw.cos())[:,None]),dim=1)/elapsed[:,None]
            stats={'actual_ee':ee,'actor_action':self.normalized_command}
            if self.workspace_command is not None:
                stats.update(self.workspace_command)
                stats['tracking_error']=ee-stats['requested']
            self.action_stats={key:value.detach().cpu().tolist() for key,value in stats.items()}
        return super()._build_infos(state,totals)

    def _augment_info(self,index,info,done):
        from .constrained import UNSAFE
        info['safety_cost']=float(bool(done) and info['reason'] in UNSAFE)
        if self.capture_trace:
            info['action_adapter']={key:value[index] for key,value in self.action_stats.items()}''')
    sources['single_pickplace.transport']=transport
    training=sources['single_pickplace.training']
    training=sub(training,"    model=PPO('MlpPolicy',env,learning_rate=",'''    options=getattr(env,'cost_options',None)
    from .constrained import LagrangianPPO
    learner=PPO if options is None else LagrangianPPO
    model=learner('MlpPolicy',env,learning_rate=''')
    training=sub(training,'use_sde=bool(sde_freq),sde_sample_freq=sde_freq or -1)',
                 'use_sde=bool(sde_freq),sde_sample_freq=sde_freq or -1,**(options or {}))')
    sources['single_pickplace.training']=training

    workflow=sources['single_pickplace.workflow']
    workflow=sub(workflow,'device,distance_mode="D0",settle_failure_time=False):',
                 'device,distance_mode="D0",settle_failure_time=False,workspace=False,stochastic=False):')
    workflow=sub(workflow,'distance_mode=distance_mode,settle_failure_time=settle_failure_time)',
                 'distance_mode=distance_mode,settle_failure_time=settle_failure_time,workspace=workspace)')
    workflow=sub(workflow,'            trace=rollout(env,lambda obs,*_:model.predict(obs,deterministic=True)[0],config.gamma,value_model=model)', '''            if stochastic:
                torch.manual_seed(int(seed)+100000)
            def policy_actions(observation,step,_env):
                if stochastic and model.use_sde and step%model.sde_sample_freq==0:
                    model.policy.reset_noise(1)
                return model.predict(observation,deterministic=not stochastic)[0]
            trace=rollout(env,policy_actions,config.gamma,value_model=model)''')
    workflow=sub(workflow,"mode='deterministic_evaluation'","mode='stochastic_evaluation' if stochastic else 'deterministic_evaluation'")
    workflow=sub(workflow,'diagnostics_factory=TransportDiagnostics,settle_failure_time=False):',
                 'diagnostics_factory=TransportDiagnostics,settle_failure_time=False,workspace=False,cost_options=None):')
    workflow=sub(workflow,'settle_failure_time=settle_failure_time,**options',
                 'settle_failure_time=settle_failure_time,workspace=workspace,cost_options=cost_options,**options')
    workflow=sub(workflow,'seeds,dev,distance_mode,settle_failure_time)','seeds,dev,distance_mode,settle_failure_time,workspace)')
    workflow=sub(workflow,'settle_failure_time=settle_failure_time,\n         transitions=',
                 'settle_failure_time=settle_failure_time,workspace=workspace,cost_options=cost_options,\n         transitions=')
    sources['single_pickplace.workflow']=workflow

    event=sources['single_pickplace.extension']
    event=sub(event,"'truth_pickup', 'moving_grasp', 'transport')",
              "'truth_pickup', 'moving_grasp', 'transport', 'collision', 'penetration')")
    event=sub(event,"info['sensor_grasp_this_step'], info['reason']=='success')))",
              "info['sensor_grasp_this_step'], info['reason']=='success',info['collision'],bool(info['finger_penetration']))))")
    event=sub(event,"row['actual_gae'] = float(advantages.flat[offset])",'''row['actual_gae'] = float(advantages.flat[offset])
                cost=getattr(self.model,'rollout_cost',None)
                if cost is not None:
                    row['actual_cost_gae']=float(cost['advantages'].flat[offset])
                    row['actual_combined_gae']=float(cost['combined'].flat[offset])''')
    sources['single_pickplace.extension']=event
    # Existing fit calls learn in chunks. Emit unfinished event windows only once
    # after the experiment, preserving windows across both rollouts and chunks.
    sources['single_pickplace.training']=sub(sources['single_pickplace.training'],
        '    finally:env.close()\n\ndef smoke',"""    finally:
        if 'diagnostics' in locals() and hasattr(diagnostics,'flush'):
            diagnostics.flush(final=True)
        env.close()

def smoke""")
    for key,source in sources.items():
        compile(source,key,'exec')
    loader=("import json\nARCHIVE=json.loads("+repr(json.dumps(archive))+")\n_loader={}\n"+
            load.split('_loader={}\n',1)[1])
    for i,text in ((1,loader),(2,(HERE/'cell.py').read_text())):
        compile(text,f'cell {i}','exec')
        nb['cells'][i].update(source=text.splitlines(True),id=f'v15-{i}',outputs=[],execution_count=None)
    OUT.write_text(json.dumps(nb,ensure_ascii=False))


if __name__=='__main__':
    build()
