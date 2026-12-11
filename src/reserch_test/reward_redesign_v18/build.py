"""Preserve v17 physics and learning code, adding v18 controller integration."""
import ast
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE='planar_grasp_colab_single_ppo_reward_redesign_v17.ipynb'
OUT=ROOT/BASE.replace('v17','v18')


def change(code,old,new):
    assert code.count(old)==1,old
    return code.replace(old,new)


def build():
    base=ROOT/BASE
    if not base.exists():
        base=ROOT/'archive/reward_redesign/v17'/BASE
    notebook=json.loads(base.read_text())
    loader=''.join(notebook['cells'][1]['source'])
    archive=json.loads(ast.literal_eval(ast.parse(loader).body[1].value.args[0]))
    sources=archive['sources']
    for name in ('controller','validation','archive_analysis','experiment'):
        sources[f'single_pickplace.{name}_v18']=(HERE/f'{name}.py').read_text()
    code=sources['single_pickplace.transport']
    code=change(code,'        self.velocity_mode=velocity_mode','''        self.extended_control=velocity_mode in ('qp_observed','jerk','projected','jerk_average')
        self.controller_variant=velocity_mode if velocity_mode in ('jerk','projected','jerk_average') else None
        self.velocity_mode='qp' if self.extended_control else velocity_mode''')
    code=change(code,'self.sensor_observation_dimension=53+self.sensor_cfg.lidar_beams+int(self.linear)',
        '''from .controller_v18 import EXTRA
        self.sensor_observation_dimension=53+self.sensor_cfg.lidar_beams+int(self.linear)+EXTRA*self.extended_control''')
    code=change(code,'        return result.float()','''        if self.extended_control:
            from .controller_v18 import features
            extra=result.new_tensor([features(ref.arm) for ref in self.references])
            result=torch.cat((result,extra),dim=-1)
        return result.float()''')
    code=change(code,'                update_reference(arm,target_cpu[i],self.local_solved[i])','''                if self.controller_variant:
                    from .controller_v18 import update
                    update(arm,target_cpu[i],self.local_solved[i],variant=self.controller_variant,
                           jerk_factor=getattr(self,"controller_jerk_factor",20.0))
                else:
                    update_reference(arm,target_cpu[i],self.local_solved[i])''')
    code=change(code,"        info['safety_cost']=float(bool(done) and info['reason'] in UNSAFE)",
        """        info['safety_cost']=float(bool(done) and info['reason'] in UNSAFE)
        if self.capture_trace and self.extended_control:
            from .controller_v18 import features
            info['controller_observation']=features(self.references[index].arm)""")
    sources['single_pickplace.transport']=code
    code=sources['single_pickplace.workflow']
    code=change(code,'observation_dimension=53+sensors.lidar_beams+int(reward.variant.startswith(("R3","R4","R5")))','observation_dimension=53+sensors.lidar_beams+int(reward.variant.startswith(("R3","R4","R5")))+(51 if velocity_mode in ("qp_observed","jerk","projected","jerk_average") else 0)')
    code=change(code,"            before=next((i for i,a in enumerate(trace) if a['sensor_grasp_this_step']),None)",
        """            if velocity_mode in ('qp','qp_observed','jerk','projected','jerk_average'):
                from .controller_v18 import tracking_metrics
                row['velocity_tracking']=tracking_metrics(
                    [a['action_adapter']['requested'] for a in trace],
                    [a['action_adapter']['actual_ee'] for a in trace],
                    [a['reference_diagnostics'].get('reference_fallback',False) for a in trace],config.dt)
            before=next((i for i,a in enumerate(trace) if a['sensor_grasp_this_step']),None)""")
    sources['single_pickplace.workflow']=code

    code=sources['single_pickplace.off_policy_v17']
    changes=[
      ('lanes, device, training):','lanes, device, training, velocity_mode="qp"):'),
      ("velocity_mode='qp')","velocity_mode=velocity_mode)"),
      ('trial=0, representative=False):','trial=0, representative=False, velocity_mode="qp"):'),
      ('len(seeds), device, False)','len(seeds), device, False, velocity_mode)'),
      ('checkpoints=(32768,65536), smoke=False):','checkpoints=(32768,65536), smoke=False, velocity_mode="qp"):'),
      ('    model = SAC(constrained=', '''    env = make_env(config,region,sensors,lanes,device,True,velocity_mode)
    dim=env.observation_space.shape[0]
    model = SAC(obs_dim=dim,constrained='''),
      ('Replay(capacity,90,43)','Replay(capacity,dim,43)'),
      ('    env = make_env(config,region,sensors,lanes,device,True)\n',''),
      ('assert obs.shape==(lanes,90)','assert obs.shape==(lanes,dim)'),
      ('result=evaluate(model,config,region,sensors,device)','result=evaluate(model,config,region,sensors,device,velocity_mode=velocity_mode)')]
    for old,new in changes:
        code=change(code,old,new)
    code=change(code,"ee_speed=info['action_adapter']['actual_ee'], position=info['exploration_state'],",
        "ee_speed=info['action_adapter']['actual_ee'], request=info['action_adapter']['requested'], position=info['exploration_state'],")
    code=change(code,"        return dict(steps=len(rows),reason=rows[-1]['reason'] if terminal else 'running',",
        """        from .controller_v18 import tracking_metrics
        tracking=tracking_metrics([r['request'] for r in rows],[r['ee_speed'] for r in rows],
                                  [r['fallback'] for r in rows],config.dt)
        return dict(steps=len(rows),reason=rows[-1]['reason'] if terminal else 'running', velocity_tracking=tracking,""")
    sources['single_pickplace.off_policy_v17']=code
    for name,code in sources.items():
        compile(code,name,'exec')
    loader='import json\nARCHIVE=json.loads('+repr(json.dumps(archive))+')\n_loader={}\n'+loader.split('_loader={}\n',1)[1]
    bootstrap=''.join(notebook['cells'][0]['source'])
    if "'scipy':" not in bootstrap:
        bootstrap=change(bootstrap,"    'numpy':'>=1.24,<3',","    'numpy':'>=1.24,<3',\n    'scipy':'>=1.11,<2',")
        notebook['cells'][0].update(source=bootstrap.splitlines(True),outputs=[],execution_count=None)
    for index,source in ((1,loader),(2,(HERE/'cell.py').read_text())):
        compile(source,f'cell {index}','exec')
        notebook['cells'][index].update(source=source.splitlines(True),outputs=[],execution_count=None,id=f'v18-{index}')
    OUT.write_text(json.dumps(notebook,ensure_ascii=False))


if __name__=='__main__':
    build()
