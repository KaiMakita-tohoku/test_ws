"""Build a standalone v14 bundle from the archived or live v13 notebook."""
import ast
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
V13='planar_grasp_colab_single_ppo_reward_redesign_v13.ipynb'
OUT=ROOT/V13.replace('v13','v14')


def sub(source,old,new):
    assert source.count(old)==1,old
    return source.replace(old,new)


def build():
    path=ROOT/V13
    if not path.is_file():
        path=ROOT/'archive/reward_redesign/v13'/V13
    nb=json.loads(path.read_text())
    load=''.join(nb['cells'][1]['source'])
    module=ast.parse(load)
    archive=json.loads(ast.literal_eval(module.body[1].value.args[0]))
    sources=archive['sources']
    for name in ('terminal','integration_v14','validation_v14'):
        sources['single_pickplace.'+name]=(HERE/(name+'.py')).read_text()
    transport=sources['single_pickplace.transport']
    transport=sub(transport,'distance_mode="D0",**kwargs','distance_mode="D0",settle_failure_time=False,**kwargs')
    transport=sub(transport,'        self.distance_mode=distance_mode','        self.distance_mode=distance_mode\n        self.settle_failure_time=settle_failure_time')
    transport=sub(transport,"'clearance_angular','obstacle_entry')","'clearance_angular','obstacle_entry','remaining_time_settlement')")
    transport=sub(transport,'        return torch.cat((shaped,torch.stack',
                  '        from .terminal import runtime_settlement\n        settlement=runtime_settlement(self,new_reason,remaining,h)\n        return torch.cat((shaped,torch.stack')
    transport=sub(transport,'*motion_applied.unbind(-1),entry_cost),-1))','*motion_applied.unbind(-1),entry_cost,settlement),-1))')
    sources['single_pickplace.transport']=transport
    workflow=sources['single_pickplace.workflow']
    workflow=sub(workflow,'device,distance_mode="D0"):','device,distance_mode="D0",settle_failure_time=False):')
    workflow=sub(workflow,'capture_trace=True,distance_mode=distance_mode)','capture_trace=True,distance_mode=distance_mode,settle_failure_time=settle_failure_time)')
    workflow=sub(workflow,'diagnostics_factory=TransportDiagnostics):','diagnostics_factory=TransportDiagnostics,settle_failure_time=False):')
    workflow=sub(workflow,'distance_mode=distance_mode,capture_trace=True,**options','distance_mode=distance_mode,capture_trace=True,settle_failure_time=settle_failure_time,**options')
    workflow=sub(workflow,'seeds,dev,distance_mode)','seeds,dev,distance_mode,settle_failure_time)')
    workflow=sub(workflow,'rng_seed=seed,distance_mode=distance_mode,','rng_seed=seed,distance_mode=distance_mode,settle_failure_time=settle_failure_time,')
    workflow=sub(workflow,'            approach=near_episode_metrics(trace)','''            approach=near_episode_metrics(trace)
            approach.update(distance_record_reward=sum(r['distance_record_reward'] for r in trace),
                            distance_deviation_reward=sum(r['distance_deviation_reward'] for r in trace),
                            terminal_settlement=sum(r['reward_components']['remaining_time_settlement'] for r in trace))''')
    workflow=sub(workflow,"    metrics['sensor_success_rate']=metrics['placement_success_rate']",'''    from .validation_v14 import evaluation_accounting
    metrics.update(evaluation_accounting(episodes))
    metrics['sensor_success_rate']=metrics['placement_success_rate']''')
    sources['single_pickplace.workflow']=workflow
    for key,source in sources.items():
        compile(source,key,'exec')
    loader="import json\nARCHIVE=json.loads("+repr(json.dumps(archive))+")\n"+load.split('_loader={}',1)[1]
    loader=loader.replace("\n\nexec(ARCHIVE", "\n_loader={}\nexec(ARCHIVE",1)
    if '_loader={}' not in loader:
        raise ValueError('Cannot decode notebook loader')
    for i,text in ((1,loader),(2,(HERE/'cell.py').read_text())):
        compile(text,f'cell {i}','exec')
        nb['cells'][i].update(source=text.splitlines(True),id=f'v14-{i}',outputs=[],execution_count=None)
    OUT.write_text(json.dumps(nb,ensure_ascii=False))


if __name__=='__main__':
    build()
