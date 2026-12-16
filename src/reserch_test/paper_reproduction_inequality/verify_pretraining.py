import json
from pathlib import Path
from tempfile import TemporaryDirectory
import torch

root=Path(__file__).resolve().parent
ns={}
for c in json.loads((root.parent/'reproduction_C_inequality_retreat_gpu.ipynb').read_text())['cells'][1:]:
    if c['id'] in ('prepare','run'):break
    exec(''.join(c['source']),ns)
ns['DEVICE']='cpu'
test=ns['measure_rollout'](ns,2,4,update=True)
assert test['ppo_updated'] and all(test['finite'].values()) and not test['environment_fault_lanes']
with TemporaryDirectory() as tmp:
    out=Path(tmp)
    raw=ns['make_batch'](2,'cpu','C_IR')
    trainer=ns['LoggedTrainer'](ns['PPOEnvironment'](raw),ns['Config'](2,4,1,5e-5,.99,.3,[256,256],'C'),'cpu',42)
    raw.reason[1]=9
    trainer.env.begin_rollout()
    storage,*_=trainer.collect()
    trainer.env.save_fault(trainer,out,storage)
    fault=torch.load(out/'fault_replay.pt',weights_only=True)
    assert fault['lanes'].tolist()==[1] and fault['reason_codes'].tolist()==[9]
    assert fault['control_step'].tolist()==[0] and fault['transition'].tolist()==[2]
    assert fault['before']['env']['reason'].tolist()==[9]
    assert trainer.env.diagnostics()['reset_candidate_limit']==1
    assert (out/'diagnostic_stop.pt').exists()
long=ns['compare_multi_reset']('cpu','C_IR',steps=20)
result=dict(cpu_short_timing=test,synthetic_fault_export='passed',long_cpu_self_comparison=long,cuda='unmeasured')
(root/'pretraining_validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
