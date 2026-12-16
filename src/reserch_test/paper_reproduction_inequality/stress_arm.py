import json
from pathlib import Path
import torch
p=Path(__file__).resolve().parent.parent/'reproduction_C_inequality_retreat_gpu.ipynb'
ns={}
for c in json.loads(p.read_text())['cells'][1:]:
 if c['id'] in ('prepare','run'): break
 exec(''.join(c['source']),ns)
env=ns['make_batch'](256,'cpu','C_IR')
arm=env.arm
dt=env.tensor([.02]*256)
bad_sum=projections=0
errors=torch.zeros(4,dtype=torch.float64)
gen=torch.Generator().manual_seed(129)
for i in range(240):
    if i%10==0:
        target=arm.kin.u_lower+(arm.kin.u_upper-arm.kin.u_lower)*torch.rand(
            (256,3),generator=gen,dtype=torch.float64)
    bad,projected=arm.step(target,dt,torch.ones_like(dt,dtype=torch.bool))
    _,ee,_=arm.forward_kinematics()
    errors=torch.maximum(errors,torch.stack((
        torch.maximum(arm.kin.lower-arm.full,arm.full-arm.kin.upper).clamp_min(0).max(),
        (arm.velocity.abs()-arm.speed).clamp_min(0).max(),
        (arm.acceleration.abs()-arm.accel).clamp_min(0).max(),
        (ee[:,2]-arm.kin.height).abs().max(),
    )))
    bad_sum+=int(bad.sum())
    projections+=int(projected.sum())
    arm.reset(bad,env.initial_q.expand(256,3))
result=dict(substeps=240*256,infeasible=bad_sum,projections=projections,max_errors=errors.tolist())
print(result)
(Path(__file__).resolve().parent/'arm_stress.json').write_text(json.dumps(result,indent=2)+'\n')
