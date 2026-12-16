"""Compare tensor extrema and bounded interval traversal against embedded C."""
import json
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import torch

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'paper_reproduction_gpu'))
ns={}
for c in json.loads((root.parent/'reproduction_C_retreat_gpu.ipynb').read_text())['cells'][1:5]:
    exec(''.join(c['source']),ns)
from single_pickplace.rl.gpu_certificate import DeviceArmCertifier
from single_pickplace.rl.planar_grasp.twist_arm import Quintic
from c2_tensor import PolynomialBounds,certify_masked

env=ns['make_env']()
env.reset(seed=42)
arm=env.e.arm
q=arm.reference.q
rng=np.random.default_rng(981)
zero=np.zeros(3)
device=sys.argv[1] if len(sys.argv)>1 else 'cpu'
tensor=lambda x: torch.as_tensor(x,device=device,dtype=torch.float64)
plans=[]
# Bracket the exact peak speed of the rest-to-rest swivel quintic and include
# feasible and infeasible bend/twist trajectories with nonzero derivatives.
for i in range(10000):
    duration=rng.uniform(.12,1.0)
    direction=np.array([rng.choice([-1,1])*arm.config.joint_speed*duration/1.875,0,0])
    v,a=zero,zero
    if i%4:
        direction*=1+rng.choice([-1,1])*10.**rng.uniform(-10,-.1)
    else:
        v=rng.uniform(-.07,.07,3)
        a=rng.uniform(-.08,.08,3)
        direction+=rng.normal(0,.06,3)
    plans.append(Quintic(q,v,a,q+direction,duration))
coeff=tensor(np.stack([p.coeff for p in plans]))
dur=tensor([p.duration for p in plans])
uniform=rng.uniform(0,1,(10000,2))
lo,hi=np.sort(uniform,axis=1).T
bounds=PolynomialBounds(coeff,dur).bounds(tensor(lo),tensor(hi))
bounds=torch.stack([torch.stack(pair,dim=-1) for pair in bounds],dim=1).cpu().numpy()
max_error=0.
for i,p in enumerate(plans):
    reference=np.array([[(x.lo,x.hi) for x in row] for row in p.bounds(lo[i]*p.duration,hi[i]*p.duration)])
    max_error=max(max_error,float(np.abs(bounds[i]-reference).max()))
print('extrema max absolute error',max_error,flush=True)
checker=DeviceArmCertifier(arm,device,compile_checks=False)
start=perf_counter()
# Validate fixed budget separately from rejection; the experiment must retain unresolved lanes.
result,pending=certify_masked(coeff,dur,checker,depth=arm.config.reference_max_depth,node_budget=3)
result,pending=result.cpu().numpy(),pending.cpu().numpy()
print('tensor interval test seconds',perf_counter()-start,'pending',int(pending.sum()),flush=True)
reference=[]
for i,p in enumerate(plans):
    reference.append(arm.certify(p)[0])
    if (i+1)%1000==0:print('reference checked',i+1,flush=True)
reference=np.asarray(reference)
initial_pending=int(pending.sum())
# Host compaction is only used by this offline diagnostic.
review=np.flatnonzero(pending)
if len(review):
    ids=torch.as_tensor(review,device=device)
    answer,unknown=certify_masked(coeff[ids],dur[ids],checker,
                                 depth=arm.config.reference_max_depth,node_budget=127)
    result[review],pending[review]=answer.cpu().numpy(),unknown.cpu().numpy()
indices=np.union1d(review,np.flatnonzero((result!=reference)&~pending))
np.savez_compressed(root/'c2_review_cases.npz',index=indices,coeff=coeff.cpu().numpy()[indices],
                    duration=dur.cpu().numpy()[indices],reference=reference[indices],
                    tensor_accepted=result[indices],unresolved=pending[indices])
report=dict(device=device,n=len(plans),nodes_per_lane=3,review_nodes_per_lane=127,initial_unresolved=initial_pending,maximum_bounds_error=max_error,
            reference_accepted=int(reference.sum()),tensor_accepted=int(result.sum()),
            unresolved=int(pending.sum()),disagreement_on_resolved=int(((result!=reference)&~pending).sum()))
(root/f'c2_comparison_{device.replace(":","_")}.json').write_text(json.dumps(report,indent=2)+'\n')
print(report,flush=True)
