"""Compare shared line-segment FK and cloned C2 arm responses."""
import ast
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch

root=Path(__file__).resolve().parent
ns={}
for c in json.loads((root.parent/'reproduction_C_inequality_retreat_gpu.ipynb').read_text())['cells'][1:]:
    if c['id'] in ('prepare','run'):
        break
    exec(''.join(c['source']),ns)

reports={}
with TemporaryDirectory() as folder:
    for version,index in ((20,8),(21,3)):
        path=root.parent.parent/'line_segment_geenerator'/f'lidar_segment_actor_v{version}_gpu.ipynb'
        cell=json.loads(path.read_text())['cells'][index]
        tree=ast.parse(''.join(cell['source']))
        kin=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='ArmKinematics')
        data=next(ast.literal_eval(x.value) for x in tree.body if isinstance(x,ast.Assign)
            and isinstance(x.targets[0],ast.Name) and x.targets[0].id=='MODEL_JSON')
        model=Path(folder)/f'model{version}.json'
        model.write_text(data)
        legacy=dict(torch=torch,math=math,json=json,FilePath=Path,np=np)
        exec(ast.unparse(kin),legacy)
        a=legacy['ArmKinematics'](model)
        b=ns['ArmKinematics'](ns['ARM_MODEL_DATA'])
        gen=torch.Generator().manual_seed(31)
        u=b.u_lower+(b.u_upper-b.u_lower)*torch.rand((1024,3),dtype=torch.float64,generator=gen)
        qa,va=a.constrained_angles(u)
        qb,vb=b.constrained_angles(u)
        assert torch.equal(va,vb)
        pa=a(qa[va])[1]
        pb=b(qb[vb])[1]
        reports[f'v{version}_fixed_height_fk']=dict(cases=1024,valid=int(va.sum()),
                max_tool_m=float((pa-pb).abs().max()),max_joint_rad=float((qa[va]-qb[vb]).abs().max()))

reference=ns['make_env']()
reference.reset(seed=31000)
arm=reference.e.arm
batch=ns['make_batch'](1,'cpu','C_I')
q=torch.as_tensor(arm.reference.q,dtype=torch.float64)[None]
batch.arm.reset(torch.ones(1,dtype=torch.bool),q)
target=q+torch.tensor([[.22,-.04,.10]],dtype=q.dtype)
samples=[]
for step in range(40):
    arm.step(target.numpy()[0],.02)
    bad,_=batch.arm.step(target,q.new_tensor([.02]),torch.ones(1,dtype=torch.bool))
    a=arm.fk()[0]
    b=batch.arm.forward_kinematics()[1][0].numpy()
    samples.append(dict(time_s=(step+1)*.02,tool_distance_m=float(np.linalg.norm(a-b)),
        c2_joint_speed_max=float(np.abs(arm.qd).max()),inequality_joint_speed_max=float(batch.arm.velocity.abs().max()),
        c2_joint_accel_max=float(np.abs(arm.qdd).max()),inequality_joint_accel_max=float(batch.arm.acceleration.abs().max()),
        infeasible=bool(bad[0])))
reports['c2_response']=samples
(root/'model_comparison.json').write_text(json.dumps(reports,indent=2)+'\n')
print({k:v if k!='c2_response' else len(v) for k,v in reports.items()})
