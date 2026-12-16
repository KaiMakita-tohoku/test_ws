"""Paired terminal-event and individual reset probes on the available backends."""
import copy
import json
from pathlib import Path
import sys

import torch


def validate(path):
    cells=json.loads(path.read_text())['cells']
    ns={'__name__':'__main__'}
    for cell in cells[1:3]:
        exec(''.join(cell['source']),ns)
    from environment import Environment
    from robot_model.arm_torch import ArmKinematics
    mode=ns['MODE']
    out=[]
    for case in ('timeout','body_collision','out_of_bounds'):
        ref,probe=[
            Environment(ns['make_vec'](2,'serial',.1 if mode=='A' else 1.),
                        backend,'cpu',mode=mode,kin=ArmKinematics())
            for backend in ('reference','torch_cpu')
        ]
        try:
            ref.reset(431)
            a=ref.vec.envs[0].e
            if case=='timeout':
                a.drive.time=a.c.duration-.005
            elif case=='body_collision':
                a.drive.base_pose[:2]=a.c.table_pose[:2]
            else:
                a.drive.base_pose[0]=a.c.workspace[1]+.4
            a.sync()
            for src,dst in zip(ref.vec.envs,probe.vec.envs):
                # Preserve Sim and Gym's RNG state without reseeding on reset.
                dst.__dict__.update(copy.deepcopy(src.__dict__))
                dst.preconverted=mode=='C'
            for vec in (ref.vec,probe.vec):
                for i,lane in enumerate(vec.envs):
                    vec.buf_obs[None][i]=lane.obs()
            act=torch.zeros((2,*ref.action_space.shape),dtype=torch.float64)
            left,right=ref.step(act),probe.step(act)
            torch.testing.assert_close(left[0],right[0],atol=2e-7,rtol=0)
            torch.testing.assert_close(left[1],right[1],atol=2e-7,rtol=0)
            assert torch.equal(left[2],right[2]) and torch.equal(left[3],right[3])
            assert len(left[5])==len(right[5])==1
            assert left[5][0]['reason']==right[5][0]['reason']==case
            assert float(ref.vec.envs[0].e.drive.time)==0
            assert float(probe.vec.envs[0].e.drive.time)==0
            assert float(ref.vec.envs[1].e.drive.time)>0
            assert float(probe.vec.envs[1].e.drive.time)>0
            out.append(dict(mode=mode,case=case,status='pass',initial_state='synthetic'))
        finally:
            ref.close()
            probe.close()
    return out


if __name__=='__main__':
    print(json.dumps(validate(Path(sys.argv[1])),indent=2))
