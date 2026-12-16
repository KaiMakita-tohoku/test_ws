"""Bounded replay of saved policy with speed caps applied only to its commands."""
import json
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
ns={}
for cell in json.loads((ROOT.parent/'reproduction_C_retreat_gpu.ipynb').read_text())['cells'][1:5]:
    exec(''.join(cell['source']),ns)
run=ROOT.parent/'paper_reproduction_runs/C_20261214_232329_192343'
policy=ns['PPO'].load(run/'final_model.zip',device='cpu')
rows=[]
for seed in (31005,31010,31015):
    for cap in (.65,.4,.2):
        env=ns['make_reference']('C_RETREAT',record=True)
        obs,_=env.reset(seed=seed)
        initial=dict(base=env.e.drive.base_pose.tolist(),q=env.e.arm.q.tolist())
        actions=[]
        while True:
            if env.e.grasp_base is None:
                action=policy.predict(obs[:13],deterministic=True)[0].copy()
                action[0]=min(action[0],cap/env.e.c.max_speed)
            else:
                action=np.array([-1.,0.,0.,0.,1.])
            obs,_,term,trunc,info=env.step(action)
            actions.append(action.tolist())
            if term or trunc:
                break
        row=dict(seed=seed,cap_m_s=cap,steps=len(actions),grasp=bool(info['pickup']),
                 grasp_speed_m_s=info['grasp_speed'],reason=info['reason'],success=bool(info['success']))
        print(row,flush=True)
        rows.append(row)
        if info['success']:
            out=ROOT/'witnesses'/f'seed{seed}_cap{cap:.2f}'
            out.mkdir(parents=True,exist_ok=True)
            (out/'trajectory.json').write_text(json.dumps(dict(initial=initial,actions=actions,
               trace=env.e.trace,result=row),default=lambda x:np.asarray(x).tolist()))
            ns['movie'](env.e,out/'trajectory.mp4')
        env.close()
        (ROOT/'witness_search.json').write_text(json.dumps(rows,indent=2)+'\n')
