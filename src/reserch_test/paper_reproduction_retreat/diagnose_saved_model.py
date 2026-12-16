import csv, json
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parent
nb=json.loads((root.parent/'reproduction_C_retreat_gpu.ipynb').read_text())
ns={}
for c in nb['cells'][1:]:
    exec(''.join(c['source']),ns)
p=root.parent/'paper_reproduction_runs/C_20261214_232329_192343'
seeds=[int(r['seed']) for r in csv.DictReader((p/'evaluation.csv').open())
       if r['success']=='True' and r['stochastic']=='False']
policy=ns['PPO'].load(p/'final_model.zip',device='cpu')
rows=[]
injected=[]
for seed in seeds:
    env=ns['RetreatReference'](ns['cfg'],ns['retreat'])
    obs,_=env.reset(seed=seed)
    while env.e.grasp_base is None:
        action,_=policy.predict(obs[:13],deterministic=True)
        obs,r,term,trunc,info=env.step(action)
        if term or trunc:break
    if env.e.grasp_base is None:
        rows.append(dict(seed=seed,reason=info['reason'],grasp=False))
        continue
    pick=info['grasp_speed']
    assert not term and not trunc and info['reward_terms']['grasp']==10
    if not injected:
        import copy
        stationary=copy.deepcopy(env)
        stationary.e.drive.speed=0.
        stationary.e.drive.yaw_rate=0.
        release=copy.deepcopy(stationary)
        _,_,ended,timeout,drop=release.step(np.array([0.,0.,0.,0.,-1.]))
        assert ended and not timeout and drop['reason']=='hold_lost'
        release.close()
        for _ in range(50):
            _,_,ended,timeout,result=stationary.step(np.array([-1.,0.,0.,0.,1.]))
            if ended or timeout:
                break
        injected.append(dict(seed=seed,intervention='set chassis velocity to zero after natural grasp',
                             reason=result['reason'],distance=result['retreat_distance_m'],
                             clearance=result['retreat_clearance_m']))
        stationary.close()
    # Diagnostic fixed reverse command following a naturally acquired grasp.
    for _ in range(50):
        obs,r,term,trunc,info=env.step(np.array([-1.,0.,0.,0.,1.]))
        assert info['reward_terms']['grasp']==0
        if term or trunc:break
    rows.append(dict(seed=seed,grasp=True,grasp_speed=pick,reason=info['reason'],
                     distance=info['retreat_distance_m'],clearance=info['retreat_clearance_m']))
    env.close()
ns['validation']['normal_initial_state_diagnostics']=rows
ns['validation']['injected_postgrasp_diagnostics']=injected
(root/'validation.json').write_text(json.dumps(ns['validation'],indent=2)+'\n')
print(rows,injected,flush=True)
