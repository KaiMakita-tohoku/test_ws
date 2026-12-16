"""Bounded normal-reset diagnostic. Saved C policy used here only."""
import json
from time import perf_counter
from pathlib import Path
import torch

root=Path(__file__).resolve().parent
ctx={}
for cell in json.loads((root.parent/'reproduction_C_inequality_retreat_gpu.ipynb').read_text())['cells'][1:]:
    if cell['id'] in ('prepare','run'):
        break
    exec(''.join(cell['source']),ctx)
policy=ctx['PPO'].load(root.parent/'paper_reproduction_runs/C_20261214_232329_192343/final_model.zip',device='cpu')
seeds=(31005,31010,31015)
caps=(1.,.4,.15)
cases=[(seed,cap) for seed in seeds for cap in caps]
env=ctx['make_batch'](len(cases),'cpu','C_IR')
snapshot=[]
for seed,cap in cases:
    single=ctx['make_batch'](1,'cpu','C_IR',seed)
    snapshot.append(ctx['capture'](single))
state={k:{name:torch.cat([s[k][name] for s in snapshot]) for name in snapshot[0][k]} for k in snapshot[0]}
ctx['restore'](env,state)
obs=env.observe()
rows={}
trace={}
with torch.no_grad():
    for step in range(150):
        action=policy.policy(torch.as_tensor(obs[:,:13]),deterministic=True)[0]
        action[:,0]=torch.minimum(action[:,0],torch.tensor([cap for seed,cap in cases])/env.c.max_speed)
        action=torch.where(env.phase[:,None],torch.tensor([-1.,0.,0.,0.,1.]),action)
        obs,_,term,trunc,_,info=env.step(action)
        for i,(seed,cap) in enumerate(cases):
            if i in rows:
                continue
            keys=('time','base','ee','joints','object_pose','opening','velocity','reason',
                'grasped','displacement','clearance','pick_speed')
            trace.setdefault(i,[]).append({k:info[k][i].tolist() for k in keys}|{'action':action[i].tolist()})
            if bool((term|trunc)[i]):
                code=int(info['reason'][i])
                rows[i]=dict(seed=seed,cap_m_s=cap,reason=env.REASONS[code],steps=step+1,
                             normal_grasp=bool(info['grasped'][i]),
                             pick_speed_m_s=float(info['pick_speed'][i]))
                if code==5:
                    (root/f'witness_{seed}_{cap}.json').write_text(json.dumps(
                        {'initial':{k:{x:y[i].tolist() for x,y in v.items()} for k,v in state.items()},
                         'trace':trace[i]},indent=2))
                    ctx['render_trace'](env,trace[i],root/f'witness_{seed}_{cap}.mp4')
        if len(rows)==len(cases):
            break

benchmark=[]
for n in (1,64):
    b=ctx['make_batch'](n,'cpu','C_IR')
    act=torch.zeros((n,5))
    with torch.no_grad():
        b.step(act)
        for _ in range(3):
            start=perf_counter()
            for _ in range(4):
                b.step(act)
            benchmark.append(dict(n=n,transitions_per_second=4*n/(perf_counter()-start)))
(root/'normal_start_diagnostics.json').write_text(json.dumps(dict(trials=list(rows.values()),benchmark=benchmark),indent=2)+'\n')
print(rows,benchmark,flush=True)
