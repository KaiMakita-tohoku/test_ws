"""Replay trusted v17 actors and quantify where requested velocity is lost."""
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import torch
import numpy as np

here=Path(__file__).resolve().parent
root=here.parent
book=json.loads((root/'planar_grasp_colab_single_ppo_reward_redesign_v18.ipynb').read_text())
torch.set_num_threads(1)
name,steps,policy,cap=sys.argv[1:]
source=next(root.rglob('reward_redesign_v17_20261208_170243_3c5b01ff'))/name/f'checkpoint_{steps}.pt'
with TemporaryDirectory() as temp:
    os.chdir(temp)
    scope={}
    for cell in book['cells']:
        exec(''.join(cell['source']),scope)
    from single_pickplace.sac_v17 import SAC
    from single_pickplace.validation_v18 import rig,measure,summarize
    config,region,sensors=[scope[k] for k in ('CONFIG','REGION','SENSORS')]
    state=torch.load(source,map_location='cpu',weights_only=False)
    model=SAC()
    model.actor.load_state_dict(state['model']['networks']['actor'])
    del state
    env=rig(config,region,sensors,'qp',range(20000,20020))
    rng=np.random.default_rng(200000)
    def actions():
        for _ in range(int(cap)):
            obs=env.observation().cpu().numpy()
            yield model.action(obs,deterministic=policy=='deterministic',
                               noise=rng.standard_normal((len(obs),5)) if policy=='stochastic' else None)
    try:
        traces,_,rejections=measure(env,actions(),count_rejections=True)
    finally:
        env.close()
    def summary(trace):
        stats=summarize(trace,config.dt)
        request=np.asarray([r['request'] for r in trace])
        actual=np.asarray([r['actual'] for r in trace])
        reasons=Counter(reason for row in trace for reason in row['audit'].get('projection_rejections',[]))
        return dict(stats,final_reason=trace[-1]['reason'],ee_min=min(r['ee_distance'] for r in trace),
                    request_rms=float(np.sqrt(np.mean(np.sum(request[:,:2]**2,axis=1)))),
                    realized_angular_rms=float(np.sqrt(np.mean(actual[:,2]**2))),
                    reversal_fraction=float(np.mean(np.sum(request[1:,:2]*request[:-1,:2],axis=1)<0))
                        if len(trace)>1 else None, q_limit_projection_reasons=dict(reasons))
    scope['dump'](here/f'replay_{name}_{steps}_{policy}{"_full" if int(cap)>50 else ""}.json',dict(checkpoint=int(steps),mode=policy,
        cap=int(cap),episodes=[summary(trace) for trace in traces],witnessed_rejection_reasons=rejections,
        representative=min(traces,key=lambda r:min(t['ee_distance'] for t in r))))
