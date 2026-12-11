import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
book=json.loads((ROOT/'planar_grasp_colab_single_ppo_reward_redesign_v19.ipynb').read_text())
torch.set_num_threads(1)
with TemporaryDirectory() as work:
    os.chdir(work)
    scope={}
    for cell in book['cells']:
        exec(''.join(cell['source']),scope)
    config,region,sensors=[scope[k] for k in ('CONFIG','REGION','SENSORS')]
    witnesses=scope['ARCHIVE']['witnesses']
    job=sys.argv[1]
    if job=='smoke':
        scope['checks'](config,region,sensors)
        out=Path(work)/'smoke'
        result=scope['train'](config,region,sensors,out,tuple(scope['CONDITIONS']),'cpu',smoke=True)
        scope['dump'](HERE/'cpu_smoke.json',result)
        scope['dump'](HERE/'advantage_updates.json',{name:[json.loads(line) for line in (out/name/'updates.jsonl').read_text().splitlines()] for name in result})
    elif job=='evaluation':
        from dataclasses import replace
        from single_pickplace.experiment_v19 import environment, evaluation, export_evaluation_artifacts
        from single_pickplace.training import make_model
        config=replace(config,duration=.4)
        env=environment(config,region,sensors,2,'cpu','R19-1',False,True)
        try:
            model=make_model(env,env.c,42,'cpu',rollout_steps=4,sde_freq=4)
            representative=Path(work)/'final_representative.json'
            result=evaluation(model,config,region,sensors,'V19-D','cpu',seeds=[20000,20001],
                              representative=representative)
            scope['dump'](Path(work)/'evaluation_0.json',result)
            export_evaluation_artifacts(Path(work),config)
            assert (Path(work)/'trained_policy.mp4').stat().st_size>0
            assert (Path(work)/'evaluation_progress.png').stat().st_size>0
            scope['dump'](HERE/'evaluation_smoke.json',result)
        finally:
            env.close()
    elif job=='exploration_update':
        from single_pickplace.diagnostics_v19 import exploration_update
        exploration_update(config,region,sensors,HERE)
    elif job=='speed_witness':
        import numpy as np
        from single_pickplace.diagnostics_v19 import cache_certificates, summaries
        from single_pickplace.experiment_v19 import environment
        from single_pickplace.workflow import action_controller, rollout
        result={}
        traces={}
        witness=next(w for w in witnesses if w['seed']==90016)
        for label,ratio in (('transport_faster_witness',1.),('transport_slower_witness',.65)):
            env=environment(config,region,sensors,1,'cpu')
            env.velocity_mode='angle'
            cache_certificates(env)
            try:
                env._reset_indices([0],[witness['seed']])
                controller=action_controller('goal',witness)
                def action(obs,k,worker):
                    result=np.array(controller(obs,k,worker),float)
                    if k>=len(witness['replay_actions']):
                        result[0]=result[0]*ratio if env.c.allow_reverse else (result[0]+1)*ratio-1
                    return result
                rows=rollout(env,action,env.c.gamma)
                assert sum(row['v19_scores'][1][env.reward_names.index('ir_first')] for row in rows)<=1.000001
                result[label]=[summaries(rows,env.reward_names,witness['seed'])]
                if label=='transport_faster_witness' and rows[-1]['success']:
                    traces[label]=rows
            finally:
                env.close()
        scope['dump'](HERE/'cpu_speed_witness.json',dict(trajectories=result,traces=traces))
    elif job=='checks':
        scope['checks'](config,region,sensors)
        scope['dump'](HERE/'v19_checks.json',dict(passed=True,observations=147))
    elif job=='pair':
        from single_pickplace.diagnostics_v19 import verify_pair
        scope['dump'](HERE/'baseline_equivalence.json',verify_pair(config,region,sensors))
    elif job=='regression':
        import unittest
        tests=ROOT/'archive/reward_redesign/v12/reward_redesign_v12/tests'
        receipt=unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(tests)))
        raise SystemExit(not receipt.wasSuccessful())
    elif job=='video':
        evidence=json.loads((HERE/'reward_diagnostics.json').read_text())
        selected=('random_exploration','transport_faster_witness')
        evidence['traces']={k:v for k,v in evidence['traces'].items() if k in selected}
        scope['video'](evidence,config,HERE)
    else:
        kinds=() if job=='witness' else (job,)
        evidence=scope['diagnostics'](config,region,sensors,witnesses,Path(work),kinds,job=='witness')
        scope['dump'](HERE/f'cpu_{job}.json',evidence)
