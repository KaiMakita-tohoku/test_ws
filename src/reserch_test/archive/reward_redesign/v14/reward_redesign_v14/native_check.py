"""Compare native terminal payments against replay arithmetic on identical actions."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

here=Path(__file__).resolve().parent
scope={}
nb=json.loads((here.parent/'planar_grasp_colab_single_ppo_reward_redesign_v14.ipynb').read_text())
for cell in nb['cells'][1:]: exec(''.join(cell['source']),scope)
from single_pickplace.exploration import high_speed_controller
from single_pickplace.factorial import condition
from single_pickplace.terminal import MODES, variant
from single_pickplace.transport import TransportEnv
from single_pickplace.validation_v14 import counterfactual
from single_pickplace.workflow import rollout

torch.set_num_threads(1)
gamma,base,_=condition('V12-D')
config=replace(scope['CONFIG'],gamma=gamma)
branch=json.loads((here/'validation/1/cpu_branches.json').read_text())
seed=next(row['seed'] for row in branch if row['behavior_intent']=='fast' and row['reason']=='body_collision')
records={}
for case,seed,duration in (('collision',seed,45.),('timeout',20000,.23)):
    predictions=None
    controls=[]
    for mode in MODES:
        env=TransportEnv(replace(config,duration=duration),1,'cpu',scope['REGION'],variant(base,mode),
            scope['SENSORS'],auto_reset=False,evaluation=True,capture_trace=True,settle_failure_time=mode in MODES[2:])
        try:
            env._reset_indices([0],[seed])
            rng=np.random.default_rng(42)
            def action(_observation,step,environment):
                if mode!='V14-A':
                    return controls[step]
                behavior='stop' if case=='timeout' else 'reach' if step<8 else 'fast'
                command=high_speed_controller(environment,behavior,rng)[0]
                controls.append(command.copy())
                return command
            trace=rollout(env,action,gamma)
            last=trace[-1]
            assert last['reason']==('body_collision' if case=='collision' else 'timeout')
            assert last['terminated'] and not last['truncated'] and not last['TimeLimit.truncated']
            if mode=='V14-A':
                predictions=counterfactual(trace,gamma,config.dt,duration)['score']
                states=[r['exploration_state'] for r in trace]
            else:
                assert states==[r['exploration_state'] for r in trace]
            result=trace[0]['discounted_return_to_go']
            assert abs(result-predictions[mode]['discounted'])<2e-5
            records[case+'/'+mode]=dict(discounted=result,settlement=last['reward_components']['remaining_time_settlement'],
                                        terminated=last['terminated'],truncated=last['truncated'],duration=last['duration_s'])
        finally:
            env.close()
(here/'native_terminal_check.json').write_text(json.dumps(records,indent=2))
