"""Normal-A trajectory diagnostics and matched reward sweep."""
from dataclasses import replace
import numpy as np

from .safety import ENTRY_DISTANCES,ENTRY_WEIGHTS
from .transport import TransportEnv
from .design import settings
from .diagnostic_trajectories import BEHAVIORS as OLD_BEHAVIORS,collect
from .workflow import action_controller,rollout

BEHAVIORS=OLD_BEHAVIORS+('ee_only',)


def score(trace,dt):
    parts={k:np.array([r['reward_components'][k] for r in trace]) for k in trace[0]['reward_components']}
    entry=np.array([r['entry_increment'] for r in trace])
    discounts=.995**np.arange(len(trace))
    motion=parts['clearance_linear']+parts['clearance_angular']
    total=sum(parts.values())
    def metrics(values):
        return dict(full=float(discounts@values),raw=float(values.sum()),
                    late={str(t):float(discounts[-round(t/dt):]@values[-round(t/dt):]) for t in (.5,1.,2.)},
                    prefix={str(t):float(discounts[:round(t/dt)]@values[:round(t/dt)]) for t in (.5,1.,2.,5.)})
    returns={'R7c':metrics(total),'R8a':metrics(total-parts['base'])}
    for i,d in enumerate(ENTRY_DISTANCES):
        for w in ENTRY_WEIGHTS:
            cost=-w*entry[:,i]
            for mode in ('R8b','R8c'):
                row=metrics(total-motion+cost-(parts['base'] if mode=='R8c' else 0.))
                row.update(entry_raw=float(cost.sum()),entry_discounted=float(discounts@cost))
                returns[f'{mode}:{d}:{w:g}']=row
    return dict(returns=returns,parts={k:float(discounts@v) for k,v in parts.items()},
                parts_raw={k:float(v.sum()) for k,v in parts.items()})


def summarize(behavior,seed,trace,dt):
    return dict(behavior=behavior,seed=int(seed),reason=trace[-1]['reason'],seconds=trace[-1]['duration_s'],
                truth_goal=trace[-1]['truth_goal'],truth_pickup=trace[-1]['pickup_success'],
                sensor_grasp=trace[-1]['sensor_grasp_ever'],**score(trace,dt))


def validate(config,region,sensors,witnesses,*,behaviors=BEHAVIORS,progress=None):
    config=replace(config,gamma=.995)
    rows=[]
    for behavior in behaviors:
        rows.extend(summarize(behavior,seed,trace,config.dt) for seed,trace in
                    collect(config,region,sensors,'cpu',behavior,list(range(20000,20020)),450))
        if progress:
            progress(rows)
        print('v8 CPU trajectory:',behavior,flush=True)
    for w in witnesses:
        for behavior in ('goal','slow_goal','hold_stop') if w['seed']==90016 else ('goal',):
            env=TransportEnv(config,1,'cpu',region,settings('R7c')[1],sensors,
                             auto_reset=False,evaluation=True,capture_trace=True)
            try:
                env._reset_indices([0],[w['seed']])
                controller=action_controller('stop' if behavior=='hold_stop' else 'goal',w)
                def action(obs,k,environment):
                    commands=np.array(controller(obs,k,environment),copy=True)
                    if behavior=='slow_goal' and k>=len(w['replay_actions']):
                        commands[...,0]=(commands[...,0]+1)*.5-1 if not config.allow_reverse else commands[...,0]*.5
                    return commands
                rows.append(summarize(behavior,w['seed'],rollout(env,action,.995),config.dt))
            finally:
                env.close()
    if progress:
        progress(rows)
    return rows
