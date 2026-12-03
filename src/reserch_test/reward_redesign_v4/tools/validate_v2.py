"""Paired trajectories, two detectors, and three reward conditions."""
from check import activate, ROOT

import numpy as np

a=activate()
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.transport import Reward, TransportEnv
from single_pickplace.workflow import rollout, action_controller, validate, estimator_metrics
from single_pickplace.state import dump


def paired(config,reward,sensors):
    w=next(x for x in a['witnesses'] if x['seed']==90016)
    traces={}
    modes=('stop','approach_only','entry_attempt','hold_stop','goal','collision','side','forced_drop','reverse_goal')
    for mode in modes:
        e=TransportEnv(config,1,'cpu',a['region'],reward,sensors,auto_reset=False,evaluation=True)
        e._validation_drop=False
        try:
            e._reset_indices([0],[w['seed']])
            actions=w['replay_actions']
            replay=dict(w,replay_actions=actions[:-7] if mode=='approach_only' else actions[:-2] if mode=='entry_attempt' else actions)
            behavior={'hold_stop':'stop','approach_only':'stop','entry_attempt':'stop','forced_drop':'drop'}.get(mode,mode)
            initial=e.observation()[0].cpu().tolist()
            trace=rollout(e,action_controller(behavior,None if mode in ('stop','collision','side') else replay),config.gamma)
            traces[mode]=dict(initial=initial,end=trace[-1]['reason'],
                discounted=trace[0]['discounted_return_to_go'], trace=trace)
            print(reward.variant,mode,traces[mode]['end'],traces[mode]['discounted'],flush=True)
        finally:
            e.close()
    reference=traces['stop']['initial']
    assert all(t['initial']==reference for t in traces.values())
    return traces


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('R0','R1','R2','sensors'))
    args=p.parse_args()
    config=TwistConfig(**a['config'])
    if args.mode=='sensors':
        for mode in ('single','dual'):
            report=validate(config,a['region'],a['witnesses'],'cpu',Reward(),Sensors(ir_mode=mode))
            events=[]
            for name,case in report['cases'].items():
                seq=case['trace']
                truth=next((q for q in seq if q['truth_held']),None)
                inferred=next((q for q in seq if q['sensor_grasp']),None)
                events.append(dict(case=name,truth=bool(truth),inferred=bool(inferred),
                    delay_s=(inferred['duration_s']-truth['duration_s']) if truth and inferred else None,
                    premature_release=any(x['sensor_grasp_ever'] and x['truth_held'] and not x['sensor_grasp'] for x in seq),
                    false_success=case['end']=='success' and not case['truth_goal']))
            dump(ROOT/f'estimator_{mode}.json',dict(metrics=estimator_metrics(report),events=events))
    else:
        dump(ROOT/f'paired_{args.mode}.json',paired(config,Reward(variant=args.mode),Sensors()))
