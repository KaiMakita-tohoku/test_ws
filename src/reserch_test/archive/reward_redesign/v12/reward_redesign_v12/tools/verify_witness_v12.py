"""Compare physical/sensor terminal outcomes under both reward functions."""
from dataclasses import replace
from check import ROOT,activate
a=activate()
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.factorial import condition
from single_pickplace.transport import TransportEnv
from single_pickplace.workflow import action_controller,rollout
from single_pickplace.state import dump
w=next(x for x in a['witnesses'] if x['seed']==90016)
out={}
for label in ('V12-A','V12-C'):
    gamma,reward,_=condition(label)
    c=replace(TwistConfig(**a['config']),gamma=gamma)
    out[label]={}
    for case in ('goal','stop_before_pickup','collision'):
        source=dict(w,replay_actions=w['replay_actions'][:-6]) if case=='stop_before_pickup' else w
        driver=action_controller('stop' if case=='stop_before_pickup' else case,
                                 None if case=='collision' else source)
        env=TransportEnv(c,1,'cpu',a['region'],reward,auto_reset=False,evaluation=True,capture_trace=True)
        try:
            env._reset_indices([0],[w['seed']])
            trace=rollout(env,driver,gamma)
            last=trace[-1]
            out[label][case]={k:last[k] for k in ('reason','duration_s','sensor_grasp_ever','pickup_success','truth_goal','success')}
            assert bool(last['truth_goal'])==bool(last['success'])
            assert bool(last['sensor_grasp_ever'])==bool(last['pickup_success'])
        finally:
            env.close()
assert out['V12-A']==out['V12-C']
dump(ROOT/'validation'/'witness_crosscheck.json',out)
