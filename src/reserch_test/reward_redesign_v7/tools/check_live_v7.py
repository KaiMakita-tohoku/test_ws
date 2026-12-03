"""Check all online reward branches on the same successful witness."""
from dataclasses import replace
from check import activate,ROOT

a=activate()
from single_pickplace.design import MODES,settings
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.state import dump
from single_pickplace.transport import TransportEnv
from single_pickplace.validation_v7 import summarize_trajectory
from single_pickplace.workflow import action_controller,rollout

w=next(w for w in a['witnesses'] if w['seed']==90016)
records={}
expected=None
for mode in ('R7c',*(m for m in MODES if m!='R7c')):
    gamma,reward=settings(mode)
    config=replace(TwistConfig(**a['config']),gamma=gamma)
    env=TransportEnv(config,1,'cpu',a['region'],reward,auto_reset=False,evaluation=True,capture_trace=True)
    try:
        env._reset_indices([0],[w['seed']])
        trace=rollout(env,action_controller('goal',w),gamma)
        assert trace[-1]['reason']=='success' and trace[-1]['truth_goal']
        if expected is None:
            expected=summarize_trajectory('goal',w['seed'],trace,config.dt)['returns']
        actual=trace[0]['discounted_return_to_go']
        target=expected[mode]['discounted']
        assert abs(actual-target)<1e-4,(mode,actual,target)
        records[mode]=dict(actual=actual,expected=target,seconds=trace[-1]['duration_s'],
                           success_time=trace[-1]['reward_components']['success_time'])
    finally:
        env.close()
dump(ROOT/'live_reward_crosscheck.json',records)
