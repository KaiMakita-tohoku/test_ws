"""Measure capture-speed profiles from a fixed native replay seed."""
from pathlib import Path
from statistics import mean
import numpy as np
from check import activate,ROOT

archive=activate()
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.transport import Reward,TransportEnv
from single_pickplace.workflow import rollout,action_controller
from single_pickplace.state import dump

config=TwistConfig(**archive['config'])
witness=next(w for w in archive['witnesses'] if w['seed']==90016)
report={}
for name in ('arm_only','native_grasp_stop','native_grasp_transport','slow_capture_attempt'):
    env=TransportEnv(config,1,'cpu',archive['region'],Reward(variant='R4a'),Sensors(),
                     evaluation=True,auto_reset=False,capture_trace=True)
    try:
        env._reset_indices([0],[witness['seed']])
        native=action_controller('goal' if name=='native_grasp_transport' else 'stop',witness)
        stop=action_controller('stop')
        def act(obs,k,e):
            row=np.array(native(obs,k,e))
            if name=='arm_only':
                row[0]=0. if config.allow_reverse else -1.
                row[1]=0.
            if name=='slow_capture_attempt' and k>=len(witness['replay_actions'])-8:
                velocity=.12 if k<len(witness['replay_actions'])+15 else 0.
                row[0]=velocity/config.max_speed if config.allow_reverse else 2*velocity/config.max_speed-1
            return row
        trace=rollout(env,act,config.gamma,cap=100)
        grasp=next((i for i,x in enumerate(trace) if x['sensor_grasp_this_step']),None)
        stats=None
        if grasp is not None:
            pre=trace[max(0,grasp-20):grasp+1];post=trace[grasp:grasp+21]
            stats=dict(capture_m_s=trace[grasp]['grasp_speed_m_s'],
                       pre_mean=mean(x['base_speed'] for x in pre),post_mean=mean(x['base_speed'] for x in post),
                       relative=trace[grasp]['ee_relative_target_velocity'])
        report[name]=dict(reason=trace[-1]['reason'],grasp=stats,
            prefix_discounted_return=trace[0]['discounted_return_to_go'],trace=trace)
    finally:
        env.close()
dump(ROOT/'motion_replays.json',report)
print({k:{x:v[x] for x in ('reason','grasp','prefix_discounted_return')} for k,v in report.items()})
