from dataclasses import replace
import json
import numpy as np
import torch
from check import activate,ROOT

a=activate()
from single_pickplace.grasp_progress import bounds,grasp_distance,gate_values
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.transport import TransportEnv
from single_pickplace.design import settings
from single_pickplace.sensors import Sensors,dual_estimate
from single_pickplace.workflow import action_controller,rollout

config=replace(TwistConfig(**a['config']),gamma=.995)
def tensor(values):
    return torch.tensor(values,dtype=torch.float64)
pocket=bounds(config)
result={'pocket':pocket,'equal_ee_distance':dict(zip(('front','side','rear'),
     grasp_distance(tensor([[.25,0.],[0.,.25],[-.25,0.]]),pocket).tolist()))}
origin=tensor([.50,0.])
start=float(grasp_distance(origin,pocket))
result['matched_endpoint_reward']={name:6*(start-error)
    for name,error in result['equal_ee_distance'].items()}
result['opening_geometry_invariant']={
    str(opening):float(grasp_distance(tensor([.03,.02]),pocket))
    for opening in (.09,.06,.04)}
flags=torch.tensor([True,True])
false=torch.tensor([False,False])
hold,*_=dual_estimate(flags,flags,tensor([.04,.04]),false,tensor([.5,.5]),tensor([0.,0.]),
                      flags,tensor([0.,.20]),tensor([.02,.02]),Sensors(),config.opening,.20)
result['same_aligned_sensor_case_acquire_at_0_and_0_2']=hold.tolist()
margins=tensor([.07,.12])
for case in ('normal','parallel','retreat','noise_1mm'):
    values={}
    for speed in (.15,.30,.60):
        for dt in (.01,.02,.05):
            count=round(.30/speed/dt)+1
            t=torch.linspace(0.,1.,count,dtype=torch.float64)
            d={'normal':.18-.16*t,'parallel':.035+0*t,'retreat':.02+.16*t,
               'noise_1mm':.035+.001*torch.cos(t*count)}[case]
            distance,entry=gate_values(d[1:],d[:-1],margins)
            values[f'{speed}:{dt}']={'distance_mean':distance.mean(0).tolist(),'entry_mean':entry.mean(0).tolist(),
                                    'entry_suppressed_steps':(entry<1).sum(0).tolist()}
    result[case]=values
drop=tensor([.04,.04,.12,.04,.04])
result['occlusion_then_reacquisition']=gate_values(drop[1:],drop[:-1],margins)[1].tolist()
w=next(w for w in a['witnesses'] if w['seed']==90016)
for case,cfg in [('stationary_pickup_attempt',config),('changed_scene',replace(config,
        table_pose=(.40,.20,.30),object_xy=(.468,-.02),destination_table_pose=(3.3,-1.8,.2)))]:
    reward=settings('R9c_entry_07')[1]
    if case=='changed_scene':
        reward=replace(reward,goal=(1.25,-1.7))
    env=TransportEnv(cfg,1,'cpu',a['region'],reward,auto_reset=False,evaluation=True,capture_trace=True)
    try:
        env._reset_indices([0],[w['seed']])
        driver=action_controller('goal',w)
        def action(obs,k,env):
            command=np.asarray(driver(obs,k,env)).copy()
            if case=='stationary_pickup_attempt':
                command[0]=0 if cfg.allow_reverse else -1
                command[1]=0.
            return command
        trace=rollout(env,action,cfg.gamma,cap=50)
        result[case]=dict(steps=len(trace),sensor_grasp=trace[-1]['sensor_grasp_ever'],
                          truth_pickup=trace[-1]['pickup_success'],reason=trace[-1]['reason'],
                          last_xy=trace[-1]['grasp_relative_xy'],goal=list(reward.goal),
                          finite=all(np.isfinite(row['reward']) for row in trace))
    finally:
        env.close()
(ROOT/'geometry_probe.json').write_text(json.dumps(result,indent=2))
