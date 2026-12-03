"""Supplementary actual motion and penetration traces, without PPO updates."""
from pathlib import Path
import json

import numpy as np

from check import activate, ROOT


def main():
    archive=activate()
    from single_pickplace.rl.planar_grasp.config import TwistConfig
    from single_pickplace.state import restore, dump
    from single_pickplace.transport import TransportEnv, Reward
    from single_pickplace.workflow import rollout,action_controller

    config=TwistConfig(**archive['config'])
    witness=next(w for w in archive['witnesses'] if w['seed']==90016)
    direction_path=[(.15,-1.8),(1.08,-1.8),(.15,-1.8),(1.08,-1.8)]
    report={}
    for mode in ('matched_stop','away','cycling'):
        env=TransportEnv(config,1,'cpu',archive['region'],Reward(variant='R5c',linear_base=0.),auto_reset=False,evaluation=True)
        try:
            restore(env.references[0],witness)
            env.sync_from_reference([0]);env._read_arms()
            env.previous_ee[0]=env.state()[3][0]
            env._sense(env.reason==0,env.time*0,reset=True)
            env.previous_phi[0]=env._potential()[0]
            env.reset_progress([0])
            points=[] if mode=='matched_stop' else [(-.7,-1.8)] if mode=='away' else direction_path
            visited=[]
            ingress=action_controller('goal',witness)
            inside_approach=False
            def act(obs,k,e):
                nonlocal inside_approach
                gap=np.linalg.norm(e.pose[0,:2].cpu().numpy()-np.asarray(e.reward_cfg.goal))
                if not inside_approach and gap>.64:
                    return ingress(obs,k,e)
                inside_approach=True
                if k<len(witness['replay_actions']):
                    return witness['replay_actions'][k]
                pose=e.pose[0].cpu().numpy()
                i=len(visited)
                drive=turn=0.
                if i<len(points):
                    d=np.asarray(points[i])-pose[:2]
                    if np.linalg.norm(d)<.12:
                        visited.append(dict(point=points[i],step=k))
                    else:
                        a=np.arctan2(d[1],d[0])-pose[2]
                        a=np.arctan2(np.sin(a),np.cos(a))
                        turn=np.clip(2*a/config.max_yaw_rate,-1,1)
                        drive=.45 if abs(a)<.3 else 0.
                arm=2*(env.u[0]-env.lower)/(env.upper-env.lower)-1
                speed=drive/config.max_speed if config.allow_reverse else 2*drive/config.max_speed-1
                return [speed,turn,*arm.cpu().tolist()]
            prefix=env.previous_phi[0].cpu().tolist()
            trace=rollout(env,act,config.gamma)
            report[mode]=dict(trace=trace,visits=visited,end=trace[-1]['reason'],
                              discounted=trace[0]['discounted_return_to_go'],initial_potential=prefix)
        finally:
            env.close()
    dump(ROOT/'supplemental_trajectories.json',report)
    for mode,case in report.items():
        print(mode,case['end'],case['visits'],case['discounted'])


if __name__=='__main__':
    main()
