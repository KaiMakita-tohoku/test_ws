"""Short, matched, normal-A exploratory rollouts (not training data)."""
from dataclasses import replace
import numpy as np
import torch

from .transport import Reward,TransportEnv
from .sensors import Sensors


HORIZONS=(5,10,20,50)
BEHAVIORS=('stop','object','reach','away','turn','ee_only','avoid','random')


def braking_collision(env,command):
    """Diagnostic only: certify one command followed by a braking rollout."""
    c=env.c
    g=env.geometry
    h=torch.full_like(env.time,c.arm_dt)
    pose=env.pose
    speed=env.velocity
    limit=g.tensor([c.acceleration,c.angular_acceleration])*c.dt
    steps=round(c.dt/c.arm_dt)
    poses=[]
    velocities=[]
    for i in range(steps*(2+int(max(c.max_speed/c.acceleration,c.max_yaw_rate/c.angular_acceleration)/c.dt))):
        if i%steps==0:
            target=command if i==0 else torch.zeros_like(command)
            speed=speed+(target-speed).clamp(-limit,limit)
        poses.append(pose)
        velocities.append(speed)
        pose=g.predict(pose,speed,h)
    hits=g.collision(torch.cat(poses),torch.cat(velocities),h.repeat(len(poses)))
    return hits.reshape(len(poses),env.n,-1).any(dim=(0,2)).cpu().numpy()


def controller(env,behavior,rng):
    c=env.c
    pose=env.pose.cpu().numpy()
    ee=env.previous_ee.cpu().numpy()
    target=np.asarray(c.object_xy)
    arm=(2*(env.u-env.lower)/(env.upper-env.lower)-1).cpu().numpy()
    if behavior=='fast':
        return np.column_stack((np.ones(len(pose)),np.zeros(len(pose)),arm)).clip(-1,1)
    desired=np.zeros(len(pose))
    turn=np.zeros(len(pose))
    if behavior=='random':
        return rng.uniform(-1,1,(len(pose),5))
    origin=pose[:,:2]
    if behavior=='reach':
        # Root-based steering only for this diagnostic controller.
        from .region import mechanism_reach
        if not hasattr(env,'_diagnostic_root'):
            env._diagnostic_root=mechanism_reach(env)[0].cpu().numpy()
        x,y=env._diagnostic_root
        origin=origin+np.stack((x*np.cos(pose[:,2])-y*np.sin(pose[:,2]),x*np.sin(pose[:,2])+y*np.cos(pose[:,2])),axis=1)
    offset=target-origin
    angle=np.arctan2(offset[:,1],offset[:,0])-pose[:,2]
    if behavior=='away':
        angle+=np.pi
    angle=np.arctan2(np.sin(angle),np.cos(angle))
    if behavior in ('object','reach','away','avoid'):
        turn=np.clip(angle*1.7,-1,1)*c.max_yaw_rate
        desired=np.where(abs(angle)<.35,.35,0)
    elif behavior=='turn':
        turn.fill(.45)
    elif behavior=='ee_only':
        bearing=np.arctan2(target[1]-ee[:,1],target[0]-ee[:,0])-env.ee_yaw.cpu().numpy()
        arm[:,0]=np.clip(arm[:,0]+.15*np.sin(bearing),-1,1)
    if behavior!='stop' and behavior!='random':
        # Reject collision-prone motions with the existing chassis geometry
        # in this diagnostic only. The PPO reward never calls this planner.
        requested=env.geometry.tensor(np.stack((desired,turn),-1))
        hit=braking_collision(env,requested)
        desired[hit]=0.
        turn[hit]=0.
        if behavior=='avoid':
            for side in (-.4,.4):
                candidate=env.geometry.tensor(np.stack((np.zeros(len(pose)),np.full(len(pose),side)),1))
                chosen=hit&~braking_collision(env,candidate)
                turn[chosen]=side
                hit[chosen]=False
    drive=desired/c.max_speed if c.allow_reverse else 2*desired/c.max_speed-1
    return np.column_stack((drive,turn/c.max_yaw_rate,arm)).clip(-1,1)


def compare(config,region,device='cpu',seeds=tuple(range(20000,20020)),modes=('R2','R3','R3-stop','R3-ee'),behaviors=BEHAVIORS,reward_overrides=None,driver=None):
    results={}
    for mode in modes:
        overrides=(reward_overrides or {}).get(mode,{})
        reward=Reward(variant='R3',linear_base=0.) if mode=='R3-ee' else Reward(variant=mode,**overrides)
        results[mode]={}
        for behavior in behaviors:
            env=TransportEnv(config,len(seeds),device,region,reward,Sensors(),auto_reset=False,evaluation=True,capture_trace=True)
            try:
                env._reset_indices(list(range(len(seeds))),list(seeds))
                initial=env.observation().cpu().tolist()
                rng=np.random.default_rng(527)
                returns=np.zeros(len(seeds))
                terms=[]
                prediction_rows=[]
                snapshots={}
                done=np.zeros(len(seeds),bool)
                for t in range(max(HORIZONS)):
                    live=~done
                    _,values,finished,info=env.step((driver or controller)(env,behavior,rng))
                    returns+=config.gamma**t*values*live
                    terms.append(np.array([[row['reward_components'][key] for key in env.reward_names] for row in info]))
                    prediction_rows.append(([bool(x['prediction_risk']>0) for x in info],
                       [bool(x['collision']) for x in info],live.tolist()))
                    done|=finished
                    if t+1 in HORIZONS:
                        snapshots[str(t+1)]=dict(returns=returns.tolist(),done=int(done.sum()),mean=float(returns.mean()))
                    if done.all():
                        for upper in HORIZONS:
                            if upper>t+1:snapshots[str(upper)]=dict(returns=returns.tolist(),done=len(seeds),mean=float(returns.mean()))
                        break
                array=np.array(terms).reshape(-1,len(env.reward_names))
                components={key:dict(positive=float(v[v>0].sum()),negative=float(v[v<0].sum()),
                    positive_count=int((v>1e-9).sum()),negative_count=int((v< -1e-9).sum()),variance=float(v.var()))
                    for key,v in zip(env.reward_names,array.T)}
                alarms,collisions,live=np.asarray(prediction_rows).transpose(1,0,2)
                deadline=np.argmax(collisions,axis=0)
                had_collision=collisions.any(axis=0)
                window=int(np.ceil(reward.prediction_horizon/config.dt))
                index=np.arange(len(alarms))[:,None]
                future=had_collision & (deadline>=index) & (deadline<=index+window)
                # Prefixes not yet known through the horizon are censored.
                eligible=live & (future | (index+window<len(alarms)) | (~live).any(axis=0))
                confusion={key:int((eligible&(alarms==p)&(future==q)).sum()) for key,(p,q) in
                    dict(tp=(True,True),fp=(True,False),fn=(False,True),tn=(False,False)).items()}
                leads=[(deadline[i]-np.flatnonzero(alarms[:deadline[i]+1,i])[0])*config.dt
                    if alarms[:deadline[i]+1,i].any() else None for i in np.flatnonzero(had_collision)]
                results[mode][behavior]=dict(seeds=list(seeds),initial=initial,horizons=snapshots,
                    components=components,forecast_confusion=confusion,collision_lead_s=leads,final_reasons=[r['reason'] for r in info],
                    end_speed=[r['base_speed'] for r in info],end_gap=[r['region_error'] for r in info])
                print(mode,behavior,snapshots['50']['mean'],flush=True)
            finally:
                env.close()
    return results


def high_speed_controller(env,behavior,rng):
    """CPU probes only, not an action filter for PPO."""
    if behavior in ('stop','ee_only','turn','reach','avoid','random','fast','away'):
        return controller(env,behavior,rng)
    cfg=env.c
    pose=env.pose.cpu().numpy()
    delta=np.asarray(cfg.object_xy)-pose[:,:2]
    bearing=np.arctan2(delta[:,1],delta[:,0])-pose[:,2]
    base=controller(env,'stop',rng)
    desired=np.full(env.n,.65*cfg.max_speed)
    yaw=bearing
    if behavior in ('low_tangent','high_tangent'):
        index=env.rays.argmin(-1).cpu().numpy()
        normal=index*2*np.pi/env.sensor_cfg.lidar_beams+env.sensor_cfg.lidar_yaw
        options=np.column_stack((normal+np.pi/2,normal-np.pi/2))
        error=np.arctan2(np.sin(options-bearing[:,None]),np.cos(options-bearing[:,None]))
        yaw=options[np.arange(env.n),np.argmin(abs(error),axis=1)]
        desired*=.4 if behavior=='low_tangent' else 1.
    if behavior=='spin_collision':
        yaw=np.ones(env.n)*np.pi/2
        desired[:]=0.
    if behavior=='fast_brake':
        desired[env.time.cpu().numpy()>=1.]=0.
    if behavior in ('high_ee','low_ee'):
        base[:,2:]=controller(env,'ee_only',rng)[:,2:]
        if behavior=='low_ee':desired*=.4
    turn=np.clip(np.arctan2(np.sin(yaw),np.cos(yaw))*1.8,-1,1)*cfg.max_yaw_rate
    desired[abs(turn)>.55*cfg.max_yaw_rate]=0.
    if behavior in ('low_tangent','high_tangent','high_ee','low_ee'):
        hit=braking_collision(env,env.geometry.tensor(np.stack((desired,turn),axis=1)))
        desired[hit]=turn[hit]=0.
    base[:,0]=desired/cfg.max_speed if cfg.allow_reverse else 2*desired/cfg.max_speed-1
    base[:,1]=turn/cfg.max_yaw_rate
    return base
