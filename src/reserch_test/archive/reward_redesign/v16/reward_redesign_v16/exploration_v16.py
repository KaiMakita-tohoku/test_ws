"""Paired initial policy exploration, with full-episode and prefix receipts."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .constrained import UNSAFE
from .integration_v15 import settings
from .state import dump
from .training import make_model
from .transport import TransportEnv

SEEDS=tuple(range(20000,20020))
HORIZONS=(.5,1.,2.,5.)


def simulate(config,region,sensors,mode,sde,seeds,trial,cap=None,witness=None,model=None,deterministic=False):
    gamma,reward,_,_,_=settings('V15-B')
    config=replace(config,gamma=gamma)
    seeds=list(seeds)
    env=TransportEnv(config,len(seeds),'cpu',region,reward,sensors,
                     evaluation=True,capture_trace=True,auto_reset=False,workspace=False,settle_failure_time=True)
    try:
        if model is None:
            model=make_model(env,config,42,'cpu',rollout_steps=64,sde_freq=4 if sde else 0)
        env._reset_indices(list(range(len(seeds))),seeds)
        obs=env.observation().cpu().numpy()
        prefix_hash=None
        prefix_geometry=[]
        finished=np.zeros(len(seeds),dtype=bool)
        if witness is not None:
            # Reproduce the original joint-target action prefix in the unchanged adapter.
            for action in witness['actions']:
                obs,_,done,infos=env.step(np.tile(action,(len(seeds),1)))
                if done.any():
                    return dict(missing='terminal_before_branch',seeds=seeds,
                                reasons=[r['reason'] for r in infos])
                prefix_geometry.append([r['exploration_state'] for r in infos])
            import hashlib,json
            prefix_hash=hashlib.sha256(json.dumps(prefix_geometry,sort_keys=True).encode()).hexdigest()
        starting=np.linalg.norm(env.relative_cache.cpu().numpy(),axis=1)
        starting_xy=env.relative_cache.cpu().numpy().tolist()
        env.workspace=mode=='dls'
        env.velocity_mode=mode
        traces=[[] for _ in seeds]
        seen={}
        generators=[]
        for seed in seeds:
            repeat=seen.get(seed,0)
            seen[seed]=repeat+1
            generators.append(torch.Generator().manual_seed(seed+100000+1000*trial+10000*repeat))
        step=0
        while not finished.all() and (cap is None or step<cap):
            with torch.no_grad():
                signal=model.policy.obs_to_tensor(obs)[0]
                distribution=model.policy.get_distribution(signal)
                if sde and not deterministic and step%4==0:
                    std=distribution.get_std(model.policy.log_std)
                    distribution.exploration_matrices=torch.stack([
                        std*torch.randn(std.shape,generator=g) for g in generators])
                if deterministic:
                    raw=distribution.mode().numpy()
                elif sde:
                    raw=distribution.sample().numpy()
                else:
                    normal=distribution.distribution
                    noise=torch.stack([torch.randn(5,generator=g) for g in generators])
                    raw=(normal.mean+normal.stddev*noise).numpy()
            obs,_,done,infos=env.step(raw.clip(-1,1))
            for lane in np.flatnonzero(~finished):
                info=infos[lane]
                traces[lane].append(dict(ee=info['ee_distance_m'],grasp=info['grasp_distance_m'],
                    reached=info['region_reached'],front=info['object_in_front'],relative=info['grasp_relative_xy'],
                    entry=info['current_entry'],ir=info['ir_break_detected'],pickup=info['pickup_success'],
                    transport=info['success'],speed=info['base_speed'],grasp_speed=info['grasp_speed_m_s'],
                    reason=info['reason'],action=raw[lane].tolist(),actual_ee=info['action_adapter']['actual_ee'],
                    pose=info['exploration_state'][:3],ee_world=info['ee_xyz'],ee_yaw=info['ee_yaw_rad'],
                    object_world=info['object_sensor_xy'], projection=info['reference_diagnostics'].get('goal_projection_scale',1.),
                    tracking_error=info['action_adapter'].get('tracking_error'),
                    fallback=info['reference_diagnostics'].get('reference_fallback',False)))
            finished|=done
            step+=1

        def describe(trace,ended):
            i=min(range(len(trace)),key=lambda j:trace[j]['ee'])
            nearest=trace[i]
            poses=np.array([r['pose'] for r in trace])
            obj=np.array(trace[0]['object_world'])
            bearings=np.unwrap(np.arctan2(poses[:,1]-obj[1],poses[:,0]-obj[0]))
            orbit=abs(bearings[-1]-bearings[0])/(2*np.pi)
            actions=np.asarray([r['action'] for r in trace])
            speeds=np.asarray([r['actual_ee'] for r in trace])
            centered=actions-actions.mean(axis=0)
            lag=(centered[:-1]*centered[1:]).sum(0)/np.square(centered).sum(0).clip(1e-12)
            cov=centered.T@centered
            corr=cov/np.sqrt(np.outer(cov.diagonal(),cov.diagonal())).clip(1e-12)
            active=np.linalg.norm(speeds[:,:2],axis=-1)>1e-5
            angles=np.arctan2(speeds[active,1],speeds[active,0])
            return dict(steps=len(trace),terminal=ended,reason=trace[-1]['reason'] if ended else 'running',
                ee_min=nearest['ee'],departure_m=trace[-1]['ee']-nearest['ee'],orbit_turns=float(orbit),
                base_path_m=float(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1).sum()),grasp_min=min(r['grasp'] for r in trace),front_at_minimum=nearest['front'],
                mean_base_speed=float(np.abs([r['speed'] for r in trace]).mean()),
                stop_fraction=float(np.mean(np.abs([r['speed'] for r in trace])<.01)),
                ee_motion_m=float(config.dt*np.linalg.norm(speeds[:,:2],axis=-1).sum()),
                raw_saturation_rate=float(np.mean(abs(actions)>1)),
                projection_rate=float(np.mean([r['projection']<.999 for r in trace])),
                fallback_rate=float(np.mean([r['fallback'] for r in trace])),
                local_ee_velocity_mean=float(np.linalg.norm(speeds[:,:2],axis=-1).mean()),
                tracking_error_mean=float(np.mean([np.linalg.norm(r['tracking_error']) for r in trace
                                                   if r['tracking_error'] is not None]))
                                    if any(r['tracking_error'] is not None for r in trace) else None,
                raw_action_lag1=lag.tolist(),raw_action_correlation=corr.tolist(),
                ee_angle_counts=np.histogram(angles,bins=12,range=(-np.pi,np.pi))[0].tolist(),
                grasp_speed=next((r['grasp_speed'] for r in trace if r['grasp_speed'] is not None),None),
                **{k:any(r[k] for r in trace) for k in ('reached','entry','ir','pickup','transport')})
        results=[]
        best=min(range(len(traces)),key=lambda i:min(r['ee'] for r in traces[i]))
        for i,(seed,trace) in enumerate(zip(seeds,traces)):
            results.append(dict(seed=seed,trial=trial,start_ee=float(starting[i]),start_relative_xy=starting_xy[i],
                full=describe(trace,bool(finished[i])),
                prefixes={str(t):describe(trace[:round(t/config.dt)],bool(finished[i] and len(trace)<=round(t/config.dt)))
                          for t in HORIZONS}))
        return dict(mode=mode,sde=sde,deterministic=deterministic,trial=trial,initial=model.initial_exploration,
                    prefix_hash=prefix_hash,results=results,representative=traces[best],representative_seed=seeds[best])
    finally:
        env.close()


def exploration(config,region,sensors,output):
    torch.set_num_threads(1)
    for mode in ('angle','joint_rate','dls','qp'):
        for trial in (0,1):
            result=simulate(config,region,sensors,mode,True,SEEDS,trial)
            dump(Path(output)/f'explore_{mode}_{trial}.json',result)


def render_movie(trace,config,output):
    """Render a previously evaluated representative trial with no simulator replay."""
    import os
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.patches import Polygon
    if os.environ.get('PLANAR_FFMPEG_EXE'):
        mpl.rcParams['animation.ffmpeg_path']=os.environ['PLANAR_FFMPEG_EXE']
    fig,ax=plt.subplots(figsize=(6.4,5.2),layout='constrained')
    pose=np.asarray([r['pose'] for r in trace])
    ee=np.asarray([r['ee_world'][:2] for r in trace])
    obj=np.asarray([r['object_world'] for r in trace])
    table=np.asarray(config.table_pose)
    c,s=np.cos(table[2]),np.sin(table[2])
    corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*np.asarray(config.table_size)/2
    ax.add_patch(Polygon(corners@np.array([[c,s],[-s,c]])+table[:2],alpha=.22,color='gray'))
    position=np.concatenate((pose[:,:2],ee,obj))
    limits=position.min(0)-.3,position.max(0)+.3
    ax.set(xlim=[limits[0][0],limits[1][0]],ylim=[limits[0][1],limits[1][1]],aspect='equal',
           xlabel='World x (m)',ylabel='World y (m)')
    line,=ax.plot([],[],label='Base')
    arm,=ax.plot([],[],label='EE')
    target,=ax.plot([],[],'o',label='Object')
    arrow,=ax.plot([],[],color='black',lw=2)
    ax.legend()
    writer=FFMpegWriter(fps=round(1/config.dt),codec='libx264')
    try:
        with writer.saving(fig,str(output),120):
            for i,r in enumerate(trace):
                line.set_data(*pose[:i+1,:2].T)
                arm.set_data(*ee[:i+1].T)
                target.set_data([obj[i,0]],[obj[i,1]])
                angle=r['ee_yaw']
                tip=ee[i]+.07*np.array([np.cos(angle),np.sin(angle)])
                arrow.set_data([ee[i,0],tip[0]],[ee[i,1],tip[1]])
                ax.set_title(f"{i*config.dt:.1f} s · {r['reason']}")
                writer.grab_frame()
    finally:
        plt.close(fig)
