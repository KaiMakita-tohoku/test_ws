"""Matched-prefix counterfactuals and independent swept-footprint diagnostics."""
import numpy as np
import torch
from diagnostics25 import (ROOT,RESULTS,table,scan,truth_distance,metrics,read,write)
from runner25 import load,env_for,geometry,proprio,SPEC
from risk25 import prediction,PARTS

MODES=('original','same_forward_left','same_forward_straight','same_forward_right','both','stop')

def branches():
    _,cfg,r,s,_=load()
    archived=read(ROOT/'raw/v23_replay.json')
    # Stratified representative subset, selected by seed within each contact class.
    left=[e for e in archived if 'Left_Wheel_Tire_Link' in e['collision_parts']][:5]
    chassis=[e for e in archived if 'Chasis_Link' in e['collision_parts']][:3]
    selected=left+chassis
    seeds=[e['seed'] for e in selected for _ in MODES]
    env=env_for('V22-D',cfg,r,s,len(seeds),'cpu',False,SPEC)
    env.reset()
    env._reset_indices(list(range(len(seeds))),seeds)
    obs=env.observation().cpu().numpy()
    g=geometry(env)
    obstacles=env.geometry.tables.cpu().numpy()
    prefix=np.repeat([max(0,len(e['trace'])-4) for e in selected],len(MODES))
    anchor={}
    windows=[[] for _ in seeds]
    finished=np.zeros(len(seeds),bool)
    commands={}
    matches={}
    try:
        for tick in range(int(prefix.max())+12):
            action=np.zeros((len(seeds),5))
            action[:,0]=-1
            for idx,ep in enumerate(selected):
                lane=idx*len(MODES)
                start=prefix[lane]
                raw=np.asarray(ep['trace'][min(tick,len(ep['trace'])-1)]['action_vector'])
                if tick<start:
                    action[lane:lane+len(MODES)]=raw
                elif tick==start:
                    block=obs[lane:lane+len(MODES)]
                    state=np.concatenate([block,env.pose[lane:lane+len(MODES)].cpu().numpy(),
                                          env.q[lane:lane+len(MODES)].cpu().numpy()],axis=1)
                    equiv=float(abs(state-state[0]).max())
                    try:
                        np.testing.assert_allclose(state,np.broadcast_to(state[0],state.shape),atol=5e-6,rtol=0)
                    except AssertionError:
                        raise AssertionError(f'Seed {ep["seed"]} did not reproduce within matched branches: {equiv}')
                    matches[ep['seed']]=dict(within_branch_max=equiv,recorded_cpu_observation_max=float(
                        abs(block[0]-np.asarray(ep['trace'][tick]['obs25'])).max()))
                    reference=np.stack([raw.copy() for _ in MODES])
                    reference[1,1]=-.9
                    reference[2,1]=0.
                    reference[3,1]=.9
                    reference[4,:2]=[-.5,-.9]
                    reference[5,:2]=[-1.,0.]
                    commands[ep['seed']]=reference
                    action[lane:lane+len(MODES)]=reference
                    v,_=proprio(env,g)
                    initial_rays=env.rays[lane:lane+len(MODES)].cpu().numpy()
                    desired=reference[:,:2].copy()
                    desired[:,0]=(desired[:,0]+1)/2
                    anchor[ep['seed']]=dict(pose=env.pose[lane].cpu().numpy().copy(),
                       velocity=v[lane:lane+len(MODES)].copy(),rays=initial_rays,
                       measured=reference,desired=(desired*g.limits).astype(np.float32))
                elif tick<start+10:
                    action[lane:lane+len(MODES)]=commands[ep['seed']]
            obs,reward,done,infos=env.step(action)
            for lane in range(len(seeds)):
                t=tick-prefix[lane]
                if t<0 or t>=10 or finished[lane]: continue
                info=infos[lane]
                pose=env.pose[lane].cpu().numpy().copy()
                # Evaluation VecEnv has auto_reset=False; terminal pose is preserved.
                windows[lane].append(dict(step=int(t+1),pose=pose.tolist(),parts=info['collision_parts'],
                    reason=info['reason'],unsafe=bool(info['safety_cost']),speed=info['base_speed'],
                    ee=info['ee_distance_m'],entry=info['current_entry'],grasp=info['sensor_grasp_this_step'],
                    clearance=truth_distance(g,pose,obstacles).tolist(),end=bool(done[lane])))
                finished[lane]=bool(done[lane])
            if tick>=prefix.max()+9: break
        branch_rows=[]
        pred_rows=[]
        for idx,ep in enumerate(selected):
            init=anchor[ep['seed']]
            for dt in (.025,.05,.1):
                p=prediction(init['rays'],init['velocity'],init['desired'],g,dt=dt,candidate=False)
                for j,name in enumerate(MODES):
                    trace=windows[idx*len(MODES)+j]
                    for item in p:
                        h=item['horizon']
                        k=min(round(h/cfg.dt),len(trace))
                        if k==0: continue
                        ran_until_horizon=k==round(h/cfg.dt)
                        term=next((x for x in trace[:k] if x['unsafe']),None)
                        obs_hit=term is not None
                        expected=item['first'][j,1]
                        bounds=np.asarray([truth_distance(g,init['pose'],obstacles),*[x['clearance'] for x in trace[:k]]])
                        actual=np.asarray(trace[k-1]['pose'])
                        shift=world_pose(item['pose'][j,1],init['pose'])
                        for part_index,part in enumerate(PARTS):
                            pred_rows.append(dict(seed=ep['seed'],branch=name,dt=dt,horizon=h,part=part,
                               truth=float(bounds[:,part_index].min()),estimate=float(item['clearance'][j,1,part_index]),
                               actual_hit=obs_hit,forecast_hit=bool(np.isfinite(expected)),ended_early=not ran_until_horizon,
                               ttc_error=(float(expected-term['step']*cfg.dt) if obs_hit and np.isfinite(expected) else None),
                               position_error=(float(np.linalg.norm(actual[:2]-shift[:2])) if ran_until_horizon else None),
                               yaw_error=(float(abs(np.arctan2(np.sin(actual[2]-shift[2]),np.cos(actual[2]-shift[2])))) if ran_until_horizon else None)))
            for j,name in enumerate(MODES):
                trace=windows[idx*len(MODES)+j]
                branch_rows.append(dict(seed=ep['seed'],branch=name,same_forward_command=j<4,
                    duration=len(trace)*cfg.dt,unsafe=any(x['unsafe'] for x in trace),
                    collision='|'.join(trace[-1]['parts']),reason=trace[-1]['reason'],
                    min_clearance=float(np.asarray([x['clearance'] for x in trace]).min()),
                    min_ee=min(x['ee'] for x in trace),mean_speed=float(np.mean([x['speed'] for x in trace])),
                    entry=any(x['entry'] for x in trace),grasp=any(x['grasp'] for x in trace)))
        table('branch_results',branch_rows)
        table('prediction_validation',pred_rows)
        out=dict(branches=branch_rows,source_matches=matches,
                 protocol='Each branch replays the deterministic prefix in a lane with the same seed, then holds its candidate and the same arm command up to 1 s. Original is held command, not policy feedback.')
        write(RESULTS/'branch_results.json',out)
        write(ROOT/'raw/branch_traces.json',dict(seeds=seeds,modes=MODES,traces=windows))
        aggregate={}
        for dt in (.025,.05,.1):
            aggregate[str(dt)]={}
            for h in (.2,.5,1.):
                sample=[x for x in pred_rows if x['dt']==dt and x['horizon']==h]
                comparable=[x for x in sample if not x['ended_early']]
                events=[x for x in sample if x['part']==PARTS[0]]
                tp=sum(x['actual_hit'] and x['forecast_hit'] for x in events)
                fp=sum(not x['actual_hit'] and x['forecast_hit'] for x in events)
                fn=sum(x['actual_hit'] and not x['forecast_hit'] for x in events)
                aggregate[str(dt)][str(h)]=dict(
                    parts={part:metrics([x for x in comparable if x['part']==part]) for part in PARTS},
                    position_mae=mean([x['position_error'] for x in comparable]),
                    yaw_mae=mean([x['yaw_error'] for x in comparable]),
                    precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
                    tp=tp,fp=fp,fn=fn,tn=len(events)-tp-fp-fn,
                    ttc_mae=mean([abs(x['ttc_error']) for x in events if x['ttc_error'] is not None]),
                    episodes=len(events),uncensored=len(comparable)//3)
        write(RESULTS/'prediction_summary.json',aggregate)
        return out
    finally:
        env.close()

def mean(x):
    return float(np.mean(x)) if x else None

def world_pose(local,root):
    x,y,t=local
    c,s=np.cos(root[2]),np.sin(root[2])
    return root+np.array([c*x-s*y,s*x+c*y,t])

if __name__=='__main__':
    torch.set_num_threads(1)
    print(branches())
