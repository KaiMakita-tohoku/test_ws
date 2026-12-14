from collections import Counter
from dataclasses import asdict, replace
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import numpy as np
import torch
from runner26 import v25, environment, metrics, OUT as PREVIOUS
from diagnostics26 import aggregate
from filter26 import Settings, select
from continuous26 import segment_box, distances, connections

OUT=HERE/'results'
BASE=Settings(mode='F2',geometry='P0')
CANDIDATE=Settings(mode='F4',geometry='P3',horizon=.8,refinement='boundary')
OPTIONS={
    'F0':replace(BASE,mode='F0'),'H0':BASE,
    'H1':replace(BASE,horizon=.8),'H2':replace(BASE,horizon=1.),
    'H3':replace(BASE,timing='adaptive'),'H4':replace(BASE,timing='braking'),
    'P3':replace(BASE,geometry='P3'),
    'F4':CANDIDATE,
}


def dump(name,value):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return value


def table(name,rows):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def historical_false_safe():
    records=[]
    for name in ('exploration_pilot_5s','exploration_confirm_45s'):
        data=json.loads((PREVIOUS/(name+'.json')).read_text())
        for row in data['results']['F2']['episodes']:
            if row['false_safe']:
                records.append(dict(source=name,seed=row['seed'],count=row['false_safe'],
                    collision_parts=row['collision_parts'],classification='undetermined',
                    missing=['preimpact LiDAR','predicted path','applied command history']))
    seen={}
    for condition in ('V26-B','V26-D'):
        with np.load(PREVIOUS/'cpu'/condition/'rollout_4096.npz') as data:
            for t,i in np.argwhere(data['filter_false_safe']):
                fields=(data['observations'][t,i,:147], *(data[k][t,i] for k in
                    ('actions','filter_filtered','filter_physical','elapsed')))
                key=sha256(b''.join(np.asarray(x).tobytes() for x in fields)).hexdigest()
                if key in seen:
                    seen[key]['duplicate_sources'].append(condition)
                    continue
                entry=dict(source=condition,duplicate_sources=[],rollout_step=int(t),lane=int(i),key=key,count=1,
                    original=data['actions'][t,i].tolist(),filtered=data['filter_filtered'][t,i].tolist(),
                    measured=data['filter_physical'][t,i].tolist(),lidar_normalized=data['observations'][t,i,53:89].tolist(),
                    predicted_clearance=float(data['filter_clearance'][t,i]),classification='undetermined',
                    missing=['exact world pose and obstacle intersection','per-substep collision part/path'])
                seen[key]=entry
                records.append(entry)
    return dump('false_safe_analysis.json',dict(records=records,events=sum(x['count'] for x in records),
         rule='Identical training events deduplicated using common 147D pre-step observation, original/applied action and elapsed time. Exploration seeds are distinct.'))


def geometry_tests():
    from diagnostics25 import polygon_distance, scan, truth_distance, world_polygons, metrics as errors
    from risk25 import point_cloud,minima
    expected=[
        ('parallel',(-2.,2.,2.,2.),1.),('crossing',(-2.,0.,2.,0.),0.),
        ('tangent',(-2.,1.,2.,1.),0.),('corner',(2.,2.,2.,2.),2**.5),
        ('short',(1.01,0.,1.02,0.),.01),('degenerate_inside',(0.,0.,0.,0.),0.),
        ('endpoint',(1.,0.,2.,0.),0.)]
    for _,args,value in expected:
        np.testing.assert_allclose(segment_box(*args,1.,1.),value,atol=1e-12)
    _,c,r,s,_=v25.load()
    env=environment('V25-A',c,r,s,1,'cpu',OPTIONS['F0'])
    try:
        g=v25.geometry(env)
        local=np.array([[[-2.,.2],[2.,.2]]],dtype=np.float32)
        connected=np.array([[True,False]])
        actual=distances(local[:,None],np.ones((1,2),bool),connected,g.centers,g.axes,g.half)[0,0]
        reference=[]
        for poly in g.polygons:
            distance=min(polygon_distance(poly,box) for box in [np.array([[-2.,.2],[2.,.2],[2.,.20000001],[-2.,.20000001]])])
            reference.append(max(distance,0.))
        np.testing.assert_allclose(actual,reference,atol=2e-6)
        rng=np.random.default_rng(2026)
        poses=np.column_stack((rng.uniform(-.35,.25,128),rng.uniform(-1.,1.,128),rng.uniform(-np.pi,np.pi,128)))
        walls=np.array([[[.48,-1.4],[.54,-1.4],[.54,1.4],[.48,1.4]]])
        rays=scan(env,poses,[(.51,0.)],[0.],[(.03,1.4)])
        p,valid,pad=point_cloud(rays,g,'P0')
        joined=connections(rays,p,valid,g)
        discontinuity=rays.copy()
        discontinuity[0,:2]=[.3,2.]
        dp,dv,_=point_cloud(discontinuity,g,'P0')
        assert not connections(discontinuity,dp,dv,g)[0,0]
        truth=np.stack([truth_distance(g,pose,walls) for pose in poses])
        outputs={}
        for mode in ('P0','P1','P2','P3'):
            p2,v2,d2=point_cloud(rays,g,mode if mode!='P3' else 'P0')
            estimated=distances(p[:,None],valid,joined,g.centers,g.axes,g.half)[:,0] if mode=='P3' else minima(p2,v2,d2,g)
            outputs[mode]=[errors([dict(truth=t,estimate=e) for t,e in zip(truth[:,j],estimated[:,j])])
                           for j in range(3)]
        return dump('continuous_geometry_validation.json',dict(cases=[name for name,*_ in expected],
             footprint_comparison=actual.tolist(),rejects_large_range_jump=True,random_wall_poses=len(poses),
             part_order=['left','right','chassis'],static_validation=outputs,
             temporal='Existing substep sweep bound is unchanged; connected segments are an observation approximation.'))
    finally:
        env.close()


def rollout(settings,seeds,horizon,backend):
    from single_pickplace.training import rng_snapshot,rng_restore
    _,cfg,r,s,_=v25.load()
    state=rng_snapshot()
    model,bootstrap=v25.setup('V25-A',cfg,r,s,len(seeds),'cpu',42,64)
    bootstrap.close()
    env=environment('V25-A',cfg,r,s,len(seeds),'cpu',settings,backend=backend)
    sequences=[[] for _ in seeds]
    live=np.ones(len(seeds),bool)
    opt=[]
    try:
        env.reset()
        env._reset_indices(list(range(len(seeds))),list(seeds))
        obs=env.observation().cpu().numpy()
        torch.manual_seed(seeds[0]+100000)
        start=time.perf_counter()
        for step in range(round(horizon/cfg.dt)):
            if step%4==0:
                model.policy.reset_noise(len(seeds))
            with torch.no_grad():
                raw=model.policy.get_distribution(model.policy.obs_to_tensor(obs)[0]).get_actions().cpu().numpy()
            rays=env.rays.cpu().numpy().copy()
            before=env.pose.cpu().numpy().copy()
            velocity=env.velocity.cpu().numpy().copy()
            obs,reward,done,info=env.step(raw)
            poses=env.pose.cpu().numpy()
            for j in np.flatnonzero(live):
                row={k:v for k,v in info[j].items() if k!='terminal_observation'}
                row.update(base_pose=poses[j].tolist(),pre_pose=before[j].tolist(),pre_velocity=velocity[j].tolist(),
                           pre_lidar=rays[j].tolist(),raw=raw[j].tolist(),done24=bool(done[j]),
                           reward=float(reward[j]),action_vector=row['filter26']['filtered'])
                sequences[j].append(row)
            opt.append(info[0]['filter26']['seconds_batch'])
            live &= ~done
            if not live.any():
                break
        episodes=[metrics(seq,cfg,seed) for seed,seq in zip(seeds,sequences)]
        keep = ('base_pose','pre_pose','pre_velocity','pre_lidar','raw','filter26','object_pose_world',
                'ee_distance_m','ee_xyz','reason','collision_parts','reward_components','duration_s',
                'base_speed','base_angular_velocity','current_entry','sensor_grasp_this_step')
        traces = [[{key:row[key] for key in keep} for row in trace] for trace in sequences]
        return dict(episodes=episodes,summary=aggregate(episodes),wall_seconds=time.perf_counter()-start,
                    filter_seconds=sum(opt),traces=traces)
    finally:
        env.close()
        rng_restore(state)


def exploration(horizon=5.,seeds=None,backend='numba'):
    if seeds is None:
        seeds=list(range(86000,86020) if horizon==5. else range(86200,86220))
    name='exploration_5s_selection.json' if horizon==5. else 'exploration_45s_independent.json'
    out={}
    for label,key in (('F0','F0'),('F2','H0'),('F4','F4')):
        print(name,label,flush=True)
        out[label]=rollout(OPTIONS[key],seeds,horizon,backend)
        dump(name,dict(horizon=horizon,seeds=seeds,backend=backend,results=out))
    return out


def resolution_cases(anchors,g,dt):
    from filter26 import predict
    from risk25 import point_cloud
    rows=[]
    for anchor in anchors:
        rays=np.asarray(anchor['rays'],np.float32)[None]
        velocity=np.asarray(anchor['velocity'],np.float32)[None]
        original=np.asarray(anchor['desired'],np.float32)
        points,valid,pad=point_cloud(rays,g,'P0')
        # Nested grids plus the original rotation isolate discretization from
        # horizon, obstacle geometry, intervention timing and speed.
        y=np.r_[np.linspace(-g.limits[1],g.limits[1],129),original[1]]
        goals=np.column_stack((np.full(len(y),original[0]),y))[None]
        clear=predict(points,valid,pad,velocity,goals,g,.5,dt)[0][0].min(-1)
        nine=np.r_[np.arange(0,129,16),129]
        seventeen=np.r_[np.arange(0,129,8),129]
        center=nine[np.argsort(abs(clear[nine]-BASE.margin))[:2]]
        refined=np.unique(np.r_[nine,np.clip(center[:,None]+np.array([-8,-4,4,8]),0,128).ravel()])
        coarse_hit=(clear[nine]>=BASE.margin)
        preferred=nine[np.argmin(np.where(coarse_hit,abs(y[nine]-original[1]),np.inf))] if coarse_hit.any() else nine[np.argmax(clear[nine])]
        local=np.unique(np.r_[nine,np.clip(preferred+np.array([-8,-4,4,8]),0,128)])
        rows.append(dict(seed=anchor['seed'],offset=anchor['offset'],original_safe=bool(clear[-1]>=BASE.margin),
            grid9=bool(coarse_hit.any()),grid17=bool((clear[seventeen]>=BASE.margin).any()),
            local_refinement=bool((clear[local]>=BASE.margin).any()),
            boundary_refinement=bool((clear[refined]>=BASE.margin).any()),
            grid129=bool((clear>=BASE.margin).any()),best_dense_clearance=float(clear.max())))
    return table('candidate_resolution.csv',rows)


def branches(backend='numba'):
    from diagnostics25 import truth_distance
    _,cfg,r,s,_=v25.load()
    old=json.loads((v25.ROOT/'raw/v23_replay.json').read_text())
    episodes=[next(x for x in old if part in x['collision_parts'] and len(x['trace'])>16)
              for part in ('Left_Wheel_Tire_Link','Chasis_Link')]
    offsets=(2,4,6,8,10,15)
    names=tuple(OPTIONS)
    rows,anchors,paths=[],[],[]
    for offset in offsets:
        print('matched branches offset',offset,flush=True)
        n=len(episodes)*len(names)
        env=environment('V25-A',cfg,r,s,n,'cpu',OPTIONS['F0'],backend=backend)
        traces=[[] for _ in range(n)]
        starts=[len(e['trace'])-offset for e in episodes]
        live=np.ones(n,bool)
        try:
            seeds=[e['seed'] for e in episodes for _ in names]
            env.reset()
            env._reset_indices(list(range(n)),seeds)
            g=v25.geometry(env)
            walls=env.geometry.tables.cpu().numpy()
            anchor_hashes={}
            for step in range(max(starts)+offset+10):
                raw=np.zeros((n,5),np.float32)
                raw[:,0]=-1
                for j,(e,start) in enumerate(zip(episodes,starts)):
                    sl=slice(j*len(names),(j+1)*len(names))
                    raw[sl]=e['trace'][min(step,start)]['action_vector']
                    if step==start:
                        obs=env.observation().cpu().numpy()[sl]
                        state=np.column_stack((obs,env.pose.cpu().numpy()[sl],env.q.cpu().numpy()[sl],
                             env.qd.cpu().numpy()[sl],env.qdd.cpu().numpy()[sl],env.rays.cpu().numpy()[sl],
                             env.velocity.cpu().numpy()[sl]))
                        np.testing.assert_array_equal(state,np.broadcast_to(state[0],state.shape))
                        digest=sha256(state[0].tobytes()).hexdigest()
                        anchor_hashes[j]=digest
                        v=raw[sl][0,:2].copy()
                        v[0]=(v[0]+1)/2
                        idx=sl.start
                        anchors.append(dict(seed=e['seed'],offset=offset,hash=digest,rays=env.rays[idx].tolist(),
                                            desired=(v*g.limits).tolist(),velocity=env.velocity[idx].tolist()))
                desired=raw[:,:2].copy()
                desired[:,0]=(desired[:,0]+1)/2
                desired*=g.limits
                action=raw.copy()
                flags={}
                for k,name in enumerate(names):
                    if name=='F0':
                        continue
                    ids=[j*len(names)+k for j,start in enumerate(starts)
                         if start<=step<start+offset+10 and live[j*len(names)+k]]
                    if not ids:
                        continue
                    chosen,diag=select(env.rays[ids].cpu().numpy(),env.velocity[ids].cpu().numpy(),
                                       desired[ids],g,cfg.arm_dt,OPTIONS[name])
                    normalized=chosen/g.limits
                    normalized[:,0]=normalized[:,0]*2-1
                    action[ids,:2]=normalized
                    for i,lane in enumerate(ids):
                        flags[lane]=dict(kind=str(diag['kind'][i]),feasible=bool(diag['feasible'][i]),
                            same_forward=bool(chosen[i,0]==desired[lane,0]),command=chosen[i].tolist(),
                            desired=desired[lane].tolist(),clearance=float(diag['clearance'][i])
                            if np.isfinite(diag['clearance'][i]) else None)
                before=env.pose.cpu().numpy().copy()
                rays=env.rays.cpu().numpy().copy()
                _,_,done,info=env.step(action)
                poses=env.pose.cpu().numpy()
                for i in np.flatnonzero(live):
                    start=starts[i//len(names)]
                    if start<=step<start+offset+10:
                        record=flags.get(i,dict(kind='none',same_forward=True,feasible=False,
                                               desired=desired[i].tolist(),command=desired[i].tolist(),clearance=None))
                        x=info[i]
                        record.update(pose=poses[i].tolist(),pre_pose=before[i].tolist(),rays=rays[i].tolist(),ee=x['ee_xyz'],
                            speed=x['base_speed'],yaw=x['base_angular_velocity'],reason=x['reason'],parts=x['collision_parts'],
                            ee_distance=x['ee_distance_m'],truth_clearance=float(truth_distance(g,poses[i],walls).min()),
                            time=x['duration_s'])
                        traces[i].append(record)
                live &= ~done
            for i,trace in enumerate(traces):
                if not trace:
                    continue
                arm=i//len(names)
                changed=[q for q in trace if q['kind']!='none']
                first=next((j for j,q in enumerate(trace) if q['ee_distance']<=.3 and q['reason']=='running'),None)
                safe_time=0. if first is None else trace[-1]['time']-trace[first]['time']
                rows.append(dict(seed=seeds[i],offset=offset,mode=names[i%len(names)],state_hash=anchor_hashes[arm],
                    collision=trace[-1]['reason']=='body_collision',reason=trace[-1]['reason'],
                    false_safe=bool(trace[-1]['feasible'] and trace[-1]['reason']=='body_collision'),
                    changes=len(changed),turn=sum(q['kind']=='turn' for q in changed),
                    reduce=sum(q['kind']=='reduce' for q in changed),brake=sum(q['kind']=='brake' for q in changed),
                    same_forward=sum(q['same_forward'] for q in changed),speed=float(np.mean([q['speed'] for q in trace])),
                    ee_min=min(q['ee_distance'] for q in trace),truth_clearance=min(q['truth_clearance'] for q in trace),
                    safety_after_30cm_seconds=safe_time,steps=len(trace)))
                paths.append(dict(seed=seeds[i],offset=offset,mode=names[i%len(names)],trace=trace))
        finally:
            env.close()
        table('intervention_timing.csv',rows)
        dump('branch_traces.json',paths)
    resolution_cases(anchors,g,cfg.arm_dt)
    comparison=[]
    for mode in names:
        s=[row for row in rows if row['mode']==mode]
        comparison.append(dict(mode=mode,anchors=len(s),collisions=sum(row['collision'] for row in s),
            false_safe=sum(row['false_safe'] for row in s),mean_speed=float(np.mean([row['speed'] for row in s])),
            **{k:sum(q[k] for q in s) for k in ('changes','turn','reduce','brake','same_forward')}))
    return table('filter_candidate_comparison.csv',comparison)


def reachability(count=1800):
    v25.load()
    from diagnostics25 import truth_distance
    from single_pickplace.rl.planar_grasp.fingers import audit
    _,cfg,r,s,_=v25.load()
    env=environment('V25-A',cfg,r,s,6,'cpu',OPTIONS['F0'])
    try:
        seeds=list(range(86700,86706))
        env.reset()
        env._reset_indices(list(range(6)),seeds)
        positions=env.object_xy.cpu().numpy()
        angle=env.object_yaw.cpu().numpy()
        arm=env.references[0].arm
        g=v25.geometry(env)
        walls=env.geometry.tables.cpu().numpy()
        rng=np.random.default_rng(2609)
        q=[]
        feasible_position=0
        for i in range(count):
            joints=rng.uniform(arm.lower,arm.upper)
            try:
                full,_,_=arm.kin.motion(joints,np.zeros(3),np.zeros(3))
            except ValueError:
                continue
            q.append((i,joints,full))
            feasible_position+=1
        q_tensor=env.geometry.tensor(np.stack([e[2] for e in q]))
        tools,yaws,_=env.geometry.fk(q_tensor)
        tools=tools.cpu().numpy()
        yaws=yaws.cpu().numpy()
        rows=[]
        pad=.006
        for a,((i,joints,_),tool,local_yaw) in enumerate(zip(q,tools,yaws)):
            assert abs(tool[2]-cfg.height)<1e-5
            j=i%len(positions)
            error=rng.uniform(-.15,.15)
            yaw=angle[j]-local_yaw+error
            heading=g.heading-local_yaw
            advance=np.array([np.cos(heading),np.sin(heading)])
            if advance[0]<=.3:
                continue
            stop=np.array([.01,rng.uniform(-.008,.008)])
            x_start=cfg.finger_length/2+np.linalg.norm(cfg.object_size[:2])/2+.005
            travel=(x_start-stop[0])/advance[0]
            start=stop+travel*advance
            entry,penetration=audit(cfg,start,-error,stop,-error,cfg.opening,False)
            if not entry or penetration:
                continue
            co,si=np.cos(yaw),np.sin(yaw)
            rotation=np.array([[co,-si],[si,co]])
            phi=yaw+local_yaw
            turn=np.array([[np.cos(phi),-np.sin(phi)],[np.sin(phi),np.cos(phi)]])
            end_base=positions[j]-rotation@tool[:2]-turn@stop
            move=turn@advance
            count_steps=max(2,int(np.ceil(travel/(2*pad)))+1)
            poses=np.linspace(end_base-travel*move,end_base,count_steps)
            minimum=min(float(truth_distance(g,[*base,yaw],walls).min()) for base in poses)-pad
            rows.append(dict(seed=seeds[j],arm=joints.tolist(),end_pose=[*end_base,yaw],
                             clearance_lower_bound=minimum,positive_speed_m_s=.15,straight_travel_m=travel))
        return dump('reachability_validation.json',dict(sampled=count,joint_height_feasible=feasible_position,
            normal_entry_geometry=len(rows),margin_counts={str(m):sum(x['clearance_lower_bound']>=m for x in rows)
            for m in (.02,.04,.06,.08)},workspace_samples=len(seeds),feasible_poses=rows,
            scope='Fixed-joint forward sweep, sampled configurations; table truth and original finger audit are diagnostic only. Not a full reachable-set estimate.'))
    finally:
        env.close()


def outcomes():
    from core import split_reward
    _,cfg,region,sensors,_=v25.load()
    env=environment('V25-A',cfg,region,sensors,1,'cpu',OPTIONS['F0'])
    heading_offset=v25.geometry(env).heading
    env.close()
    path=OUT/'exploration_45s_independent.json'
    data=json.loads(path.read_text())
    records=[]
    for mode,result in data['results'].items():
        for seed,trace in zip(data['seeds'],result['traces']):
            if trace[-1]['reason']!='out_of_bounds':
                continue
            rows=[]
            for row in trace:
                xy=np.array(row['base_pose'][:2])
                target=np.asarray(row['object_pose_world'][:2])-xy
                theta=row['base_pose'][2]+heading_offset
                heading=np.array([np.cos(theta),np.sin(theta)])
                heads=split_reward(row['reward_components'])
                rows.append(dict(time=row['duration_s'],object_distance=float(np.linalg.norm(target)),
                    ee_distance=row['ee_distance_m'],pose=row['base_pose'],speed=row['base_speed'],
                    yaw_rate=row['base_angular_velocity'],heading_alignment=float(heading@target),
                    command=row['filter26']['desired'],applied=row['filter26']['command'],
                    intervened=row['filter26']['intervened'],approach=float(heads[0]),safety_time=float(heads[3])))
            distance=np.asarray([row['object_distance'] for row in rows])
            departure=next((i for i in range(len(rows)-5) if distance[i+5]-distance[i]>.05),None)
            records.append(dict(mode=mode,seed=seed,terminal_seconds=rows[-1]['time'],
                last_intervention_seconds=max((q['time'] for q in rows if q['intervened']),default=None),
                sustained_departure_seconds=None if departure is None else rows[departure]['time'],
                turns_back_after_departure=departure is not None and any(q['heading_alignment']>0
                    for q in rows[departure+5:]),trace=rows))
    joint={str(seed):{mode:run['episodes'][i]['reason'] for mode,run in data['results'].items()}
           for i,seed in enumerate(data['seeds'])}
    return dump('out_of_bounds_analysis.json',dict(records=records,matched_initial_state_outcomes=joint,
                scope='Shared seed and initial search noise; closed-loop changes after intervention. Late-state isolation is reported separately if available.'))


def kinematic_path(pose, velocity, goal, g, duration, dt):
    pose=np.array(pose,float)
    command=np.array(velocity,float)
    elapsed=0.
    path=[pose.copy()]
    while elapsed<duration-1e-9:
        command+=np.clip(goal-command,-g.acceleration*g.control,g.acceleration*g.control)
        span=min(g.control,duration-elapsed)
        n=max(1,int(np.ceil(span/dt-1e-9)))
        h=span/n
        for _ in range(n):
            old=pose[2]
            turn=command[1]*h
            heading=old+g.heading+turn/2
            travel=command[0]*h*np.sinc(turn/(2*np.pi))
            pose[2]+=turn
            dc,ds=np.cos(old)-np.cos(pose[2]),np.sin(old)-np.sin(pose[2])
            pose[:2]+=[travel*np.cos(heading)+g.axle[0]*dc-g.axle[1]*ds,
                        travel*np.sin(heading)+g.axle[0]*ds+g.axle[1]*dc]
            path.append(pose.copy())
        elapsed+=span
    return np.asarray(path)


def false_safe_replays():
    from diagnostics25 import truth_distance
    from filter26 import predict
    from risk25 import point_cloud
    _,cfg,r,s,_=v25.load()
    env=environment('V25-A',cfg,r,s,1,'cpu',OPTIONS['F0'])
    g=v25.geometry(env)
    walls=env.geometry.tables.cpu().numpy()
    env.close()
    output=[]
    for file in ('exploration_5s_selection.json','exploration_45s_independent.json','historical_replay_45s.json'):
        src=OUT/file
        if not src.is_file():
            continue
        with src.open() as stream:
            data=json.load(stream)
        for label,run in data['results'].items():
            options=OPTIONS['H0' if label=='F2' else label]
            for seed,trace in zip(data['seeds'],run['traces']):
                for i,row in enumerate(trace):
                    diag=row['filter26']
                    if not diag['false_safe']:
                        continue
                    ray=np.array(row['pre_lidar'],np.float32)[None]
                    v=np.array(row['pre_velocity'],np.float32)[None]
                    goal=np.array(diag['command'],np.float32)[None,None]
                    points,valid,pad=point_cloud(ray,g,'P0')
                    connected=connections(ray,points,valid,g)
                    estimates={}
                    for geometry in ('P0','P3'):
                        d=predict(points,valid,pad,v,goal,g,options.horizon,cfg.arm_dt,False,
                                  connected if geometry=='P3' else None)[0][0,0]
                        estimates[geometry]=[float(x) if np.isfinite(x) else None for x in d]
                    pre_seconds=trace[i-1]['duration_s'] if i else 0.
                    t=row['duration_s']-pre_seconds
                    predicted_actual=kinematic_path(row['pre_pose'],v[0],goal[0,0],g,t,cfg.arm_dt)
                    err=float(np.max(abs(predicted_actual[-1]-row['base_pose'])))
                    predicted=kinematic_path(row['pre_pose'],v[0],goal[0,0],g,options.horizon,cfg.arm_dt)
                    truth=np.stack([truth_distance(g,p,walls) for p in predicted_actual])
                    p3=min((x for x in estimates['P3'] if x is not None),default=float('inf'))
                    p0=min((x for x in estimates['P0'] if x is not None),default=float('inf'))
                    if p0>=options.margin and p3<options.margin:
                        classification='P0 misses risk captured by accepted continuous LiDAR connection'
                    else:
                        classification='undetermined beam-gap/occlusion/coverage'
                    output.append(dict(source=file,seed=seed,mode=label,tick=i,parts=row['collision_parts'],
                       classification=classification,one_step_pose_max_error=err,estimated_parts=estimates,
                       nominal_sampled_true_min=truth.min(0).tolist(),pre_pose=row['pre_pose'],
                       actual_pose=row['base_pose'],actual_path=[row['pre_pose'],row['base_pose']],
                       predicted_path=predicted.tolist(),rays=row['pre_lidar'],initial_velocity=v[0].tolist(),
                       original=row['raw'],applied=diag['filtered'],walls=walls.tolist()))
    return dump('false_safe_replays.json',dict(events=output,
       attribution='P0/P3 comparison is a sensitivity test. It does not uniquely identify line-of-sight or obscuration. Initial and final actual poses only.'))


def replay_historical():
    seeds=list(range(86100,86108))
    return dump('historical_replay_45s.json',dict(seeds=seeds,horizon=45.,backend='numba',
            results={'F2':rollout(BASE,seeds,45.,'numba')}))


def late_branches(source='exploration_5s_selection.json',reason='body_collision',offset=8,backend='numba',closed=True):
    """Replay the base prefix, then branch two identical lanes."""
    data=json.loads((OUT/source).read_text())
    samples=[(seed,t) for seed,t in zip(data['seeds'],data['results']['F0']['traces'])
             if t[-1]['reason']==reason and len(t)>offset][:4]
    if not samples:
        return []
    from single_pickplace.training import rng_snapshot,rng_restore
    _,cfg,r,s,_=v25.load()
    state=rng_snapshot()
    count=2*len(samples)
    model,unused=v25.setup('V25-A',cfg,r,s,count,'cpu',42,64)
    unused.close()
    env=environment('V25-A',cfg,r,s,count,'cpu',CANDIDATE,backend=backend)
    env.filter_modes[:]='F0'
    starts=[len(t)-offset for _,t in samples]
    record=[dict(seed=seed,mode=mode,trace=[]) for seed,_ in samples for mode in ('F0','F4')]
    live=np.ones(count,bool)
    try:
        env.reset()
        env._reset_indices(list(range(count)),[seed for seed,_ in samples for _ in range(2)])
        obs=env.observation().cpu().numpy()
        torch.manual_seed(26008)
        for i in range(max(starts)+offset+15):
            if closed:
                if i%4==0:
                    model.policy.reset_noise(count)
                    noise=model.policy.action_dist.exploration_matrices
                    noise[1::2].copy_(noise[::2])
                with torch.no_grad():
                    raw=model.policy.get_distribution(model.policy.obs_to_tensor(obs)[0]).get_actions().cpu().numpy()
            else:
                raw=np.zeros((count,5),np.float32)
                raw[:,0]=-1
            for j,((seed,trace),begin) in enumerate(zip(samples,starts)):
                a,b=2*j,2*j+1
                if i<begin or not closed:
                    raw[a:b+1]=trace[min(i,len(trace)-1)]['raw']
                if i==begin:
                    state_values=np.column_stack((obs[a:b+1],env.pose[a:b+1].cpu().numpy(),
                       env.q[a:b+1].cpu().numpy(),env.qd[a:b+1].cpu().numpy(),env.rays[a:b+1].cpu().numpy()))
                    np.testing.assert_array_equal(state_values[0],state_values[1])
                    digest=sha256(state_values[0].tobytes()).hexdigest()
                    record[a]['hash']=record[b]['hash']=digest
                    env.filter_modes[b]='F4'
            obs,_,done,infos=env.step(raw)
            for lane in np.flatnonzero(live):
                begin=starts[lane//2]
                if begin<=i<begin+offset+15:
                    x=infos[lane]
                    record[lane]['trace'].append(dict(time=x['duration_s'],reason=x['reason'],ee=x['ee_distance_m'],
                                     speed=x['base_speed'],filter=x['filter26'],pose=env.pose[lane].tolist()))
            live &= ~done
        for row in record:
            if row['trace']:
                row['outcome']=row['trace'][-1]['reason']
        return dump(f'late_{reason}_{"feedback" if closed else "frozen_sequence"}.json',
                    dict(backend=backend,offset=offset,results=record,
                         protocol='Fixed historical prefix, identical observed branch states; paired fresh gSDE noise after branching in feedback mode.'))
    finally:
        env.close()
        rng_restore(state)
