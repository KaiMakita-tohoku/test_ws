from collections import Counter
import hashlib

from runner26 import *

ROOT = v25.ROOT/'gpu'
DIAGNOSTIC_POINTS = [('V23-D',49152),('V25-A',49152),('V25-C',32768),
                     ('V25-C',49152),('V25-D',49152),('V25-D',65536)]


def aggregate(data):
    by_distance = {}
    for distance in ('0.3','0.15','0.1'):
        rows = [x['safe_windows'][distance] for x in data]
        by_distance[distance] = dict(reached=sum(r['reached_before_violation'] for r in rows),
            until_episode_end=sum(bool(r.get('until_episode_end')) for r in rows),
            windows={str(w):dict(Counter(r.get('windows',{}).get(str(w),'not_reached') for r in rows))
                     for w in (.5,1.,2.)})
    return dict(n=len(data),ee=float(np.mean([x['ee_min'] for x in data])),
                mean_speed=float(np.mean([x['speed'] for x in data])),
                stopped=float(np.mean([x['stop_fraction'] for x in data])),
                unsafe=sum(x['unsafe'] for x in data),entry=sum(x['entry'] for x in data),
                grasp=sum(x['valid_moving_grasp'] for x in data),success=sum(x['success'] for x in data),
                reasons=dict(Counter(x['reason'] for x in data)),safe_windows=by_distance,
                **{k:sum(x.get(k,0) for x in data) for k in
                   ('interventions','turn','reduced','brake','false_safe','forward_maintained','steps')})


def audit():
    out = {}
    for label in ('A','B','C','D'):
        folder = ROOT/f'V25-{label}'
        results = v25.read(folder/'evaluation_65536.json')
        out[label] = dict(final={key:aggregate(episodes) for key,episodes in results.items()},
                          completion=v25.read(folder/'complete.json'))
    return save('v25_audit.json',out)


def fixture(cfg,region,sensors):
    return environment('V25-A',cfg,region,sensors,1,'cpu',Settings(mode='F0'))


def unit_tests():
    _,cfg,region,sensors,_=v25.load()
    env=fixture(cfg,region,sensors)
    try:
        env.reset()
        g=v25.geometry(env)
        clear=np.full((1,len(g.beams)),g.range_max,np.float32)
        hold=np.zeros((1,2),np.float32)
        desired=np.array([[.55,.2]],np.float32)
        for mode in ('F1','F2','F3'):
            options=Settings(mode=mode)
            action, data=select(clear,hold,desired,g,cfg.arm_dt,options)
            np.testing.assert_array_equal(action,desired)
            assert data['feasible'][0]
            action,data=select(clear,hold,hold,g,cfg.arm_dt,options)
            np.testing.assert_array_equal(action,hold)
            bad=clear.copy()
            bad[0,0]=np.nan
            action,data=select(bad,hold,desired,g,cfg.arm_dt,options)
            assert data['unknown'][0] and not data['feasible'][0] and data['kind'][0]=='brake'
            np.testing.assert_array_equal(action,hold)
            obs,_,_,info=env.step(np.array([[-1,0,.1,.2,.3]],np.float32))
            assert info[0]['filter26']['physical']==[0.,0.]
        second=fixture(cfg,region,sensors)
        plain=v25.env_for('V22-D',cfg,region,sensors,1,'cpu',False,v25.SPEC)
        try:
            first_obs=second.reset()
            second_obs=plain.reset()
            np.testing.assert_array_equal(first_obs,second_obs)
            sample=np.array([[.7,-.4,.2,-.8,.9]],np.float32)
            observed=second.step(sample)
            reference=plain.step(sample)
            for a,b in zip(observed[:3],reference[:3]):
                np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(observed[0][0,16:21],sample[0])
            actual=observed[3][0]['filter26']['physical']
            np.testing.assert_allclose(actual,[.08,-.2],atol=1e-6)
        finally:
            second.close()
            plain.close()
        return save('regression.json',dict(pass_through=True,invalid_brake=True,physical_stop_minus_one=True,
                    f0_observations_rewards_done_exact=True,previous_action_applied=True,acceleration_limit=True))
    finally:
        env.close()


def branches(settings=Settings(), offset=4, source='v23'):
    _,cfg,r,s,_=v25.load()
    if source=='v23':
        archived=v25.read(v25.ROOT/'raw/v23_replay.json')
        episodes=([e for e in archived if 'Left_Wheel_Tire_Link' in e['collision_parts']][:5]+
                  [e for e in archived if 'Chasis_Link' in e['collision_parts']][:3])
    else:
        archived=v25.read(ROOT/'V25-D'/'traces/49152_deterministic.json')
        episodes=[e for e in archived if e['trace'][-1]['reason']=='body_collision'][:8]
    modes=('F0','F1','F2','F3')
    seeds=[ep['seed'] for ep in episodes for _ in modes]
    env=environment('V25-A',cfg,r,s,len(seeds),'cpu',settings)
    env.filter_modes[:]='F0'
    traces=[[] for _ in seeds]
    matches=[]
    prefixes=[max(0,len(e['trace'])-offset) for e in episodes]
    try:
        env.reset()
        env._reset_indices(list(range(len(seeds))),seeds)
        obs=env.observation().cpu().numpy()
        for tick in range(max(prefixes)+10):
            commands=np.zeros((len(seeds),5),np.float32)
            commands[:,0]=-1
            for j,(ep,start) in enumerate(zip(episodes,prefixes)):
                block=slice(j*4,j*4+4)
                if tick==start:
                    fields=[obs[block],env.pose[block].cpu().numpy(),env.q[block].cpu().numpy(),
                            env.qd[block].cpu().numpy(),env.qdd[block].cpu().numpy(),
                            env.rays[block].cpu().numpy(),env.velocity[block].cpu().numpy()]
                    state=np.concatenate(fields,axis=1)
                    np.testing.assert_array_equal(state,np.broadcast_to(state[0],state.shape))
                    matches.append(dict(seed=ep['seed'],prefix=start,observed_state_sha256=hashlib.sha256(state[0].tobytes()).hexdigest()))
                    env.filter_modes[block]=modes
                action_tick=min(tick,start)
                commands[block]=ep['trace'][action_tick]['action_vector']
            obs,reward,done,infos=env.step(commands)
            poses=env.pose.cpu().numpy()
            for i,info in enumerate(infos):
                j=i//4
                if prefixes[j]<=tick<prefixes[j]+10 and (not traces[i] or not traces[i][-1]['done24']):
                    row={k:v for k,v in info.items() if k!='terminal_observation'}
                    row.update(base_pose=poses[i].tolist(),action_vector=info['filter26']['filtered'],
                               done24=bool(done[i]),reward=float(reward[i]))
                    traces[i].append(row)
        results=[dict(mode=modes[i%4],**metrics(t,cfg,seeds[i])) for i,t in enumerate(traces)]
        return save(f'branches_{source}_{settings.geometry}_{offset}.json',
                    dict(settings=asdict(settings),anchor=matches,
                         protocol='Held Actor command and arm for 1 s, common CPU replay prefix; observed state matched, RNG internals not hashed.',
                         comparison={m:aggregate([row for row in results if row['mode']==m]) for m in modes},
                         episodes=results,traces=traces))
    finally:
        env.close()


def exploration(settings, seeds, horizon, name):
    _,cfg,r,s,_=v25.load()
    torch.set_num_threads(1)
    model,env=v25.setup('V25-A',cfg,r,s,len(seeds),'cpu',42,64)
    try:
        output={}
        for mode in ('F0',settings.mode):
            episodes=evaluate(model,'V25-A',seeds,True,replace(settings,mode=mode),horizon)
            output[mode]=dict(summary=aggregate(episodes),episodes=episodes)
        return save(f'exploration_{name}.json',dict(settings=asdict(settings),horizon=horizon,results=output))
    finally:
        env.close()


def trained(settings,seeds,horizon=45.,points=DIAGNOSTIC_POINTS):
    from runner24 import V23
    outputs={}
    v25.load()
    for name,step in points:
        folder=(V23/'runs/gpu'/name if name=='V23-D' else ROOT/name)
        observation='V25-A' if name=='V23-D' else name
        model=v25.StablePPO.load(folder/f'checkpoint_{step}.zip',device='cpu')
        item={}
        for stochastic in (False,True):
            for mode in ('F0',settings.mode):
                print(name,step,stochastic,mode,flush=True)
                episodes=evaluate(model,observation,seeds,stochastic,replace(settings,mode=mode),horizon)
                item[f'{mode}_{"stochastic" if stochastic else "deterministic"}']=dict(summary=aggregate(episodes),episodes=episodes)
        outputs[f'{name}_{step}']=item
        save('trained_diagnostics.json',dict(horizon=horizon,settings=asdict(settings),results=outputs))
    return outputs


def geometry_validation(count=192):
    from diagnostics25 import scan, truth_distance, world_polygons, metrics as distance_metrics
    from risk25 import PARTS, static
    from filter26 import predict, point_cloud
    _,cfg,r,s,_=v25.load()
    env=fixture(cfg,r,s)
    try:
        g=v25.geometry(env)
        random=np.random.default_rng(26)
        # Plane poses are sampled relative to a known validation wall. Clearance
        # and contact labels are computed independently, outside select().
        pose=np.zeros((count,3),np.float32)
        pose[:,0]=random.uniform(-.45,.36,count)
        pose[:,1]=random.uniform(-1.,1.,count)
        pose[:,2]=random.uniform(-np.pi,np.pi,count)
        center=(.52,0.)
        half=np.array([.05,1.6])
        wall=world_polygons(np.array([[[-1,-1],[1,-1],[1,1],[-1,1]]])*half,(*center,0.))
        rays=scan(env,pose,[center],[0.],[half])
        exact=np.stack([truth_distance(g,p,wall) for p in pose])
        # Compute path truth from the physical axle formula using fine sampling
        # and polygon separation. This test holds a straight physical speed.
        velocity=np.zeros((count,2),np.float32)
        velocity[:,0]=.4
        goals=velocity[:,None]
        moving=pose.copy()
        heading=pose[:,2]+g.heading
        swept=exact.copy()
        for t in np.linspace(.01,.5,50):
            moving[:,0]=pose[:,0]+t*.4*np.cos(heading)
            moving[:,1]=pose[:,1]+t*.4*np.sin(heading)
            swept=np.minimum(swept,np.stack([truth_distance(g,p,wall) for p in moving]))
        result={}
        for mode in ('P0','P1','P2'):
            points,valid,pad=point_cloud(rays,g,mode)
            # Same segment covering rule as the filter.
            if mode!='P0':
                endpoints=points[:,:rays.shape[1]]
                spacing=np.linalg.norm(endpoints-np.roll(endpoints,-1,axis=1),axis=-1)/8
                pad[:,rays.shape[1]:]+=np.tile(spacing,(1,3))
            estimate=predict(points,valid,pad,velocity,goals,g,.5,cfg.arm_dt)[0][:,0]
            result[mode]={stage:{part:distance_metrics([dict(truth=t,estimate=v) for t,v in
                        zip(truth[:,i],found[:,i])]) for i,part in enumerate(PARTS)}
                        for stage,truth,found in [('static',exact,static(rays,g,mode)[:,:3]),('moving',swept,estimate)]}
        return save('geometry_validation.json',dict(cases=count,obstacle='straight wall varying pose',horizon=.5,
                 risk_threshold_m=.07,comparison=result))
    finally:
        env.close()


def performance(settings):
    _,cfg,r,s,_=v25.load()
    records=[]
    for n in (1,64):
        for mode in ('F0',settings.mode):
            env=environment('V25-A',cfg,r,s,n,'cpu',replace(settings,mode=mode),True)
            try:
                env.seed(42)
                env.reset()
                action=np.tile([.7,.2,0.,0.,0.],(n,1))
                env.step(action)
                before=time.process_time()
                st=time.perf_counter()
                k=0.
                for _ in range(5):
                    _,_,_,info=env.step(action)
                    k+=info[0]['filter26']['seconds_batch']
                elapsed=time.perf_counter()-st
                records.append(dict(lanes=n,mode=mode,steps=5,total_seconds=elapsed,filter_seconds=k,
                                    process_cpu_seconds=time.process_time()-before,transitions_per_second=n*5/elapsed))
            finally:
                env.close()
    return save('performance.json',records)


def reachability():
    """Empirical joint reachability screen on collision-replay windows."""
    from diagnostics25 import truth_distance
    _,cfg,r,s,_=v25.load()
    env=fixture(cfg,r,s)
    try:
        geom=v25.geometry(env)
        obstacles=env.geometry.tables.cpu().numpy()
        data=v25.read(v25.ROOT/'raw/v23_replay.json')
        rows=[]
        for episode in data:
            for tick,row in enumerate(episode['trace'][-20:]):
                if row['safety_cost']:
                    continue
                clearance=float(truth_distance(geom,row['base_pose'],obstacles).min())
                rows.append(dict(seed=episode['seed'],tick_from_end=tick-min(20,len(episode['trace'])),
                    clearance=clearance,ee=float(row['ee_distance_m']),entry=bool(row['current_entry']),
                    forward=float(row['base_speed'])))
        summary={}
        for margin in (.02,.04,.06,.08):
            subset=[x for x in rows if x['clearance']>=margin and x['forward']>.01]
            summary[str(margin)]=dict(samples=len(subset),within_30cm=sum(x['ee']<=.30 for x in subset),
                within_10cm=sum(x['ee']<=.10 for x in subset),normal_entry=sum(x['entry'] for x in subset),
                minimum_ee=min((x['ee'] for x in subset),default=None))
        return save('reachability.json',dict(scope='Empirical v23 replay; sampled trajectories do not establish the complete reachable set.',
                                             summary=summary,states=rows))
    finally:
        env.close()


def cross_evaluate(settings,seeds=v25.SEEDS,device='cpu',tag='gpu'):
    v25.load()
    for condition,observation in OBS.items():
        folder=OUT/tag/condition
        checkpoint=folder/'checkpoint_65536.zip'
        if not checkpoint.is_file():
            continue
        model=v25.StablePPO.load(checkpoint,device=device)
        modes={}
        for mode in ('F0',settings.mode):
            for sampled in (False,True):
                episodes=evaluate(model,observation,seeds,sampled,replace(settings,mode=mode),device=device)
                modes[f'{mode}_{sampled}']=dict(summary=aggregate(episodes),episodes=episodes)
        save(f'cross_{condition}.json',modes)


def rollout_audit(tag='cpu'):
    v25.load()
    results={}
    for condition in OBS:
        folder=OUT/tag/condition
        path=folder/'rollout_4096.npz'
        if not path.is_file():
            continue
        model=v25.StablePPO.load(folder/'checkpoint_0.zip',device='cpu')
        with np.load(path) as data, torch.no_grad():
            obs=data['observations'].reshape(-1,data['observations'].shape[-1])
            actions=data['actions'].reshape(-1,5)
            indices=np.arange(0,len(obs),4)
            tensor=model.policy.obs_to_tensor(obs[indices])[0]
            recomputed=model.policy.evaluate_actions(tensor,torch.from_numpy(actions[indices]))[1].numpy()
            old=data['log_probs'].reshape(-1)[indices]
            error=float(abs(recomputed-old).max())
            np.testing.assert_allclose(recomputed,old,atol=2e-5,rtol=2e-5)
            next_observations=data['next_obs'][~data['done'],16:21]
            np.testing.assert_array_equal(next_observations,data['filter_filtered'][~data['done']])
            results[condition]=dict(sampled=len(indices),log_prob_max_abs=error,
                ratio_max_abs_from_one=float(abs(np.exp(recomputed-old)-1).max()),
                applied_previous_action_exact=True,
                C2_backend=getattr(model,'c2_backend',{'name':'reference','note':'Early smoke before manifest wiring'}))
    return save('rollout_audit.json',results)


def analytical_cases():
    from diagnostics25 import scan
    _,cfg,r,s,_=v25.load()
    env=fixture(cfg,r,s)
    try:
        g=v25.geometry(env)
        front=float(g.polygons[...,0].max())
        side=float(abs(g.polygons[...,1]).max())
        options=Settings(geometry='P0')
        cases=[('front_wall',(front+.31,0.),(0.025,2.),(.4,0.),(.6,0.)),
               ('parallel_left',(0.,side+.18),(2.,.025),(.3,0.),(.4,0.)),
               ('parallel_right',(0.,-side-.18),(2.,.025),(.3,0.),(.4,0.)),
               ('corner',(front+.14,side+.13),(.025,.10),(.35,0.),(.55,0.)),
               ('infeasible',(front+.016,0.),(.025,2.),(.5,0.),(.5,0.))]
        output={}
        for name,center,half,velocity,command in cases:
            rays=scan(env,np.zeros((1,3)),[center],[0.],[half])
            v=np.asarray([velocity],np.float32)
            desire=np.asarray([command],np.float32)
            applied,d=select(rays,v,desire,g,cfg.arm_dt,options)
            applied2,d2=select(np.repeat(rays,2,axis=0),np.repeat(v,2,axis=0),
                              np.repeat(desire,2,axis=0),g,cfg.arm_dt,options)
            np.testing.assert_array_equal(np.repeat(applied,2,axis=0),applied2)
            np.testing.assert_array_equal(np.repeat(d['kind'],2),d2['kind'])
            output[name]=dict(command=list(command),applied=applied[0].tolist(),kind=str(d['kind'][0]),
                feasible=bool(d['feasible'][0]),predicted=float(d['clearance'][0]) if np.isfinite(d['clearance'][0]) else None)
        return save('analytical_cases.json',dict(cases=output,lane_independence=True))
    finally:
        env.close()
