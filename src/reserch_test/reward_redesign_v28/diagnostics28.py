import csv
from collections import Counter

from runner28 import *
from novelty28 import FEATURES,cells,widths


def csv_save(name,rows):
    if not rows:
        raise ValueError(f'No rows for {name}')
    with (OUT/name).open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    return rows


def observation_audit():
    path=v25.ROOT/'results'/'observation_elements.csv'
    rows=list(csv.DictReader(path.open()))
    categories={
        'base_physical':(0,6),'arm_physical':(6,16),'previous_action':(16,21),
        'relative_state':(21,29),'ee_velocity':(29,31),'gripper_and_history':(31,38),
        'remaining_time':(38,39),'camera':(39,42),'additional_gripper':(42,46),
        'reward_history':(46,53),'lidar':(53,89),'progress_history':(89,90),
        'c2':(90,141),'phase_and_reward_history':(141,147)}
    assert sum(int(r['dimension']) for r in rows)==147
    return save('exploration_feature_definition.json',dict(
        observation=rows,categories=categories,features=FEATURES,
        widths={k:widths(k).tolist() for k in FEATURES},main='Z2',scope='combined',
        missing=['absolute base pose absent from 147D', 'object-relative yaw absent; EE sine/cosine is in the base frame'],
        retained='joint and base velocity, joint angle, object vectors, EE heading, gripper aperture and IR',
        input_scale='radians for joint angle, metres for relative vectors, normalized fractions for speeds and aperture. RND uses four bin widths and clips to ±5.',
        z3_lidar='four evenly spaced beams; no simulator-clearance features',
        hash='tuple equality after quantization; dictionary resolves native hash collisions'))


def novelty_tests():
    _,cfg,r,s,_=v25.load()
    e=environment('V25-A',cfg,r,s,4,'cpu',Settings(mode='F0'),False,'reference')
    try:
        e.seed(42)
        bank=e.reset()
        x=encode(bank)
        z=encode(np.repeat(bank[:1],4,axis=0))
        cnt=Counts(4)
        initial=cnt.score(z)
        second=cnt.score(z)
        assert np.all(initial==1)
        np.testing.assert_allclose(second,.5*(1/np.sqrt(5)+1/np.sqrt(2)))
        permutation=np.array([2,1,0,3])
        ent=Counts(4)
        other=np.concatenate([z[:2],x[1:3]])
        expected=ent.score(other)
        ordered=Counts(4)
        np.testing.assert_array_equal(ordered.score(other[permutation]),expected[permutation])
        old=cnt.global_counts.copy()
        cnt.score(z,np.array([True,False,False,False]))
        assert not cnt.local[0] and cnt.local[1]
        cnt.score(z,update=False)
        assert sum(cnt.global_counts.values())==sum(old.values())+4
        modified=bank.copy()
        modified[:,38]=0.
        modified[:,90:141]+=10.
        np.testing.assert_array_equal(x,encode(modified))
        plus=bank[:1].copy()
        minus=bank[:1].copy()
        plus[0,27:29]=[np.sin(np.pi-1e-6),np.cos(np.pi-1e-6)]
        minus[0,27:29]=[np.sin(-np.pi+1e-6),np.cos(-np.pi+1e-6)]
        assert cells(encode(plus))==cells(encode(minus))
        rnd=RND()
        target={k:v.clone() for k,v in rnd.target.state_dict().items()}
        predictor={k:v.clone() for k,v in rnd.predictor.state_dict().items()}
        _,before=rnd.score(x)
        rnd.fit(np.tile(x[:1],(256,1)),epochs=160)
        score,after=rnd.score(x)
        assert after[0]<before[0] and after[0]<max(after[1:])
        assert all(torch.equal(v,rnd.target.state_dict()[k]) for k,v in target.items())
        assert any(not torch.equal(v,rnd.predictor.state_dict()[k]) for k,v in predictor.items())
        restored=RND()
        restored.restore(rnd.snapshot())
        np.testing.assert_array_equal(restored.score(x)[0],score)
        np.testing.assert_array_equal(rnd.score(encode(modified))[0],score)
        eps=np.random.default_rng(28).normal(0,.001,bank.shape).astype(np.float32)
        jitter=encode(bank+eps)
        terminal=gate(np.ones(4),bank,[True,False,False,False],[False,True,False,False])
        np.testing.assert_array_equal(terminal,[0,0,1,1])
        test=gae(np.ones((2,2,1),np.float32),np.zeros((2,2,1),np.float32),
                 np.array([[[0.],[2.]],[[0.],[0.]]],dtype=np.float32),
                 np.ones((2,2),bool),.995)[0]
        np.testing.assert_allclose(test[0,:,0],[1,2.99],atol=2e-7)
        return save('novelty_validation.json',dict(count_first=initial.tolist(),count_second=second.tolist(),
             permutation_equivariance=True,terminal_lane_reset=True,count_evaluation_readonly=True,
             time_c2_invariance=True,angle_periodic_bin=True,count_jitter_changes=sum(a!=b for a,b in zip(cells(x),cells(jitter))),
             rnd_small_jitter_max=float(abs(rnd.score(jitter)[0]-score).max()),rnd_target_frozen=True,
             rnd_error_before=before.tolist(),rnd_error_after=after.tolist(),rnd_restore_exact=True,
             terminal_and_sensor_gate=True,terminal_and_truncation_GAE=True,
             finite=bool(np.isfinite(after).all() and np.isfinite(score).all())))
    finally:
        e.close()


def archive_sequences():
    # V27 baseline is read for diagnostic trajectories only. RND is never
    # fitted to these data. A terminal observation replaces the auto-reset.
    root=HERE.parent/'reward_redesign_v27'/'results'/'cpu'/'E0'
    with np.load(root/'rollout_4096.npz') as f:
        seq=f['next_obs'].copy()
        done=f['done']
        seq[done]=f['terminal_observation'][done]
        specs={}
        for t,lane in np.argwhere(done):
            reason=str(f['reason'][t,lane])
            starts=np.flatnonzero(f['episode_starts'][:t+1,lane])
            start=int(starts[-1]) if len(starts) else 0
            elapsed=t-start+1
            if reason=='body_collision':
                reason='early_collision' if elapsed<24 else 'late_collision'
            if reason not in specs:
                specs[reason]=(seq[start:t+1,lane],f['raw_reward'][start:t+1,lane],
                               f['safety'][start:t+1,lane],f['held'][start:t+1,lane])
        ever_near=np.where(f['distance'].min(axis=0)<.3)[0]
        if len(ever_near):
            lane=int(ever_near[0]); t=int(np.argmin(f['distance'][:,lane]))
            starts=np.flatnonzero(f['episode_starts'][:t+1,lane])
            start=int(starts[-1]) if len(starts) else 0
            if not np.any(f['safety'][start:t+1,lane]):
                specs['safe_approach']=(seq[start:t+1,lane],f['raw_reward'][start:t+1,lane],
                                        f['safety'][start:t+1,lane],f['held'][start:t+1,lane])
    if 'safe_approach' not in specs:
        # Replay archive is a diagnostic source. Exclude the violating step
        # and require an actual approach in the recorded safe prefix.
        source=v25.ROOT/'raw'/'v23_replay.json'
        for episode in v25.read(source):
            trace=episode['trace']
            first=next((i for i,row in enumerate(trace) if row['safety_cost']),len(trace))
            path=trace[:first]
            if len(path)>1 and path[0]['ee_distance_m']>.3 and min(x['ee_distance_m'] for x in path)<=.3:
                rows=path[:-1]
                specs['safe_approach']=(np.asarray([x['obs25'][:147] for x in path[1:]],np.float32),
                    np.asarray([x['reward'] for x in rows]),np.zeros(len(rows)),
                    np.asarray([x['sensor_grasp'] for x in rows]))
                break
    return specs


def scripted():
    _,cfg,r,s,_=v25.load()
    e=environment('V25-A',cfg,r,s,5,'cpu',Settings(mode='F0'),False,'numba')
    names=['stop','straight_command','turn_repetition','arm_oscillation','departing_candidate']
    records=[[] for _ in names]
    try:
        e.seed(280)
        e.reset()
        initial=(2*(e.u-e.lower)/(e.upper-e.lower)-1).cpu().numpy()
        live=np.ones(5,bool)
        for step in range(50):
            act=np.column_stack((np.full(5,-1.),np.zeros(5),initial))
            act[1,0]=-.35
            act[2,1]=.7*(-1)**(step//8)
            act[3,2]=np.clip(initial[3,0]+.45*(-1)**(step//12),-1,1)
            act[4,0]=.25
            act[4,1]=.55
            obs,rew,done,info=e.step(act)
            for lane in np.flatnonzero(live):
                x=info[lane]
                obs_row=x['terminal_observation'] if done[lane] else obs[lane]
                records[lane].append((obs_row.copy(),rew[lane],x['safety_cost'],x['sensor_grasp'],x['ee_distance_m']))
            live &= ~done
        return {name:(np.stack([x[0] for x in seq]),*[np.array([x[i] for x in seq]) for i in range(1,4)])
                for name,seq in zip(names,records)}
    finally:
        e.close()


def hacking():
    trajectories=archive_sequences()
    trajectories.update(scripted())
    held=held_fixture()
    if held is not None:
        trajectories['diagnostic_held_turn']=held
    indiv=HERE.parent/'reward_redesign_v26'/'results'/'c2_backend'/'additional_event_regression.json'
    data=json.loads(indiv.read_text())['results']
    for key in ('normal_entry_or_moving_grasp','success'):
        trace=data.get(key,{}).get('traces',{}).get('reference',[])
        if trace and any(x['entry'] or x['success'] for x in trace):
            trajectories[f'artificial_{key}']=(np.asarray([x['observation'] for x in trace],np.float32),
                np.asarray([sum(x['reward'].values()) for x in trace]),np.zeros(len(trace)),
                np.asarray([x['held'] for x in trace]))
    rows=[]
    for name,(obs,reward,unsafe,held) in trajectories.items():
        z=encode(obs)
        disc=.995**np.arange(len(z))
        for kind in ('B','C'):
            variants={'combined':Counts(1,scope='combined'),'global':Counts(1,scope='global'),
                      'episode':Counts(1,scope='episode')} if kind=='B' else {'rnd':RND()}
            for scope,method in variants.items():
                if kind=='B':
                    bonus=np.array([method.score(sample[None])[0] for sample in z])
                else:
                    bonus=method.score(z)[0]
                for safety_mode in ('none','terminal','lidar'):
                    for phase in ('all','pregrasp','decay'):
                        shaped=gate(bonus,obs,unsafe>0,np.maximum.accumulate(held),safe_mode=safety_mode,
                                    pregrasp=phase!='all',decay=.995**np.arange(len(z)) if phase=='decay' else 1)
                        rows.append(dict(trajectory=name,method=kind,scope=scope,safety=safety_mode,phase=phase,
                            steps=len(z),violation_steps=int((unsafe>0).sum()),external=float(reward.sum()),
                            intrinsic=float(shaped.sum()),discounted_external=float(disc@reward),
                            discounted_intrinsic=float(disc@shaped)))
    return csv_save('reward_hacking_diagnostics.csv',rows)


def checkpoint_audit():
    import hashlib
    from update28 import IntrinsicPPO
    v25.load()
    results={}
    for kind in CONDITIONS:
        folder=OUT/'cpu_matched'/kind
        cls=StablePPO if kind=='A' else IntrinsicPPO
        model=cls.load(folder/'checkpoint_4096.zip',device='cpu')
        with np.load(folder/'rollout_4096.npz') as data:
            sample=data['novelty_x'][0]
            raw=data['actions'].reshape(-1,5)[::4]
            obs=data['observations'].reshape(-1,147)[::4]
            old=data['log_probs'].reshape(-1)[::4]
            finite=all(np.isfinite(data[key]).all() for key in ('advantages','observations','intrinsic_reward','actor_advantage'))
        initial=cls.load(folder/'checkpoint_0.zip',device='cpu')
        with torch.no_grad():
            log=initial.policy.evaluate_actions(torch.as_tensor(obs),torch.as_tensor(raw))[1].numpy()
        error=float(abs(log-old).max())
        assert finite and error<5e-5
        answer=dict(fp32_finite=finite,old_log_probability_max_abs=error,
                    initial_ratio_max_abs=float(abs(np.exp(log-old)-1).max()),transitions=model.num_timesteps,
                    state_restore=True)
        if kind!='A':
            path=folder/'novelty_4096.pt'
            state=torch.load(path,weights_only=False,map_location='cpu')
            if kind=='B':
                first,second=Counts(64),Counts(64)
                first.global_counts=state['global_counts'].copy()
                first.local=[x.copy() for x in state['local']]
                second.global_counts=state['global_counts'].copy()
                second.local=[x.copy() for x in state['local']]
                assert np.array_equal(first.score(sample,update=False),second.score(sample,update=False))
                assert first.global_counts==state['global_counts'] and first.local==state['local']
                answer['cells_saved']=len(first.global_counts)
                answer['visits_saved']=sum(first.global_counts.values())
            else:
                first,second=RND(),RND()
                first.restore(state);second.restore(state)
                scores=first.score(sample)
                assert np.array_equal(scores[0],second.score(sample)[0])
                assert first.second==state['second']
                assert all(torch.equal(v,first.target.state_dict()[k]) for k,v in state['target'].items())
                answer['predictor_adam_steps']=int(next(iter(first.optimizer.state.values()))['step'])
            answer['read_only_novelty_check']=True
            answer['checkpoint_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        results[kind]=answer
    legacy_count=v25.read(OUT/'legacy_regression.json')['passed'] if (OUT/'legacy_regression.json').exists() else None
    return save('regression_results.json',dict(legacy_tests=legacy_count,novelty=v25.read(OUT/'novelty_validation.json'),
                checkpoint=results))


def coverage(x,dist,entry=None):
    from collections import Counter
    keys=cells(x)
    counts=Counter(keys)
    rates=np.asarray(list(counts.values()),float)/len(keys)
    return dict(steps=len(keys),occupied=len(counts),entropy=float(-(rates*np.log(rates)).sum()),
        singletons=sum(v==1 for v in counts.values()),
        count_median=float(np.median(list(counts.values()))),
        count_max=max(counts.values()),near30=len({k for k,d in zip(keys,dist) if d<=.3}),
        near15=len({k for k,d in zip(keys,dist) if d<=.15}),
        near10=len({k for k,d in zip(keys,dist) if d<=.1}),
        near30_heading_bins=len({(k[-4],k[-3]) for k,d in zip(keys,dist) if d<=.3}),
        entry_states=len({k for k,b in zip(keys,entry) if b}) if entry is not None else None)


def post_coverage(kind,tag="cpu_matched"):
    from update28 import IntrinsicPPO
    from diagnostics26 import aggregate
    _,cfg,r,s,_=v25.load()
    folder=OUT/tag/kind
    cls=StablePPO if kind=='A' else IntrinsicPPO
    model=cls.load(folder/'checkpoint_4096.zip',device='cpu')
    detailed=v25.evaluate(model,'V25-A',list(range(88200,88220)),True,cfg,r,s,'cpu',detailed=True)
    observe=[];distance=[];entries=[]
    for episode in detailed:
        trace=episode.pop('trace')
        for t,j in enumerate(trace):
            observe.append(j['obs25'])
            distance.append(trace[max(0,t-1)]['ee_distance_m'])
            entries.append(j['current_entry'] and not j['safety_cost'])
        episode['steps']=len(trace)
    union=coverage(encode(observe),np.asarray(distance),entries)
    aggregate_row=aggregate(detailed)
    bins={}
    for d in ('0.3','0.15','0.1'):
        bins[d]=aggregate_row['safe_windows'][d]
    return save(f'{tag}/{kind}/post_coverage.json',dict(method=kind,coverage=union,metrics=aggregate_row,episodes=detailed,
              seeds=list(range(88200,88220)),scope='Post-update stochastic evaluation; predictor and Count are not used.'))


def collect_tables():
    states=[];stats=[];gradients=[];performance={}
    for kind in CONDITIONS:
        root=OUT/'cpu_matched'/kind
        if not (root/'summary_4096.json').exists():
            continue
        with np.load(root/'rollout_4096.npz') as d:
            x=d['novelty_x'].reshape(-1,d['novelty_x'].shape[-1])
            dist=d['distance'].reshape(-1)
            intr=d['intrinsic_reward'].reshape(-1)
            external=d['raw_reward'].reshape(-1)
            corr=float(np.corrcoef(intr,external)[0,1]) if intr.std()>0 and external.std()>0 else None
            masks={'all':np.ones_like(dist,bool),'near_30cm':dist<=.3,'far_over_30cm':dist>.3}
            states.append(dict(method=kind,stage='training_before_first_update',
                **coverage(x,dist,d['entry'].ravel() & ~(d['safety'].ravel()>0))))
            for band,mask in masks.items():
                values=intr[mask]
                stats.append(dict(method=kind,band=band,n=int(mask.sum()),
                    mean=float(values.mean()) if len(values) else None,
                    std=float(values.std()) if len(values) else None,
                    max=float(values.max()) if len(values) else None,external_corr=corr if band=='all' else None))
            if 'exploration_gradient' in d:
                series=d['exploration_gradient']
                for column,metric in enumerate(('intrinsic_norm','cos_approach','cos_safety_time','post_projection_norm',
                                                 'intrinsic_norm_over_final_norm','external_post_norm')):
                    gradients.append(dict(method=kind,metric=metric,n=len(series),mean=float(series[:,column].mean()),
                                          median=float(np.median(series[:,column])),maximum=float(series[:,column].max())))
        post=root/'post_coverage.json'
        if post.exists():
            item=v25.read(post)
            states.append(dict(method=kind,stage='stochastic_after_first_update',**item['coverage']))
        summary=v25.read(root/'summary_4096.json')
        performance[kind]=summary['performance']
    csv_save('state_coverage.csv',states)
    csv_save('intrinsic_reward_statistics.csv',stats)
    csv_save('gradient_conflict.csv',gradients or [dict(status='pending')])
    save('performance_benchmark.json',dict(cpu_threads=torch.get_num_threads(),c2='numba',measurements=performance,
                caveat='Rollouts timed in this workspace with concurrent CPU runs; evaluation excluded.'))
    return states


def fairness():
    reference=OUT/'cpu_matched/A/rollout_4096.npz'
    report={}
    with np.load(reference) as base:
        for kind in 'BC':
            path=OUT/'cpu_matched'/kind/'rollout_4096.npz'
            with np.load(path) as new:
                errors={key:float(np.abs(base[key]-new[key]).max()) for key in
                        ('observations','actions','raw_reward','head_rewards','head_values','buffer_rewards')}
                same=all(x==0 for x in errors.values()) and np.array_equal(base['done'],new['done'])
                if not same:
                    first=np.argwhere(np.any(base['actions']!=new['actions'],axis=-1))
                    report[kind]=dict(maximum=errors,exact=False,first_action=first[0].tolist() if len(first) else None)
                else:
                    report[kind]=dict(maximum=errors,exact=True)
    data=save('first_rollout_fairness.json',report)
    assert all(x['exact'] for x in report.values()),report
    return data


def sensitivity():
    from algorithm23 import projection
    rows=[]
    for kind in 'BC':
        with np.load(OUT/'cpu_matched'/kind/'rollout_4096.npz') as data:
            norms=data['projection_before']
            cos=data['projection_before_cosine']
            adv=data['exploration_advantage']
            std=float(adv.std())
            var=[float(np.std(np.clip((adv*m-(adv*m).mean())/max(float((adv*m).std()),.1),-5,5)))
                 for m in (.1,1,10)]
        matrices=[]
        for n,c in zip(norms,cos):
            gram=c*n[:,None]*n[None,:]
            eig,U=np.linalg.eigh((gram+gram.T)/2)
            matrices.append((U*np.sqrt(np.maximum(eig,0))[None,:]).astype(np.float32))
        for alpha in (.05,.10,.25,.50):
            shares=[]
            for i,g in enumerate(matrices):
                a=torch.as_tensor(g.copy())
                a[4]*=alpha/.1
                epoch,batch=divmod(i,64)
                projected,_=projection(a,'pcgrad',seed=42+epoch*10000+batch*64,
                                       strength=v25.SETTINGS['surgery']['strength'])
                shares.append(float(projected[4].norm()/projected.sum(0).norm().clamp_min(1e-12)))
            rows.append(dict(method=kind,alpha=alpha,mean_ratio=float(np.mean(shares)),
                             p95_ratio=float(np.quantile(shares,.95)),maximum_ratio=max(shares),
                             raw_adv_std=std,normalized_std_if_scaled_0p1=var[0],
                             normalized_std_if_scaled_1=var[1],normalized_std_if_scaled_10=var[2]))
    return csv_save('mixing_sensitivity.csv',rows)


def held_fixture():
    _,cfg,r,s,_=v25.load()
    env=environment('V25-A',cfg,r,s,1,'cpu',Settings(mode='F0'),False,'numba')
    try:
        env.seed(4242)
        env.reset()
        _,_,_,ee,yaw,_=env.state()
        command=np.zeros((1,5),np.float32)
        command[:,2:]=(2*(env.u-env.lower)/(env.upper-env.lower)-1).cpu().numpy()
        env.velocity[0,0]=max(.3,cfg.minimum_grasp_speed+.05)
        relative=env.geometry.tensor([[cfg.finger_length/2+.5*cfg.object_size[0]+.003,0.]])
        env.object_xy[:]=ee+env.geometry.rotate(relative,yaw)
        env.object_yaw[:]=yaw
        for _ in range(12):
            _,_,done,info=env.step(command)
            if done[0]:
                return None
            if info[0]['sensor_grasp']:
                break
        else:
            return None
        command[0,:2]=[-.45,.6]
        rows=[]
        for _ in range(15):
            observation,reward,done,info=env.step(command)
            x=info[0]
            rows.append((observation[0],reward[0],x['safety_cost'],x['sensor_grasp']))
            if done[0]:
                break
        return np.stack([x[0] for x in rows]),*[np.asarray([x[k] for x in rows]) for k in (1,2,3)]
    finally:
        env.close()


def feature_coverage_sensitivity():
    rows=[]
    p=OUT/'cpu_matched/A/rollout_4096.npz'
    with np.load(p) as data:
        observations=data['next_obs'].copy()
        done=data['done']
        observations[done]=data['terminal_observation'][done]
        observations=observations.reshape(-1,147)
    for mode in FEATURES:
        x=encode(observations,mode)
        for scale in (.5,1.,2.):
            counts=Counter(cells(x,mode,scale))
            f=np.asarray(list(counts.values()),float)/len(x)
            rows.append(dict(features=mode,width_factor=scale,steps=len(x),occupied=len(counts),
                             singleton_cells=sum(v==1 for v in counts.values()),entropy=float(-(f*np.log(f)).sum())))
    return csv_save('feature_coverage_sensitivity.csv',rows)


def baseline_exact():
    old=HERE.parent/'reward_redesign_v27'/'results'/'cpu'/'E0'/'rollout_4096.npz'
    new=OUT/'cpu_matched'/'A'/'rollout_4096.npz'
    with np.load(old) as a,np.load(new) as b:
        tests={k:bool(np.array_equal(a[k],b[k])) for k in
               ('observations','actions','head_rewards','raw_reward','done','log_probs')}
    assert all(tests.values()),tests
    return save('baseline_exact.json',dict(v27_E0=tests))
