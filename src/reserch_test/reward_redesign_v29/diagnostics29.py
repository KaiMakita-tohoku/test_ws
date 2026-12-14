"""CPU diagnostics. Scripted trajectories never enter the training buffer."""
import csv
from collections import Counter
from itertools import product
from time import perf_counter

import numpy as np
import torch

from adapter29 import compensation, request
from runner29 import MODES, OUT, SCALE, aggregate, build, get_flag, metrics, save


def table(name, rows):
    with (OUT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def start(env, seeds):
    env.reset()
    env._reset_indices(list(range(len(seeds))), list(seeds))
    return env.observation().cpu().numpy()


def wrapped(x):
    return torch.atan2(x.sin(), x.cos())


def kinematics():
    from runner29 import v25
    v25.load()
    from single_pickplace.action_space import jacobian
    _, env, cfg = build('A', 8)
    try:
        start(env, range(92000, 92008))
        g = env.geometry
        tool, yaw, _ = g.fk(env.q)
        j, dependent, valid = jacobian(g, env.q)
        assert bool(valid.all())
        h = 2e-5
        columns, elbow_errors, height_errors = [], [], []
        for col in range(3):
            delta = torch.zeros_like(env.u)
            delta[:, col] = h
            kin = env.references[0].arm.kin
            qa, qb = (g.tensor(np.stack([kin.full(x) for x in (env.u + sign*delta).numpy()])) for sign in (1,-1))
            a, aa, _ = g.fk(qa)
            b, bb, _ = g.fk(qb)
            columns.append(torch.column_stack(((a[:, :2] - b[:, :2])/(2*h), wrapped(aa-bb)/(2*h))))
            elbow_errors.append(float((((qa-qb)/(2*h))[:,2]-dependent[:,col]).abs().max()))
            height_errors.append(float((a[:,2]-b[:,2]).abs().max()/(2*h)))
        jac = float((torch.stack(columns, -1)-j).abs().max())
        assert jac < 1e-5
        assert max(elbow_errors + height_errors) < 1e-5
        pose = env.pose.clone()
        pose[:, 2] = g.tensor([0., .3, -1.7, 3.14159, -3.14159, 2., -.7, 0.])
        vel = g.tensor([[0,0],[.4,0],[0,.8],[.4,.8],[.4,-.8],[.6,0],[.2,.1],[.1,1e-10]])
        dp = g.predict(pose, vel, 1e-6)
        def world(p):
            return g.rotate(tool[:, :2],p[:,2])+p[:, :2]
        numeric = torch.column_stack((g.rotate((world(dp)-world(pose))/1e-6,-pose[:,2]),wrapped(dp[:,2]-pose[:,2])/1e-6))
        analytical = compensation(g, tool, vel)
        np.testing.assert_allclose(numeric,analytical,atol=2e-6,rtol=0)
        u = g.tensor([[.1,-.08,.3]]).expand(8,-1)
        axes_world = torch.column_stack((g.rotate(u[:,:2],pose[:,2]),u[:,2]))
        c = request(g,'C',tool,axes_world,pose[:,2],vel)
        d = request(g,'D',tool,u,pose[:,2],vel)
        b = request(g,'B',tool,u,pose[:,2],vel*0)
        np.testing.assert_allclose(c,d,atol=1e-12,rtol=0)
        np.testing.assert_allclose(b,request(g,'D',tool,u,pose[:,2],vel*0),atol=1e-12,rtol=0)
        rotated = pose.clone()
        rotated[:,:2] = g.rotate(pose[:,:2],g.tensor(.73))
        rotated[:,2] += .73
        dp_rot = g.predict(rotated,vel,1e-6)
        np.testing.assert_allclose(world(dp_rot)-world(rotated),g.rotate(world(dp)-world(pose),g.tensor(.73)),atol=1e-11,rtol=0)
        rows = [dict(lane=i,base_yaw=float(pose[i,2]),v=float(vel[i,0]),omega=float(vel[i,1]),
                     comp_x=float(analytical[i,0]),comp_y=float(analytical[i,1]),comp_yaw=float(analytical[i,2]),
                     max_abs_error=float((numeric[i]-analytical[i]).abs().max())) for i in range(len(pose))]
        table('base_motion_compensation.csv',rows)
        save('command_scaling.json',dict(ee_scale=list(SCALE),legacy_ee_scale=[.38,.38,1.15],
             max_speed=cfg.max_speed,max_yaw_rate=cfg.max_yaw_rate,joint_rate=cfg.joint_speed,
             control_period_s=cfg.dt,observation_size=147,
             nominal_axis_support_m_per_s_and_rad_per_s=(j.abs().sum(-1)*cfg.joint_speed).tolist(),
             support_limit='Box estimate before dependent-joint, position, acceleration and C2 constraints'))
        return save('kinematic_validation.json',dict(passed=True,scenes=8,jacobian_max_error=jac,
                     dependent_max_error=max(elbow_errors),height_derivative_max=max(height_errors),
                     compensation_max_error=float((numeric-analytical).abs().max()),axle=g.axle.tolist(),
                     stopped_equivalence=True,rotated_scene_kinematic_equivariance=True))
    finally:
        env.close()


def fixed_actions(mode, env, cfg, world, v, yaw_rate):
    g = env.geometry
    command = np.column_stack((2*np.asarray(v)/cfg.max_speed-1,np.asarray(yaw_rate)/cfg.max_yaw_rate,
                              np.zeros((env.n,3))))
    if mode=='A':
        command[:,2:] = (2*(env.u-env.lower)/(env.upper-env.lower)-1).cpu().numpy()
    else:
        native = world.clone()
        if mode in ('B','D'):
            native[:,:2]=g.rotate(world[:,:2],-env.pose[:,2])
        command[:,2:]=(native/g.tensor(SCALE)).cpu().numpy()
    return command.astype(np.float32)


def tracking():
    scenarios = tuple(product(('zero','constant','same','reverse','turn_hold','acceleration','sine','reversal','random'),(0.,.2,.4,.6)))
    rows, traces, details = [], [], []
    for mode,pred in [('A','next'),('B','next'),('C','next'),('C','current'),('D','next')]:
        _,env,cfg=build(mode,len(scenarios),prediction=pred)
        g=env.geometry
        try:
            start(env, [92017]*len(scenarios))
            env.velocity[:,0]=g.tensor([v for _,v in scenarios])
            reference_yaw=env.pose[:,2].clone()
            live=np.ones(len(scenarios),bool)
            rng=np.random.default_rng(11)
            for tick in range(10):
                world=g.tensor([[dict(zero=0,constant=.12,same=.18,reverse=-.15,turn_hold=0,
                                      acceleration=.05,sine=.17*np.sin(tick*cfg.dt*2*np.pi),
                                      reversal=.17 if tick<5 else -.17,random=rng.uniform(-.2,.2))[sc],0.,0.] for sc,_ in scenarios])
                world[:,:2]=g.rotate(world[:,:2],reference_yaw)
                drive=[(.6 if tick<5 else 0.) if s=='acceleration' else v for s,v in scenarios]
                turn=[.42 if s=='turn_hold' else (.6 if tick<5 else -.6) if s=='acceleration' else 0. for s,_ in scenarios]
                cmd=fixed_actions(mode,env,cfg,world,drive,turn)
                _,_,_,pos,yaw,_=env.state()
                _,_,done,info=env.step(cmd)
                for i in np.flatnonzero(live):
                    s,v=scenarios[i]
                    r=info[i]
                    if 'ee29' in r:
                        actual=np.array(r['ee29']['actual_world'])
                    else:
                        dt=r['duration_s']-tick*cfg.dt
                        dyaw=g.tensor(r['ee_yaw'])-yaw[i] if 'ee_yaw' in r else wrapped(env.state()[4][i]-yaw[i])
                        actual=np.r_[(env.state()[3][i]-pos[i]).tolist(),float(dyaw)]/max(dt,1e-8)
                        if done[i]:
                            continue
                    if 'ee29' in r:
                        adapter=r['action_adapter']
                        ref=r['reference_diagnostics']
                        details.append(dict(prediction=pred, scenario=s, base_speed=v, tick=tick,
                                            **r['ee29'],
                                            ik={key:adapter.get(key) for key in ('planned','predicted','full_command','solver_converged',
                                                'constraint_margin','brake_margin','actual_ee','speed_saturated','limit_saturated')},
                                            c2={key:ref.get(key) for key in ('velocity_before_certificate','velocity_after_certificate',
                                                'reference_fallback','projection_rejections','continuing_safe_plan')}))
                    traces.append(dict(mode=mode,prediction=pred,scenario=s,v=v,tick=tick,
                                  planar_error=float(np.linalg.norm(actual[:2]-world[i,:2].numpy())),
                                  yaw_error=float(abs(actual[2]-world[i,2].item())),
                                  fallback=fallback(r),saturated=saturated(r),
                                  desired_x=float(world[i,0]),actual_x=float(actual[0]),
                                  desired_y=float(world[i,1]),actual_y=float(actual[1]),
                                  reason=r['reason'],clipped=bool((abs(cmd[i])>1).any())))
                live &= ~done
        finally:
            env.close()
    for mode,pred,s,v in sorted({(r['mode'],r['prediction'],r['scenario'],r['v']) for r in traces}):
        group=[r for r in traces if (r['mode'],r['prediction'],r['scenario'],r['v'])==(mode,pred,s,v)]
        errors=[r['planar_error'] for r in group]
        lag=None
        if s in ('sine','random','reversal') and len(group)>6:
            axis=np.argmax([np.std([r[f'desired_{a}'] for r in group]) for a in 'xy'])
            a='xy'[axis]
            target=np.array([r[f'desired_{a}'] for r in group])
            actual=np.array([r[f'actual_{a}'] for r in group])
            lag=int(np.argmin([np.mean((actual[k:]-target[:len(target)-k])**2) for k in range(4)]))*cfg.dt
        rows.append(dict(mode=mode,prediction=pred,scenario=s,base_speed=v,samples=len(group),
                         planar_rmse=float(np.sqrt(np.mean(np.square(errors)))),max_error=max(errors),
                         yaw_rmse=float(np.sqrt(np.mean(np.square([r['yaw_error'] for r in group])))),
                         fallback=np.mean([r['fallback'] for r in group]),saturation=np.mean([r['saturated'] for r in group]),
                         clipping=np.mean([r['clipped'] for r in group]),lag_s=lag))
    table('ee_tracking_comparison.csv',rows)
    table('ee_tracking_traces.csv',traces)
    save('qp_step_diagnostics.json',details)


def fallback(row):
    ref=row['reference_diagnostics']
    return bool(ref.get('reference_fallback',ref.get('continuing_safe_plan',False)))


def saturated(row):
    return get_flag(row,'speed_saturated') or get_flag(row,'limit_saturated')


def explore(mode,seeds,seconds,checkpoint=None,stochastic=True,device='cpu'):
    model,env,cfg=build(mode,len(seeds),device)
    if checkpoint is not None:
        from runner23 import StablePPO
        model=StablePPO.load(checkpoint,env=env,device=device)
        if model.action_mode_v29!=mode:
            env.close()
            raise ValueError('Checkpoint action mode differs from the environment')
    obs=start(env,seeds)
    torch.manual_seed(seeds[0]+100000)
    traces=[[] for _ in seeds]
    live=np.ones(len(seeds),bool)
    started=perf_counter()
    try:
        for tick in range(round(seconds/cfg.dt)):
            with torch.no_grad():
                if stochastic and tick%4==0:
                    model.policy.reset_noise(len(seeds))
                normal=model.policy.get_distribution(model.policy.obs_to_tensor(obs)[0])
                actions=normal.get_actions(deterministic=not stochastic).cpu().numpy()
            obs,reward,done,infos=env.step(actions)
            for i in np.flatnonzero(live):
                row={k:v for k,v in infos[i].items() if k!='terminal_observation'}
                row.update(done24=bool(done[i]),base_pose=env.pose[i].tolist(),
                           action_vector=actions[i].clip(-1,1).tolist(),reward=float(reward[i]))
                traces[i].append(row)
            live &= ~done
            if not live.any():
                break
        episodes=[metrics(trace,cfg,seed) for trace,seed in zip(traces,seeds)]
        summary=aggregate(episodes)
        rows=[r for trace in traces for r in trace]
        n=len(rows)
        errors=[r['ee29']['error'] for r in rows if 'ee29' in r]
        summary.update(vehicle_collisions=sum(any(r['collision_parts'] for r in trace) for trace in traces),
                       ir_episodes=sum(r['ir'] for r in episodes),
                       fallback_count=sum(fallback(r) for r in rows),
                       saturation_count=sum(saturated(r) for r in rows),
                       reason_counts=dict(Counter(reason for r in rows for reason in
                           r['reference_diagnostics'].get('projection_rejections',[]))),
                       native_planar_rmse=float(np.sqrt(np.mean(np.sum(np.square(np.array(errors)[:,:2]),axis=1)))) if errors else None,
                       safe_half_per_1000=1000*summary['safe_windows']['0.3']['windows']['0.5'].get('safe',0)/n,
                       entry_per_1000=1000*summary['entry']/n,grasp_per_1000=1000*summary['grasp']/n)
        return dict(summary=summary,episodes=episodes,wall_seconds=perf_counter()-started)
    finally:
        env.close()


def exploration(stage,modes=MODES):
    horizon,seeds=(5,list(range(93000,93020))) if stage=='pilot' else (45,list(range(94000,94040)))
    for mode in modes:
        print(stage,mode,flush=True)
        save(f'exploration_{stage}_{mode}.json',explore(mode,seeds,horizon))


def trajectory(mode, fixture, recovered=None):
    from runner29 import v25
    from single_pickplace.workflow import action_controller
    _,env,cfg=build(mode,1)
    g=env.geometry
    seed=4242 if fixture else 90016
    try:
        obs=start(env,[seed])
        if fixture:
            heading=env.pose[:,2]+g.heading
            env.pose[:,:2]=env.goal-.48*torch.column_stack((heading.cos(),heading.sin()))
            env.velocity[0,0]=max(.30,cfg.minimum_grasp_speed+.05)
            _,_,_,ee,yaw,_=env.state()
            offset=cfg.finger_length/2+.5*cfg.object_size[0]+.003
            env.object_xy[:]=ee+g.rotate(g.tensor([[offset,0.]]),yaw)
            env.object_yaw[:]=yaw
        else:
            witness=next(w for w in v25.load()[-1]['witnesses'] if w['seed']==seed)
            legacy=action_controller('goal',witness)
        rows=[]
        for tick in range(100 if not fixture else 24):
            tool,local_yaw,_,ee,heading,_=env.state()
            before_pose=env.pose[0].clone()
            before_q=env.q[0].clone()
            before_object=env.object_xy[0].clone()
            before_velocity=env.velocity.clone()
            goal=env.goal.tolist()
            if recovered is not None:
                if tick==len(recovered):
                    break
                snapshot=recovered[tick]
                command=np.array([snapshot['action']],np.float32)
                command[:,2:]=snapshot['inverse'][mode]
            elif fixture:
                drive=.30
                carried=compensation(g,tool,g.tensor([[drive,0.]]))
                wanted=torch.column_stack((g.rotate(carried[:,:2],env.pose[:,2]),carried[:,2]))
                command=fixed_actions(mode,env,cfg,wanted if mode in ('C','D') else wanted*0,[drive],[0])
            else:
                command=np.asarray([legacy(obs,tick,env)],np.float32)
            # Keep the terminal lane's state available for diagnostics.
            env.auto_reset=False
            obs,_,done,info=env.step(command)
            r=info[0]
            new_tool,new_local_yaw,_,new_ee,new_yaw,_=env.state()
            dt=max(float(r['step_elapsed']),1e-10)
            world=torch.column_stack(((new_ee-ee)/dt,wrapped(new_yaw-heading)/dt))
            local=torch.column_stack(((new_tool[:,:2]-tool[:,:2])/dt,wrapped(new_local_yaw-local_yaw)/dt))
            d=torch.column_stack((g.rotate(world[:,:2],-before_pose[2]),world[:,2]))
            inverse=dict(A=command[0,2:].tolist(),B=(local/g.tensor(SCALE))[0].tolist(),
                         C=(world/g.tensor(SCALE))[0].tolist(),D=(d/g.tensor(SCALE))[0].tolist())
            rows.append(dict(time=r['duration_s'],speed=r['base_speed'],ee_distance=r['ee_distance_m'],
                             entry=bool(r['current_entry'] and not r['safety_cost']),ir=r['ir_break_detected'],
                             grasp=bool(r['sensor_grasp_this_step'] and not r['safety_cost']),
                             held=r['sensor_grasp'],success=r['success'],reason=r['reason'],fallback=fallback(r),
                             saturated=saturated(r),safety=float(r['safety_cost']),parts=r['collision_parts'],
                             pose=env.pose[0].tolist(),before_pose=before_pose.tolist(),
                             q=env.q[0].tolist(),before_q=before_q.tolist(),ee=new_ee[0].tolist(),
                             object=env.object_xy[0].tolist(),before_object=before_object.tolist(),
                             goal=goal,world=world[0].tolist(),regions=r.get('action_adapter',{}),
                             before_velocity=before_velocity[0].tolist(),action=command[0].tolist(),inverse=inverse))
            if done[0]:
                break
        return rows
    finally:
        env.close()


def dynamic():
    from runner29 import v25
    v25.load()
    normal=trajectory('A',False)
    fixture={m:trajectory(m,True) for m in MODES}
    reconstruction={m:trajectory(m,False,normal) for m in MODES}
    table_rows=[]
    for mode,rows in reconstruction.items():
        n=len(rows)
        ref=normal[:n]
        clipped=np.array([x['inverse'][mode] for x in ref])
        table_rows.append(dict(mode=mode,steps=n,reference_steps=len(normal),
            retrospective_out_of_range=float(np.mean((abs(clipped)>1).any(1))),
            ee_velocity_rmse=float(np.sqrt(np.mean(np.sum((np.array([x['world'][:2] for x in rows])-
                                                           np.array([x['world'][:2] for x in ref]))**2,axis=1)))),
            joint_rmse=float(np.sqrt(np.mean((np.array([x['q'] for x in rows])-np.array([x['q'] for x in ref]))**2))),
            mean_speed=float(np.mean([x['speed'] for x in rows])),fallback=float(np.mean([x['fallback'] for x in rows])),
            entry=any(x['entry'] for x in rows),grasp=any(x['grasp'] for x in rows),success=any(x['success'] for x in rows),
            last_reason=rows[-1]['reason']))
    table('action_reconstruction.csv',table_rows)
    save('dynamic_traces.json',dict(normal_A=normal,artificial_fixture=fixture,reconstruction=reconstruction))
    def summary(rows):
        first=next((i for i,x in enumerate(rows) if x['grasp']),len(rows))
        p=np.array([x['pose'][:2] for x in rows[first:]])
        return dict(n=len(rows),positive_speed_approach=any(x['ee_distance']<=.3 and x['speed']>0 and not x['safety'] for x in rows),
                    entry=any(x['entry'] for x in rows),grasp=any(x['grasp'] for x in rows),
                    moved_while_holding_m=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()) if len(p)>1 else 0.,
                    success=any(x['success'] for x in rows),reason=rows[-1]['reason'],
                    first_grasp_s=rows[first]['time'] if first<len(rows) else None)
    return save('dynamic_feasibility.json',dict(normal_historical_witness=summary(normal),
        artificial_initial_state={m:summary(rs) for m,rs in fixture.items()},
        normal_retrospective_replay={m:summary(rs) for m,rs in reconstruction.items()},
        notes='Historical seed 90016 with stored approach prefix and existing diagnostic goal driver; artificial seed 4242 changes only the initial base pose/speed and object pose. No success flags forced. Retrospective replay uses realized reference velocities. None enter PPO.'))


def validate_rollouts():
    from runner29 import v25
    from runner27 import build as base_build, PROFILES
    from runner23 import StablePPO, actor_hash
    from notebook_workflow import regression
    data, saturation_rows, load_checks, performance = {}, [], {}, {}
    m, a, cfg = build('A',2)
    _, baseline, _ = base_build(PROFILES['E0'],2,'reference')
    try:
        np.testing.assert_array_equal(start(a,[94600,94601]),start(baseline,[94600,94601]))
        rng=np.random.default_rng(42)
        for i in range(8):
            action=rng.uniform(-1,1,(2,5)).astype(np.float32)
            if not i:
                action[:,0]=-1
            x,y=a.step(action),baseline.step(action)
            for j in range(3):
                np.testing.assert_array_equal(x[j],y[j])
            assert [r['reward_components'] for r in x[3]]==[r['reward_components'] for r in y[3]]
            torch.testing.assert_close(a.q,baseline.q,rtol=0,atol=0)
            torch.testing.assert_close(a.pose,baseline.pose,rtol=0,atol=0)
            if not i:
                np.testing.assert_array_equal(a.velocity[:,0].numpy(),np.zeros(2))
    finally:
        a.close()
        baseline.close()
    for mode in MODES:
        folder=OUT/'cpu'/mode
        report=v25.read(folder/'summary_4096.json')
        with np.load(folder/'rollout_4096.npz') as d:
            initial=StablePPO.load(folder/'checkpoint_0.zip',device='cpu')
            restored=StablePPO.load(folder/'checkpoint_4096.zip',device='cpu')
            assert initial.action_mode_v29==restored.action_mode_v29==mode
            assert initial.num_timesteps==0 and restored.num_timesteps==4096
            assert actor_hash(initial.policy)==report['actor_initial_hash']
            assert actor_hash(initial.policy)!=actor_hash(restored.policy)
            obs=torch.as_tensor(d['observations'].reshape(-1,147))
            action=torch.as_tensor(d['actions'].reshape(-1,5))
            with torch.no_grad():
                dist=initial.policy.get_distribution(obs)
                delta=dist.log_prob(action).numpy()-d['log_probs'].flatten()
                restored_values=restored.policy.component_values(obs)
            assert restored_values.shape==(4096,4) and torch.isfinite(restored_values).all()
            assert np.max(np.abs(delta))<2e-5
            np.testing.assert_allclose(d['head_rewards'].sum(-1),d['raw_reward'],atol=5e-6)
            np.testing.assert_allclose(d['mixed_heads'].sum(-1),d['actor_advantage'],atol=5e-6)
            assert np.isfinite(d['advantages']).all()
            assert report['popart'] and report['pcgrad']['batches_changed']>0
            reason=d['reason']
            report.update(speed=float(d['speed'].mean()),stopped=float((abs(d['speed'])<.01).mean()),
                          unsafe=int((d['safety']>0).sum()),entry_steps=int(d['entry'].sum()),
                          grasp=int((d['grasp'] & ~(d['safety']>0)).sum()),
                          min_ee=float(d['distance'].min()),
                          terminated=int(d['done'].sum()),truncated=int(d['truncated'].sum()),
                          end_reasons=dict(Counter(str(s) for s in reason[d['done']])),
                          raw_log_ratio_max_deviation=float(np.max(np.abs(np.expm1(delta)))))
            saturation_rows.append(dict(mode=mode,transitions=4096,ik_speed_saturation=report['saturation'] if mode!='A' else None,
                                        fallback=report['fallback'],raw_action_dimension_clipped=report['clipping']))
            load_checks[mode]=dict(restored_timestep=restored.num_timesteps,max_abs_log_prob_error=float(np.max(np.abs(delta))),
                                   max_abs_ratio_deviation=report['raw_log_ratio_max_deviation'],four_finite_value_heads=True)
            data[mode]=report
            performance[mode]={k:report[k] for k in ('seconds','throughput','c2_seconds')}
    assert len({r['actor_initial_hash'] for r in data.values()})==1
    table('ik_saturation_statistics.csv',saturation_rows)
    save('cpu_training_comparison.json',data)
    save('performance_benchmark.json',dict(scope='One end-to-end 4096 CPU transition run per condition. Processes overlapped; times descriptive only.',
                                        cpu=performance,cuda='not_run'))
    path=OUT/'notebook_regression.txt'
    if path.exists():
        import re
        report=path.read_text()
        if not re.search(r'^FAILED',report,re.M) and len(re.findall(r'^OK',report,re.M))==2:
            legacy=sum(map(int,re.findall(r'Ran (\d+) tests?',report)))
        else:
            legacy=regression(OUT)
    else:
        legacy=regression(OUT)
    return save('regression_results.json',dict(existing_passed=legacy,baseline_exact_steps=8,
                baseline_seed=[94600,94601],stationary_forward_command=-1,identical_initial_actor_hash=True,
                existing_reward_component_sums=True,head_mixing_sums=True,checkpoints=load_checks))


def evaluate_cpu():
    for m in MODES:
        print('evaluation',m,flush=True)
        path=OUT/'cpu'/m/'checkpoint_4096.zip'
        save(f'evaluation_cpu_{m}.json',explore(m,list(range(31000,31020)),45,path,False))


def gpu_comparison(conditions, device, approved):
    from runner29 import train, v25
    if not approved or not device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('Specify explicit approval and a CUDA device')
    if not 1<=len(conditions)<=3 or 'A' not in conditions or len(set(conditions))!=len(conditions):
        raise ValueError('Select A and up to two additional conditions')
    for mode in conditions:
        train(mode,'gpu',device,65536)
        for transitions in v25.POINTS:
            path=OUT/'gpu'/mode/f'checkpoint_{transitions}.zip'
            save(f'gpu/{mode}/evaluation_{transitions}.json',
                 explore(mode,list(v25.SEEDS),45,path,False,device))
            if transitions in (49152,65536):
                save(f'gpu/{mode}/stochastic_{transitions}.json',
                     explore(mode,list(v25.SEEDS),45,path,True,device))
