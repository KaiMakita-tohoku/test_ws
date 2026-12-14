"""Backend validation outside the v26 research comparison."""
import csv
from hashlib import sha256
from copy import deepcopy
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import os
import sys

from runner26 import *
from c2_backend import implementation

C2_OUT = OUT/'c2_backend'


def old_benchmarks():
    filename = HERE.parent/'performance_v25_c2'/'benchmarks'/'workflow.py'
    spec=spec_from_file_location('previous_c2_workflow',filename)
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def equivalence(count=10000):
    previous=old_benchmarks()
    module,cfg=previous.runtime()
    ref=module.TwistArm(cfg)
    plan_type, numba_plan, enable=implementation()
    fast=enable(module.TwistArm(cfg))
    assert type(ref) is not type(fast) and module.Quintic is plan_type
    cases=list(previous.cases(ref,count))
    first_difference=None
    max_error=0.
    decisions=0
    accepted=0
    mismatches=0
    start=time.perf_counter()
    for i,(category,args) in enumerate(cases):
        a=plan_type(*args);b=numba_plan(*args)
        expected=ref.certify(a);actual=fast.certify(b)
        accepted+=int(expected[0])
        error=float(np.max(abs(previous.payload(a)-previous.payload(b))))
        max_error=max(max_error,error)
        differences=int(expected!=actual)+int(error>1e-9)
        mismatches+=int(bool(differences))
        decisions+=int(expected!=actual)
        if differences and first_difference is None:
            first_difference=dict(index=i,category=category,expected=expected,actual=actual,maximum=error)
    original=numba_plan(*cases[0][1])
    clone=deepcopy(original)
    state=original.__getstate__()
    restored=numba_plan.__new__(numba_plan)
    restored.__setstate__(state)
    np.testing.assert_array_equal(previous.payload(original),previous.payload(clone))
    np.testing.assert_array_equal(previous.payload(original),previous.payload(restored))
    for plan in (original,clone,restored):
        assert not plan.coeff.flags.writeable
        try:
            plan.duration*=2
        except AttributeError:
            pass
        else:
            raise AssertionError('Mutable duration')
    fast_plan=fast
    fast_plan.replan(fast_plan.reference.q+np.array([.01,0.,0.]))
    assert isinstance(fast_plan.plan,numba_plan)
    return save('c2_backend/c2_backend_equivalence.json',dict(candidates=count,accepted=accepted,
         numeric_max_abs_error=max_error,certification_mismatches=decisions,mismatches=mismatches,
         first_difference=first_difference,source=fast_plan.__class__.__name__,
         immutable_and_independent_copy=True,seconds=time.perf_counter()-start))


def fixed_environment(n=4,steps=450):
    previous=old_benchmarks()
    _,cfg,r,s,_=v25.load()
    from c2_backend import configure
    opts=Settings(mode='F0')
    actions=previous.actions(n,steps)
    actions[:,0]=[-1.,0.,*actions[0,0,2:]]
    actions[:,1]=[1.,0.,*actions[0,1,2:]]
    actions[:,2,:2]=[.5,.7]
    envs=[environment('V25-C',cfg,r,s,n,'cpu',opts,True,backend=b) for b in ('reference','numba')]
    mismatches={}
    maximum={}
    first=None
    events={}
    try:
        for e in envs:
            e.seed(42)
            e.reset()
        for j,action in enumerate(actions):
            values=[]
            for e in envs:
                obs,rew,done,info=e.step(action)
                values.append(dict(observation=obs,reward=rew,done=done,pose=e.pose.cpu().numpy().copy(),
                    q=e.q.cpu().numpy().copy(),qd=e.qd.cpu().numpy().copy(),qdd=e.qdd.cpu().numpy().copy(),
                    components=np.array([list(i['reward_components'].values()) for i in info]),
                    state=[(i['ir_break_detected'],i['sensor_grasp'],i['reason'],i['duration_s'],
                        i['reference_diagnostics'].get('replan_accepted'),
                        i['reference_diagnostics'].get('continuing_safe_plan'),
                        i['reference_diagnostics'].get('replan_attempts')) for i in info]))
            for i in values[0]['state']:
                if i[2]!='running':
                    events[i[2]]=events.get(i[2],0)+1
            for key,a in values[0].items():
                b=values[1][key]
                equal=np.array_equal(a,b)
                mismatches[key]=mismatches.get(key,0)+int(not equal)
                if isinstance(a,np.ndarray) and a.dtype.kind=='f':
                    maximum[key]=max(maximum.get(key,0.),float(abs(a-b).max()))
                if not equal and first is None:
                    first=dict(step=j,field=key)
    finally:
        for e in envs:
            e.close()
    return save('c2_backend/environment_equivalence.json',dict(lanes=n,steps=steps,seed=42,events=events,
                    mismatches=mismatches,maximum=maximum,first_difference=first))


def ppo_benchmark(repeats=3,device='cpu'):
    v25.load()
    from single_pickplace.training import rng_snapshot,rng_restore
    C2_OUT.mkdir(exist_ok=True)
    if device.startswith('cuda') and not torch.cuda.is_available():
        _csv('device_comparison.csv',[dict(device=device,status='unmeasured',reason='CUDA unavailable')])
        return []
    _,cfg,r,s,_=v25.load()
    folder=v25.ROOT/'gpu'/'V25-C'
    checkpoint=folder/'checkpoint_0.zip'
    initial=torch.load(folder/'checkpoint_0.rng',map_location='cpu',weights_only=False)
    state=rng_snapshot()
    rows=[]
    differences=[]
    sync=lambda: torch.cuda.synchronize(device) if device.startswith('cuda') else None
    try:
        for j in range(repeats):
            reference=None
            for backend in (('reference','numba') if j%2==0 else ('numba','reference')):
                print('C2 benchmark',j,device,backend,flush=True)
                env=environment('V25-C',cfg,r,s,64,device,Settings(mode='F0'),True,backend=backend,cpu_certifier=device.startswith('cuda'))
                try:
                    model=v25.StablePPO.load(checkpoint,env=env,device=device)
                    env.seed(42)
                    rng_restore(initial if device.startswith('cuda') else (*initial[:3],None))
                    sync()
                    t=time.perf_counter()
                    model.learn(4096,reset_num_timesteps=False,callback=Capture())
                    sync()
                    elapsed=time.perf_counter()-t
                    rows.append(dict(device=device,repeat=j,backend=backend,seconds=elapsed,
                           transitions=4096,transitions_per_second=4096/elapsed,seed=42,
                           lanes=64,steps=64,checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                           certifier='cpu' if env.arm_certifier is None else str(env.certification_device),
                           arm_seconds=env.profile.get('cpu_arm_s'),environment_seconds=env.profile.get('step_wall_s'),
                           warm_seconds=env.c2_backend['warm_seconds']))
                    data=dict(observations=model.rollout_buffer.observations.copy(),
                        actions=model.rollout_buffer.actions.copy(),rewards=model.rollout_buffer.rewards.copy(),
                        **{key:value.detach().cpu().numpy().copy() for key,value in model.policy.state_dict().items()})
                    if reference is None:
                        reference=data
                    else:
                        differences.append({key:float(np.max(abs(value-reference[key]))) for key,value in data.items()})
                    _csv('backend_benchmark.csv' if device=='cpu' else 'device_comparison.csv',rows)
                    save('c2_backend/ppo_equivalence.json',differences)
                finally:
                    env.close()
    finally:
        rng_restore(state)
    return rows


def _csv(name,rows):
    C2_OUT.mkdir(exist_ok=True)
    with (C2_OUT/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def fixed_update():
    v25.load()
    from single_pickplace.training import rng_snapshot,rng_restore
    _,cfg,r,s,_=v25.load()
    folder=v25.ROOT/'gpu'/'V25-C'
    keys=('observations','actions','log_probs','head_returns','actor_advantage','mixed_heads','advantages','head_values')
    with np.load(folder/'rollouts/000004096.npz') as f:
        dataset={key:f[key] for key in keys}
    initial=torch.load(folder/'checkpoint_0.rng',map_location='cpu',weights_only=False)
    before=rng_snapshot()
    outputs={}
    try:
        for mode in ('reference','numba'):
            env=environment('V25-C',cfg,r,s,64,'cpu',Settings(mode='F0'),True,backend=mode)
            try:
                model=v25.StablePPO.load(folder/'checkpoint_0.zip',env=env,device='cpu')
                rng_restore((*initial[:3],None))
                model.component_data={k:v.copy() for k,v in dataset.items()}
                model.train()
                outputs[mode]={k:v.detach().cpu().numpy().copy() for k,v in model.policy.state_dict().items()}
            finally:
                env.close()
    finally:
        rng_restore(before)
    errors={k:float(abs(v-outputs['numba'][k]).max()) for k,v in outputs['reference'].items()}
    return save('c2_backend/fixed_update.json',dict(max_abs_error=max(errors.values()),fields=errors))


def additional_events():
    """Artificial event-near states, with the physical step and sensors intact."""
    _,cfg,r,s,_=v25.load()
    scenarios=('finger_penetration','normal_entry_or_moving_grasp','holding_failure','success')
    results={}
    for scenario in scenarios:
        versions={}
        for backend in ('reference','numba'):
            env=environment('V25-A',cfg,r,s,1,'cpu',Settings(mode='F0'),backend=backend)
            try:
                env.seed(4242)
                env.reset()
                tool, _, _, ee, yaw, _ = env.state()
                cmd = np.zeros((1,5),dtype=np.float32)
                cmd[0,2:] = (2*(env.u-env.lower)/(env.upper-env.lower)-1).cpu().numpy()[0]
                cmd[0,0]=-1
                if scenario=='holding_failure':
                    env.picked_up[0]=True
                    env.normal[0]=True
                    env.gripper_state[0]=2
                    env.carrying[0]=False
                    env.flags['ever_grasp'][0]=True
                    env.flags['held'][0]=True
                    env.missing[0]=1.
                else:
                    # A centered front approach or deliberate intersection
                    # with the side of one finger. No sensor flags are forced.
                    x = cfg.finger_length/2+.5*cfg.object_size[0]+.003
                    y = cfg.opening/2 if scenario=='finger_penetration' else 0.
                    relative=env.geometry.tensor([[x,y]])
                    if scenario=='finger_penetration':
                        relative[0,0]=0.
                    else:
                        env.velocity[0,0]=max(.3,cfg.minimum_grasp_speed+.05)
                        cmd[0,0]=.0
                    env.object_xy[:]=ee+env.geometry.rotate(relative,yaw)
                    env.object_yaw[:]=yaw
                if scenario=='success':
                    for _ in range(12):
                        _,_,done,info=env.step(cmd)
                        if info[0]['sensor_grasp'] or done[0]:
                            break
                    if info[0]['sensor_grasp'] and not done[0]:
                        # Transport starts at the existing navigation goal
                        # with the physically acquired grip left intact.
                        env.pose[0,:2]=env.goal
                        env.velocity.zero_()
                        cmd[0,0]=-1
                sample=[]
                for tick in range(12):
                    obs,reward,done,info=env.step(cmd)
                    row=info[0]
                    sample.append(dict(reason=row['reason'],time=row['duration_s'],ir=row['ir_break_detected'],
                        entry=row['current_entry'],grasp=row['sensor_grasp_this_step'],held=row['sensor_grasp'],
                        success=row['success'],reward=row['reward_components'],observation=obs[0].tolist(),
                        pose=env.pose[0].tolist(),q=env.q[0].tolist(),qd=env.qd[0].tolist(),qdd=env.qdd[0].tolist(),
                        c2={k:v for k,v in row['reference_diagnostics'].items() if k!='planning_seconds'}))
                    if done[0] or scenario=='normal_entry_or_moving_grasp' and row['sensor_grasp_this_step']:
                        break
                versions[backend]=sample
            finally:
                env.close()
        a,b=versions.values()
        events=dict(finger_penetration=any(row['reason']=='finger_penetration' for row in a),
                    normal_entry=any(row['entry'] for row in a),
                    moving_grasp=any(row['grasp'] for row in a),
                    holding_failure=any(row['reason']=='holding_failure' for row in a),
                    success=any(row['success'] for row in a))
        results[scenario]=dict(equal=a==b,events=events,traces=versions)
    return save('c2_backend/additional_event_regression.json',dict(
         scope='Artificial event-near initialization, unmodified physical transition',results=results))


def edge_and_original(count=140):
    previous=old_benchmarks()
    module,ref,jit,_=previous.ready()
    from numpy.polynomial.polynomial import polyfromroots,polyint
    plain, numba_plan, enable=implementation()
    fast=enable(module.TwistArm(ref.config))
    outputs=[]
    cases=list(previous.cases(ref,count))
    for _,args in cases:
        p=numba_plan(*args)
        outputs.append((fast.certify(p),previous.payload(p)))
    maximum=0.
    mismatch=0
    with previous.variant(module,'P2',jit):
        arm=module.TwistArm(ref.config)
        for (_,args),(decision,values) in zip(cases,outputs):
            plan=plain(*args)
            mismatch+=int(decision!=arm.certify(plan))
            maximum=max(maximum,float(abs(values-previous.payload(plan)).max()))
    anchors=[(0.,0.,.5,.5),(1.,1.,.99,.25),(1e-15,3e-15,.5,.5),(.25,.25+1e-13,.5,.9)]
    edges=[]
    q=ref.reference.q
    for roots in anchors:
        for t in (.12,1.,6.):
            p=plain(q,np.zeros(3),np.zeros(3),q,t)
            p.coeff[:,0]=polyint(polyfromroots(roots))
            x=numba_plan.__new__(numba_plan)
            x.__setstate__(dict(coeff=p.coeff,duration=p.duration,goal=p.goal))
            edges.append(float(abs(previous.payload(x)-previous.payload(p)).max()))
    return save('c2_backend/edge_and_original.json',dict(previous_patch_cases=count,previous_patch_mismatches=mismatch,
                    previous_patch_max_abs=maximum,edge_cases=len(edges),edge_max_abs=max(edges)))
