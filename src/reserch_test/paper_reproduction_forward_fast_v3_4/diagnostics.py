"""Reproduce the saved 64-lane rollout prefix and save all arm decisions."""
from dataclasses import replace

SAVED_ARM_CASE='forward_v3_3_validation/20261217_142700_527314/COMPILE_64lanes_rollout0.pt'
DISCRETE_ARM_FIELDS=('length','prevalid','tail_valid','valid','chosen','accepted','fallback','infeasible')


def locate_arm_case():
    relative=Path(SAVED_ARM_CASE)
    for base in (Path.cwd(),*Path.cwd().parents):
        for candidate in (base/relative,base/'src/reserch_test'/relative):
            if candidate.is_file():
                return candidate
    return None


def command_probe(arm,action):
    transform,tool,_=arm.forward_kinematics()
    yaw=torch.atan2(transform[:,1,0],transform[:,0,0])
    kin,q=arm.kin,arm.q
    eye=kin.dls_eye
    hi=(q[:,None]+eye*1e-5).clamp(kin.u_lower,kin.u_upper)
    lo=(q[:,None]-eye*1e-5).clamp(kin.u_lower,kin.u_upper)
    samples,valid=kin.constrained_angles(torch.stack((hi,lo)))
    points=kin(samples.nan_to_num(),frames_needed=False)[1][...,:2]
    diff=(points[0]-points[1])/(hi-lo).diagonal(dim1=-2,dim2=-1).clamp_min(1e-12)[...,None]
    jac=torch.where(valid.all(0)[...,None],diff,0).transpose(-1,-2)
    x,y=action[:,2:4].unbind(-1)
    delta=.04*torch.stack((yaw.cos()*x-yaw.sin()*y,yaw.sin()*x+yaw.cos()*y),-1)
    solved=torch.linalg.solve_ex(jac@jac.mT+.045**2*torch.eye(2,device=q.device,dtype=q.dtype),delta[...,None])[0]
    return dict(fk_transform=transform,fk_tool=tool,jacobian=jac,dls_delta=(jac.mT@solved).squeeze(-1))


def replay_arm_case(path,device,folder):
    bundle=torch.load(path,map_location='cpu',weights_only=True)
    assert bundle['raw_actions'].shape[1]==64
    rows={}
    cuda=torch.device(device).type=='cuda'
    # The old arithmetic is diagnostic only. No state is shared between runs.
    for implementation,legacy in (('EAGER_legacy',True),('COMPILE_legacy',True),
                                   ('EAGER_fixed',False),('COMPILE_fixed',False)):
        if implementation.startswith('COMPILE') and not cuda:
            continue
        env=make_batch(64,device,TASK_MODE,SEED)
        restore(env,bundle['initial']['reference'])
        env.arm.legacy_brake_rounding=legacy
        env.arm.trace_arm=True
        env.trace_arm=True
        if implementation.startswith('COMPILE'):
            enable_backend(env,'COMPILE')
        tape=[]
        for step in range(7):
            action=bundle['raw_actions'][step].to(device).clamp(-1,1).double()
            env.rollout_reset_noise=bundle['reset_noise'][step].to(device)
            command=command_probe(env.arm,action)
            env.step(action,record_fault=True)
            tape.append((command,env.arm_substeps))
        # Transfer after the full prefix, never inside the physics substep.
        rows[implementation]=[(cpu_tree({k:v[[43,60]] for k,v in command.items()}),
            [cpu_tree({k:v[[43,60]] for k,v in tick.items()}) for tick in ticks])
            for command,ticks in tape]
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    torch.save(rows,folder/'arm_64lanes_steps0_6.pt')
    differences={}
    for mode in ('legacy','fixed'):
        if 'COMPILE_'+mode not in rows:
            continue
        first_float=first_branch=first_significant=None
        for step,(left,right) in enumerate(zip(rows['EAGER_'+mode],rows['COMPILE_'+mode])):
            for substep,(x,y) in enumerate(zip(left[1],right[1])):
                for name,value in x.items():
                    other=y[name]
                    if torch.equal(value,other):
                        continue
                    if name in DISCRETE_ARM_FIELDS and first_branch is None:
                        first_branch=dict(step=step,substep=substep,tensor=name,
                                          eager=value.tolist(),compiled=other.tolist())
                    if name in DISCRETE_ARM_FIELDS:
                        continue
                    error=float((value.double()-other.double()).abs().max())
                    if first_float is None:
                        first_float=dict(step=step,substep=substep,tensor=name,max_abs=error)
                    # Above the state tolerance used by validate_statistics.
                    if first_significant is None and error>1e-8:
                        first_significant=dict(step=step,substep=substep,tensor=name,max_abs=error,
                                               eager=value.tolist(),compiled=other.tolist())
        differences[mode]=dict(first_continuous=first_float,first_discrete=first_branch,
                               first_significant=first_significant)
    result=dict(case=str(path),lanes=[43,60],device=str(device),compiled=cuda,differences=differences)
    (folder/'arm_64lanes_steps0_6.json').write_text(json.dumps(result,indent=2))
    return result


def verify_brake_boundary(device):
    """Both sides of the shifted boundary, the fixture values, and tail feasibility."""
    f64=dict(dtype=torch.float64,device=device)
    tol=BRAKE_RATIO_TOLERANCE
    eps=torch.finfo(torch.float64).eps
    # accel=2, h=1 makes ratio equal to the rate, so each case is an exact ratio.
    cases=[]
    for n in (1.,2.,7.,27.,50.):
        cases+=[(n-1e-6,n),(n*(1-4*eps),n),(n,n),(n+3e-13*n,n),(n+.5*tol,n),
                (n+2*tol,n+1),(n+1e-6,n+1)]
    ratios=torch.tensor([c[0] for c in cases],**f64)
    expected=torch.tensor([c[1] for c in cases],**f64)
    rates=ratios[:,None,None].expand(-1,1,5)
    ratio,length=braking_tick_count(rates,torch.ones((len(cases),1),**f64),2.,64)
    torch.testing.assert_close(length[:,0],expected,atol=0,rtol=0)
    # Saved fixture values (COMPILE_64lanes_rollout0, step 6, lane 43, joint 1).
    peak=torch.tensor([1.080000000000001,1.0799999999999994],**f64)
    h=torch.full((2,1),.02,**f64)
    fixture=braking_tick_count(peak[:,None,None].expand(-1,1,5),h,4.,51)[1]
    torch.testing.assert_close(fixture[:,0],torch.tensor([27.,27.],**f64),atol=0,rtol=0)
    # Integrate the stored tail for each length and check the discrete limit with no tolerance.
    accel,dt=4.,.02
    v0=ratios*accel*dt/2
    L=length[:,0]
    ticks=torch.arange(0,65,**f64)
    age=ticks[None].minimum(L[:,None])
    progress=age-age*(age+1)/(2*L[:,None])
    position=dt*progress*v0[:,None]
    velocity=torch.cat((v0[:,None],position.diff(dim=1)/dt),1)
    deceleration=velocity.diff(dim=1).abs()/dt
    assert bool((deceleration<=accel).all()), float(deceleration.max())
    assert bool((velocity[:,-1]==0).all())
    bound=accel/2*(1+tol)
    assert bool((v0/(L*dt)<=bound).all())
    result=dict(cases=len(cases),fixture_lengths=fixture[:,0].tolist(),
                max_deceleration=float(deceleration.max()),accel=accel,tolerance=tol)
    if torch.device(device).type=='cuda':
        compiled=torch.compile(braking_tick_count,fullgraph=True,dynamic=False)
        torch.testing.assert_close(compiled(rates,torch.ones((len(cases),1),**f64),2.,64)[1],length,atol=0,rtol=0)
        result['compiled_equal']=True
    return result


def verify_fixed_gae(device):
    rng=torch.Generator(device=device).manual_seed(SEED+97)
    values=[torch.rand((50,64),generator=rng,device=device) for _ in range(5)]
    keys=('reward','value','next_value','terminated','truncated')
    values[3]=values[3]<.1
    values[4]=values[4]<.1
    expected=gae(*values,.99,.95)
    actual=triton_gae(dict(zip(keys,values)),.99,.95)
    for x,y in zip(expected,actual):
        torch.testing.assert_close(x,y,atol=2e-6,rtol=1e-6)
    return dict(steps=50,lanes=64)
