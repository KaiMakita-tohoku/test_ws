"""Fixtures for C-IR-Auto-Forward-v5: alignment term of the approach potential near the object."""


def validate_auto_v5(device,lanes=16,steps=20):
    weight=float(globals().get('ALIGN_WEIGHT',1.))
    radius=float(globals().get('ALIGN_RADIUS',.3))
    step_weight=float(globals().get('STEP_DISTANCE_WEIGHT',.03))
    mode='C_IR_AUTO_FORWARD_V5'
    result=dict(device=device,align_weight=weight,align_radius=radius,step_distance_weight=step_weight)

    def place(env,x,y,t):
        # Object at (x, y) in the gripper frame with yaw t relative to the gripper.
        _,ee,yaw,_=env.kinematics()
        xy=torch.stack((x,y),-1)
        env.object_pose=torch.cat((ee+rotate(yaw,xy),(yaw+t)[:,None]),-1)
        env.entry[:]=False
        _,_,_,rel=env.kinematics()
        env.approach_phi=env.approach_potential(rel)

    def expected(env):
        _,_,yaw,rel=env.kinematics()
        d=rel.norm(dim=-1)
        sx,sy=(float(v) for v in env.c.object_size[:2])
        t=env.object_pose[:,2]-yaw
        misfit=rel[:,1].abs()+sx/2*t.sin().abs()+sy/2*t.cos().abs()-min(sx,sy)/2
        return -d-weight*(1-d/radius).clamp(0,1)*misfit,d

    # 1. Geometry: 0 for a centred aligned object, |y| when aligned, h*(sqrt2-1) at 45 degrees;
    #    the gate removes the term at and beyond the radius.
    env=make_batch(5,device,mode,SEED)
    assert env.auto_v5 and env.auto_v4 and env.align_weight==weight and env.align_radius==radius
    T=env.tensor
    place(env,T([.1,.1,.1,radius,radius+.05]),T([0.,.03,0.,.02,.02]),T([0.,math.pi/2,math.pi/4,.3,.3]))
    _,_,_,rel=env.kinematics()
    misfit=env.alignment_misfit(rel)
    h=float(min(env.c.object_size[:2]))/2
    torch.testing.assert_close(misfit[:3],T([0.,.03,h*(math.sqrt(2)-1)]),rtol=0,atol=1e-9)
    phi=env.approach_potential(rel)
    torch.testing.assert_close(phi[3:],-rel[3:].norm(dim=-1),rtol=0,atol=1e-12)
    result['misfit_45deg']=float(misfit[2])

    # 2. Reward: column 0 equals Phi(s')-Phi(s)-STEP_DISTANCE_WEIGHT*distance, Phi as written above.
    env=make_batch(lanes,device,mode,SEED)
    g=torch.Generator(device=device).manual_seed(3)
    u=lambda lo,hi:lo+(hi-lo)*torch.rand(lanes,generator=g,device=device,dtype=torch.float64)
    place(env,u(.08,.4),u(-.1,.1),u(-math.pi,math.pi))
    phi0,_=expected(env)
    torch.testing.assert_close(env.approach_phi,phi0,rtol=0,atol=1e-12)
    checked=active=0
    for _ in range(steps):
        action=(torch.rand((lanes,4),generator=g,device=device,dtype=torch.float64)*2-1)*.5
        before=env.episode_components[:,0].clone(); was_phase=env.phase.clone()
        phi_before=env.approach_phi.clone()
        _,_,term,trunc,_,_=env.step(action)
        keep=~(term|trunc)&~was_phase
        phi,d=expected(env)
        torch.testing.assert_close(env.approach_phi[keep],phi[keep],rtol=0,atol=1e-12)
        gained=env.episode_components[:,0]-before
        torch.testing.assert_close(gained[keep],(phi-phi_before-step_weight*d)[keep],rtol=0,atol=1e-12)
        checked+=int(keep.sum()); active+=int((keep&(d<radius)).sum())
    assert active>0,active
    result.update(lane_steps=checked,inside_radius_lane_steps=active)

    # 3. ALIGN_WEIGHT 0 reproduces the v4 mode (same STEP_DISTANCE_WEIGHT) bit for bit.
    previous=globals().get('ALIGN_WEIGHT')
    def restore():
        if previous is None: globals().pop('ALIGN_WEIGHT',None)
        else: globals()['ALIGN_WEIGHT']=previous
    globals()['ALIGN_WEIGHT']=0.
    try:
        zero=make_batch(8,device,mode,SEED)
    finally:
        restore()
    v4=make_batch(8,device,'C_IR_AUTO_FORWARD_V4',SEED)
    assert zero.align_weight==0. and not v4.auto_v5 and zero.step_distance_weight==v4.step_distance_weight
    g=torch.Generator(device=device).manual_seed(1)
    for _ in range(20):
        action=torch.rand((8,4),generator=g,device=device,dtype=torch.float64)*2-1
        a=zero.step(action);b=v4.step(action)
        for x,y in zip(a[:4],b[:4]):
            assert torch.equal(x,y)
    assert torch.equal(zero.episode_components,v4.episode_components)

    # 4. Both sides of each bound.
    for name,bad,good in (('ALIGN_WEIGHT',-1e-6,0.),('ALIGN_RADIUS',0.,1e-6)):
        old=globals().get(name)
        try:
            globals()[name]=bad
            try:
                make_batch(1,device,mode,SEED)
            except ValueError:
                pass
            else:
                raise AssertionError(f'{name}={bad} accepted')
            globals()[name]=good
            make_batch(1,device,mode,SEED)
        finally:
            if old is None: globals().pop(name,None)
            else: globals()[name]=old
    return result
