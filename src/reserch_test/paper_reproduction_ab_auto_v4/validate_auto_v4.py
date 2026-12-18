"""Fixtures for A/B-I-Auto-v4: A's approach-potential scale, B's ring potential replacing approach_velocity."""


def validate_auto_v4(device,steps=30,lanes=8):
    v3_mode=TASK_MODE.replace('_V4','_V3')
    env=make_batch(lanes,device,TASK_MODE,SEED)
    ref=make_batch(lanes,device,v3_mode,SEED)
    assert env.auto_v4 and env.auto_v3 and env.auto_v2 and not ref.auto_v4
    assert ref.approach_potential_scale==1. and ref.approach_ring_potential==0.
    result=dict(device=device,paper=env.paper)
    if env.paper=='B':
        # Bring the guide point (reward/observation target only) within 0.3 m of the gripper so
        # the ring 0.1-0.25 m is crossed in both directions; same for both environments.
        generator=torch.Generator(device=device).manual_seed(2)
        _,ee,_,_=env.kinematics()
        offset=(torch.rand((lanes,2),generator=generator,device=device,dtype=ee.dtype)*2-1)*.3
        for e in (env,ref):
            e.guide[:,:2]=ee+offset
            e.shaping_phi=e.shaping_potential()
    weight=env.reward_weights
    generator=torch.Generator(device=device).manual_seed(0)
    checked=inside=0
    for _ in range(steps):
        action=(torch.rand((lanes,5),generator=generator,device=device,dtype=torch.float64)*2-1)*.5
        before=env.episode_components.clone(); before_ref=ref.episode_components.clone()
        _,ee0,_,_=env.kinematics()
        gd0=(ee0-env.guide[:,:2]).norm(dim=-1)
        a=env.step(action); b=ref.step(action)
        assert torch.equal(a[0],b[0]) and torch.equal(a[2],b[2]) and torch.equal(a[3],b[3])
        keep=~(a[2]|a[3])
        diff=(env.episode_components-before)-(ref.episode_components-before_ref)
        _,ee1,_,_=env.kinematics()
        if env.paper=='A':
            # Only the first (approach) column changes, by (scale-1) times v3's increment.
            expected=(env.approach_potential_scale-1)*(ref.episode_components-before_ref)[:,0]
            torch.testing.assert_close(diff[keep,0],expected[keep],rtol=1e-9,atol=1e-12)
            torch.testing.assert_close(diff[keep][:,1:],torch.zeros_like(diff[keep][:,1:]),rtol=0,atol=0)
        else:
            gd1=(ee1-env.guide[:,:2]).norm(dim=-1)
            ring=-env.approach_ring_potential*(gd1.clamp_max(.25)-gd0.clamp_max(.25))
            speed=(ee1-ee0).norm(dim=-1)/env.c.dt
            velocity=torch.where(gd1<=.25,weight['approach_velocity']*speed.clamp_max(3.).exp(),0.)
            torch.testing.assert_close(diff[keep,0],ring[keep],rtol=0,atol=1e-9)
            torch.testing.assert_close(diff[keep,4],-velocity[keep],rtol=0,atol=1e-9)
            others=diff[keep][:,[1,2,3,5]]
            torch.testing.assert_close(others,torch.zeros_like(others),rtol=0,atol=0)
            inside+=int((keep&(gd1<=.25)).sum())
        checked+=int(keep.sum())
    result.update(lane_steps=checked)
    if env.paper=='B':
        assert inside>0
        result['inside_ring_lane_steps']=inside
    # The new weight is checked on both sides of its lower limit.
    name='APPROACH_POTENTIAL_SCALE' if env.paper=='A' else 'APPROACH_RING_POTENTIAL'
    previous=globals().get(name)
    try:
        for value,ok in (((1e-9,True),(0.,False)) if env.paper=='A' else ((0.,True),(-1e-9,False))):
            globals()[name]=value
            try:
                make_batch(1,device,TASK_MODE,SEED)
                accepted=True
            except ValueError:
                accepted=False
            assert accepted==ok,(name,value)
    finally:
        if previous is None: globals().pop(name,None)
        else: globals()[name]=previous
    if env.paper=='A':
        # Scale 1 reproduces the v3 mode bit for bit.
        globals()[name]=1.
        try:
            one=make_batch(lanes,device,TASK_MODE,SEED)
        finally:
            if previous is None: globals().pop(name,None)
            else: globals()[name]=previous
        ref=make_batch(lanes,device,v3_mode,SEED)
        generator=torch.Generator(device=device).manual_seed(1)
        for _ in range(steps):
            action=torch.rand((lanes,5),generator=generator,device=device,dtype=torch.float64)*2-1
            for x,y in zip(one.step(action)[:4],ref.step(action)[:4]):
                assert torch.equal(x,y)
        assert torch.equal(one.episode_components,ref.episode_components)
        result['scale_one_equals_v3']=True
    return result
