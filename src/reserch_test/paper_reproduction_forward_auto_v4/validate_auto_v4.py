"""Fixtures for C-IR-Auto-Forward-v4: potential difference plus a small per-step distance penalty."""


def validate_auto_v4(device):
    weight=float(globals().get('STEP_DISTANCE_WEIGHT',.03))
    env=make_batch(8,device,'C_IR_AUTO_FORWARD_V4',SEED)
    assert env.auto_v2 and env.auto_v3 and env.auto_v4 and env.step_distance_weight==weight
    generator=torch.Generator(device=device).manual_seed(0)
    checked=0
    for _ in range(20):
        action=torch.rand((8,4),generator=generator,device=device,dtype=torch.float64)*2-1
        before=env.episode_components[:,0].clone()
        phi_before=env.approach_phi.clone()
        was_phase=env.phase.clone()
        _,_,term,trunc,_,_=env.step(action)
        keep=~(term|trunc)&~was_phase
        gained=env.episode_components[:,0]-before
        _,_,_,rel=env.kinematics()
        phi=-rel.norm(dim=-1)
        torch.testing.assert_close(env.approach_phi[keep],phi[keep],rtol=0,atol=0)
        torch.testing.assert_close(gained[keep],(phi-phi_before+weight*phi)[keep],rtol=0,atol=1e-12)
        checked+=int(keep.sum())
    # Weight 0 reproduces the v3 mode bit for bit.
    previous=globals().get('STEP_DISTANCE_WEIGHT')
    globals()['STEP_DISTANCE_WEIGHT']=0.
    try:
        zero=make_batch(8,device,'C_IR_AUTO_FORWARD_V4',SEED)
    finally:
        if previous is None: globals().pop('STEP_DISTANCE_WEIGHT')
        else: globals()['STEP_DISTANCE_WEIGHT']=previous
    v3=make_batch(8,device,'C_IR_AUTO_FORWARD_V3',SEED)
    assert zero.step_distance_weight==0. and not v3.auto_v4 and v3.step_distance_weight==0.
    generator=torch.Generator(device=device).manual_seed(1)
    for _ in range(20):
        action=torch.rand((8,4),generator=generator,device=device,dtype=torch.float64)*2-1
        a=zero.step(action);b=v3.step(action)
        for x,y in zip(a[:4],b[:4]):
            assert torch.equal(x,y)
    assert torch.equal(zero.episode_components,v3.episode_components)
    # The weight is checked on both sides of its range.
    for bad in (-1e-6,1+1e-6):
        globals()['STEP_DISTANCE_WEIGHT']=bad
        try:
            make_batch(1,device,'C_IR_AUTO_FORWARD_V4',SEED)
        except ValueError:
            pass
        else:
            raise AssertionError(f'STEP_DISTANCE_WEIGHT={bad} accepted')
        finally:
            if previous is None: globals().pop('STEP_DISTANCE_WEIGHT')
            else: globals()['STEP_DISTANCE_WEIGHT']=previous
    # A whole episode spent standing still pays less than the collision penalty (10).
    still=make_batch(1,device,'C_IR_AUTO_FORWARD_V4',SEED)
    _,_,_,start=still.kinematics()
    steps=0
    while True:
        stopped=float(still.episode_components[0,0])  # distance sum before the step that ends it
        _,_,term,trunc,_,info=still.step(still.tensor([[-1.,0.,0.,0.]]))
        steps+=1
        if bool(term|trunc): break
    assert bool(trunc) and not bool(term), info['reason']
    assert -10.<stopped<0., stopped
    # Reset distances over many lanes bound the penalty of a whole episode.
    many=make_batch(1024,device,'C_IR_AUTO_FORWARD_V4',SEED)
    _,_,_,rel=many.kinematics()
    largest=float(rel.norm(dim=-1).max())
    bound=weight*largest*steps
    assert bound<10., (weight,largest,steps)
    return dict(device=device,weight=weight,lane_steps=checked,horizon_steps=steps,
                start_distance=float(start.norm()),still_distance_sum=stopped,
                largest_reset_distance=largest,whole_episode_bound=bound)
