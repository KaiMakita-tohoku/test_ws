"""Fixtures for A-I-Auto-v2 / B-I-Auto-v2: IR break-beam closure, finger contact, shaping."""


def validate_auto_v2(device):
    def batch(n=1):
        env=make_batch(n,device,TASK_MODE,SEED)
        assert env.automatic_gripper and env.auto_v2 and env.action_space.shape==(5,)
        return env

    def hold_arm(env,drive):
        lo,hi=env.arm.kin.u_lower,env.arm.kin.u_upper
        arm=2*(env.arm.q-lo)/(hi-lo)-1
        return torch.cat((env.tensor([drive]).expand(env.num_envs,2),arm),-1)

    neutral=(0.,0.) if TASK_MODE.startswith('A') else (-1.,0.)
    forward=(.1,0.) if TASK_MODE.startswith('A') else (-.8,0.)

    def place(env,x,y=0.):
        _,ee,yaw,_=env.kinematics()
        env.object_pose=torch.cat((ee+rotate(yaw,env.tensor([[x,y]])),yaw[:,None]),-1)
        env.entry[:]=False

    result={}

    def straight(from_tip=None):
        # Straight approach: the fingers stay open until the object cuts the IR beam, then
        # close and stop at the object's width (never through it) and capture it.
        env=batch()
        if from_tip is not None:
            env.ir_beam_from_tip=from_tip
        beam_x=env.sweep.tip-env.ir_beam_from_tip
        place(env,.075)
        start_x=None
        for _ in range(40):
            _,_,_,before=env.kinematics()
            _,_,term,trunc,_,info=env.step(hold_arm(env,forward))
            _,_,_,rel=env.kinematics()
            if start_x is None and int(info['automatic_closure_count'][0])>0:
                start_x=float(rel[0,0])
                # The front face reached the beam during this step and not before it.
                assert float(rel[0,0])-float(env.sweep.size[0])/2<=beam_x+1e-9<float(before[0,0])-float(env.sweep.size[0])/2+1e-9
            if start_x is None:
                assert abs(float(env.opening[0])-cfg.opening)<1e-12, 'closed before the beam broke'
            if bool(env.grasped[0]) or bool((term|trunc)[0]):
                break
        assert start_x is not None and bool(env.grasped[0]) and not bool((term|trunc)[0]), info['reason'].tolist()
        assert int(info['automatic_closure_count'][0])==1
        outline=rectangle(env.attached_pose[:,:2],env.attached_pose[:,2],env.sweep.size)
        width=float(2*outline[...,1].abs().amax(-1)[0])
        # Captured at the object's width: the fingers stopped on it (they track its width each
        # substep, so the value can trail the capture-time width by the substep's yaw drift).
        assert width-1e-6<=float(env.opening[0])<=width+1e-8, (float(env.opening[0]),width)
        return dict(beam_from_tip=env.ir_beam_from_tip,closure_start_x=start_x,opening=float(env.opening[0]),object_width=width)

    result['straight']=straight()
    # A beam nearer the fingertips starts the closure earlier; the fingers stop at the object.
    result['straight_beam_near_tip']=straight(.01)
    assert result['straight_beam_near_tip']['closure_start_x']>result['straight']['closure_start_x']

    # 2. Partly inserted and stopped: no closure, fingers stay open, no termination.
    env=batch()
    place(env,.075)
    for _ in range(30):
        _,_,term,trunc,_,info=env.step(hold_arm(env,forward))
        if bool(env.entry[0]):
            break
    for _ in range(5):
        _,_,term,trunc,_,info=env.step(hold_arm(env,neutral))
    _,_,_,rel=env.kinematics()
    assert float(rel[0,0])-float(env.sweep.size[0])/2>env.sweep.tip-env.ir_beam_from_tip, 'object reached the beam'
    assert abs(float(env.opening[0])-cfg.opening)<1e-12 and not bool((term|trunc)[0])
    assert int(info['automatic_closure_count'][0])==0
    result['partial_stop']=dict(x=float(rel[0,0]),opening=float(env.opening[0]))

    # 3. Wholly inside: close, capture at the width, and hold until reset.
    env=batch()
    place(env,0.)
    env.entry[:]=True
    for _ in range(6):
        _,_,term,trunc,_,info=env.step(hold_arm(env,neutral))
        if bool(info['held'][0]):
            break
    assert bool(info['held'][0]) and float(env.opening[0])>.03, (float(env.opening[0]),info['reason'].tolist())
    for _ in range(3):
        _,_,term,trunc,_,info=env.step(-torch.ones((1,5),dtype=torch.float64,device=device))
        assert bool(info['held'][0])
        if bool((term|trunc)[0]):
            break

    # 4. Object leaves the cavity before capture: the fingers reopen.
    env=batch()
    place(env,.15)
    env.opening[:]=.065
    env.entry[:]=True
    _,_,_,_,_,info=env.step(hold_arm(env,neutral))
    assert not bool(info['grasped'][0]) and float(env.opening[0])>.065

    # 5. Shaping telescopes: episode sums of the shaped components equal Phi(now)-Phi(reset).
    env=batch(8)
    env.reset(seed=SEED)
    start=env.shaping_potential()
    assert torch.equal(start,env.shaping_phi)
    columns=[0,1] if env.paper=='A' else [0,3]
    generator=torch.Generator(device=device).manual_seed(0)
    alive=torch.ones(8,dtype=torch.bool,device=device)
    for _ in range(20):
        action=torch.rand((8,5),generator=generator,device=device,dtype=torch.float64)*2-1
        before=env.episode_components[:,columns].clone()
        phi_before=env.shaping_phi.clone()
        _,_,term,trunc,_,info=env.step(action)
        done=term|trunc
        keep=~done
        gained=env.episode_components[:,columns]-before
        assert torch.allclose(gained[keep],(env.shaping_phi-phi_before)[keep],atol=1e-12,rtol=0)
        alive&=keep
    # Holding still pays nothing on the shaped components.
    env=batch()
    before=env.episode_components[:,columns].clone()
    env.step(hold_arm(env,neutral))
    env.step(hold_arm(env,neutral))
    still=(env.episode_components[:,columns]-before).abs().max()
    result['still_shaped_abs']=float(still)
    result['telescoping_lanes']=int(alive.sum())
    return dict(device=device,**result)
