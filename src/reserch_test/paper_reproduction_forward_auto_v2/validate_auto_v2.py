"""Fixtures for C-IR-Auto-Forward-v2: IR break-beam closure and finger contact at the object width."""


def validate_auto_v2(device):
    def batch():
        env=make_batch(1,device,TASK_MODE,SEED)
        assert env.auto_v2 and env.action_space.shape==(4,)
        return env

    # The forward drive maps action[0] in [-1,1] to [0,v_max]; -1 stops. The arm command is relative.
    stop=(-1.,0.,0.,0.)
    forward=(-.9,0.,0.,0.)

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
        for _ in range(80):
            _,_,_,before=env.kinematics()
            _,_,term,trunc,_,info=env.step(env.tensor([forward]))
            _,_,_,rel=env.kinematics()
            if start_x is None and int(info['automatic_closure_count'][0])>0:
                start_x=float(rel[0,0])
                # The front face reached the beam during this step and not before it.
                assert float(rel[0,0])-float(env.sweep.size[0])/2<=beam_x+1e-9<float(before[0,0])-float(env.sweep.size[0])/2+1e-9
            if start_x is None:
                assert abs(float(env.opening[0])-cfg.opening)<1e-12, 'closed before the beam broke'
            if bool(env.grasped[0]) or bool((term|trunc)[0]):
                break
        assert start_x is not None and bool(env.grasped[0]) and int(info['reason'][0]) in (0,5), info['reason'].tolist()
        assert int(info['automatic_closure_count'][0])==1
        outline=rectangle(env.attached_pose[:,:2],env.attached_pose[:,2],env.sweep.size)
        width=float(2*outline[...,1].abs().amax(-1)[0])
        # Captured at the object's width: the fingers stopped on it (they track its width each
        # substep, so the value can trail the capture-time width by the substep's yaw drift).
        assert width-1e-6<=float(env.opening[0])<=width+1e-8, (float(env.opening[0]),width)
        return dict(beam_from_tip=env.ir_beam_from_tip,closure_start_x=start_x,
                    opening=float(env.opening[0]),object_width=width)

    result['straight']=straight()
    # A beam nearer the fingertips starts the closure earlier; the fingers stop at the object.
    result['straight_beam_near_tip']=straight(.01)
    assert result['straight_beam_near_tip']['closure_start_x']>result['straight']['closure_start_x']

    # Partly inserted and stopped short of the beam: no closure, fingers stay open.
    env=batch()
    place(env,.075)
    for _ in range(60):
        _,_,term,trunc,_,info=env.step(env.tensor([forward]))
        if bool(env.entry[0]):
            break
    assert bool(env.entry[0])
    for _ in range(5):
        _,_,term,trunc,_,info=env.step(env.tensor([stop]))
    _,_,_,rel=env.kinematics()
    assert float(rel[0,0])-float(env.sweep.size[0])/2>env.sweep.tip-env.ir_beam_from_tip, 'object reached the beam'
    assert abs(float(env.opening[0])-cfg.opening)<1e-12 and not bool((term|trunc)[0])
    assert int(info['automatic_closure_count'][0])==0
    result['partial_stop']=dict(x=float(rel[0,0]),opening=float(env.opening[0]))

    # Wholly inside: close, capture at the width, and hold until reset.
    env=batch()
    place(env,0.)
    env.entry[:]=True
    for _ in range(6):
        _,_,term,trunc,_,info=env.step(env.tensor([stop]))
        if bool(info['held'][0]):
            break
    assert bool(info['held'][0]) and float(env.opening[0])>.03, (float(env.opening[0]),info['reason'].tolist())
    for _ in range(3):
        _,_,term,trunc,_,info=env.step(env.tensor([stop]))
        assert bool(info['held'][0])

    # Object leaves the cavity before capture: the beam clears and the fingers reopen.
    env=batch()
    place(env,.15)
    env.opening[:]=.065
    env.entry[:]=True
    env.ir_broken[:]=True
    env.closing_prev[:]=True
    _,_,_,_,_,info=env.step(env.tensor([stop]))
    assert not bool(info['grasped'][0]) and float(env.opening[0])>.065 and not bool(env.ir_broken[0])

    # The v1 mode in this Notebook keeps the swept front-entry rule.
    v1=make_batch(1,device,'C_IR_AUTO_FORWARD',SEED)
    assert not v1.auto_v2
    return dict(device=device,**result)
