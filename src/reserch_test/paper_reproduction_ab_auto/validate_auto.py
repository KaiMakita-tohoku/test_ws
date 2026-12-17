"""Gripper fixtures for the automatic-closure variant (A-I-Auto / B-I-Auto)."""


def validate_auto_gripper(device):
    def batch():
        env=make_batch(1,device,TASK_MODE,SEED)
        assert env.automatic_gripper and env.action_space.shape==(5,)
        return env

    def hold_arm(env,drive=(0.,0.)):
        # Joint targets equal to the current joints; only the base moves.
        lo,hi=env.arm.kin.u_lower,env.arm.kin.u_upper
        arm=2*(env.arm.q-lo)/(hi-lo)-1
        return torch.cat((env.tensor([drive]),arm),-1)

    def neutral_drive(env):
        # B maps the first component to [0,1]; -1 commands zero forward speed.
        return (0.,0.) if env.paper=='A' else (-1.,0.)

    env=batch()
    obs,_,term,trunc,_,info=env.step(hold_arm(env,neutral_drive(env)))
    assert obs.shape==(1,*env.observation_space.shape)
    assert not bool((term|trunc).any()) and not bool(info['held'][0])
    assert abs(float(info['opening'][0])-cfg.opening)<1e-12
    assert int(info['automatic_closure_starts'][0])==0

    # Normal front entry starts the closure without any gripper command.
    front=batch()
    _,ee,yaw,_=front.kinematics()
    front.object_pose=torch.cat((ee+rotate(yaw,front.tensor([[.056,0.]])),yaw[:,None]),-1)
    front.entry[:]=False
    forward=(.3,0.) if front.paper=='A' else (-.4,0.)
    entered=False
    for _ in range(6):
        _,_,term,trunc,_,info=front.step(hold_arm(front,forward))
        if int(info['automatic_closure_count'][0])>0 or bool((term|trunc)[0]):
            entered=True
            break
    assert entered and not bool((term|trunc)[0]), info['reason'].tolist()
    assert int(info['automatic_closure_count'][0])==1
    assert float(info['opening'][0])<cfg.opening

    # From a legal post-entry pose the substeps close and capture; no command can release.
    held=batch()
    _,ee,yaw,_=held.kinematics()
    held.object_pose=torch.cat((ee,yaw[:,None]),-1)
    held.entry[:]=True
    for _ in range(6):
        _,_,term,trunc,_,info=held.step(hold_arm(held,neutral_drive(held)))
        if bool(info['held'][0]):
            break
    assert bool(info['held'][0]) and not bool((term|trunc).any()), info['reason'].tolist()
    for _ in range(3):
        _,_,term,trunc,_,info=held.step(-torch.ones((1,5),dtype=torch.float64,device=device))
        assert bool(info['held'][0]) and int(info['reason'][0]) not in (4,), info['reason'].tolist()
        if bool((term|trunc)[0]):
            break

    # Object leaving the cavity before capture: the fingers reopen.
    escaped=batch()
    _,ee,yaw,_=escaped.kinematics()
    escaped.object_pose=torch.cat((ee+rotate(yaw,escaped.tensor([[.15,0.]])),yaw[:,None]),-1)
    escaped.opening[:]=.065
    escaped.entry[:]=True
    _,_,_,_,_,info=escaped.step(hold_arm(escaped,neutral_drive(escaped)))
    assert not bool(info['grasped'][0]) and float(info['opening'][0])>.065
    return dict(device=device,action_dim=5,observation_dim=env.observation_space.shape[0],
                front_entry_closure=True,hold_until_reset=True,reopen_on_exit=True)
