"""Fixtures for the object push (TASK_MODE ..._PUSH): contact moves the object instead of failing."""


def validate_push(device):
    result=dict(device=device,mode=TASK_MODE)

    def batch(mode=TASK_MODE):
        env=make_batch(1,device,mode,SEED)
        return env

    def forward_action(env):
        if hasattr(env,'paper'):
            lo,hi=env.arm.kin.u_lower,env.arm.kin.u_upper
            return torch.cat((env.tensor([[.1,0.]]),2*(env.arm.q-lo)/(hi-lo)-1),-1)
        return env.tensor([[-.9,0.,0.,0.]])  # forward drive; the C arm command is relative

    def place(env,x,y,t=0.):
        _,ee,yaw,_=env.kinematics()
        env.object_pose=torch.cat((ee+rotate(yaw,env.tensor([[x,y]])),(yaw+t)[:,None]),-1)
        env.entry[:]=False
        if hasattr(env,'shaping_phi'):
            env.shaping_phi=env.shaping_potential()
        if getattr(env,'auto_v3',False) and hasattr(env,'approach_phi'):
            _,_,_,rel=env.kinematics()
            env.approach_phi=env.approach_potential(rel) if hasattr(env,'approach_potential') else -rel.norm(dim=-1)

    def overlap(env,rel,rel_yaw):
        centre,extent=env.push_fingers(env.opening)
        depth,_,_=env.push_contact(rel,rel_yaw,centre,extent)
        return float(depth.max())

    env=batch()
    assert env.object_push and env.REASONS[2]=='push_failure'
    _,ee,yaw,_=env.kinematics()
    half=float(env.opening[0])/2; thick=env.sweep.thick; tip=env.sweep.tip
    hx,hy=env.push_half
    T=env.tensor
    on=torch.ones(1,dtype=torch.bool,device=device)
    zero=T([0.])
    outside=half+thick+hy  # object centre y touching the left finger's outer face

    # 1. Face push: the finger's outer face meets the object's face; no turn, ends touching.
    rel,rel_yaw,dropped,depth=env.push_object(T([[0.,outside+.001]]),zero,T([[0.,outside-.003]]),zero,ee,yaw,on)
    assert abs(float(rel[0,1])-outside)<1e-9 and float(rel_yaw[0])==0. and float(rel[0,0])==0., (rel.tolist(),rel_yaw.tolist())
    result['face_push_depth']=float(depth[0])
    # 2. Off-centre push by the fingertip corner: pushed outward and turned clockwise.
    cx=tip+hx-.005
    rel,rel_yaw,_,_=env.push_object(T([[cx,outside+.001]]),zero,T([[cx,outside-.003]]),zero,ee,yaw,on)
    assert float(rel[0,1])>outside-.003 and float(rel_yaw[0])<0., (rel.tolist(),rel_yaw.tolist())
    assert overlap(env,rel,rel_yaw)<1e-6
    result['corner_push_turn']=float(rel_yaw[0])
    # 3. A finger moving 30 mm into the object (6x its thickness) does not cross it.
    rel,rel_yaw,_,_=env.push_object(T([[0.,outside+.001]]),zero,T([[0.,outside-.03]]),zero,ee,yaw,on)
    assert float(rel[0,1])>=outside-1e-6 and overlap(env,rel,rel_yaw)<1e-6, rel.tolist()
    # 4. No contact: the pose is returned unchanged, bit for bit (object back on the table first).
    env.object_pose=env.initial_object[None].clone()
    before=env.object_pose.clone()
    far=T([[.3,.2]]); far2=T([[.29,.2]])
    rel,rel_yaw,dropped,depth=env.push_object(far,zero,far2,T([.1]),ee,yaw,on)
    assert torch.equal(rel,far2) and torch.equal(rel_yaw,T([.1])) and torch.equal(env.object_pose,before)
    assert float(depth[0])==0. and not bool(dropped[0])
    # 5. Inactive lanes are not pushed.
    rel,_,_,_=env.push_object(T([[0.,outside+.001]]),zero,T([[0.,outside-.003]]),zero,ee,yaw,~on)
    assert float(rel[0,1])==outside-.003

    # 6. Moving into an object beside the left finger pushes it aside: no termination.
    def approach(mode,y,t=0.,table=None,steps=60):
        env=batch(mode)
        if table is not None:
            env.push_table=table(env)
        place(env,.075,y,t)
        start=env.object_pose.clone()
        deepest=0.
        for _ in range(steps):
            _,_,term,trunc,_,info=env.step(forward_action(env))
            if env.object_push:
                deepest=max(deepest,float(info['push_depth'][0]))
            if bool((term|trunc)[0]) or bool(env.grasped[0]):
                break
        return env,info,start,deepest
    big=lambda env:(0.,0.,1.,0.,100.,100.)
    env,info,start,deepest=approach(TASK_MODE,half+thick/2,table=big)
    reason=env.REASONS[int(info['reason'][0])]
    moved=float((env.object_pose[0,:2]-start[0,:2]).norm())
    assert reason in ('running','timeout') and moved>.005, (reason,moved)
    _,_,_,rel=env.kinematics()
    assert overlap(env,rel,env.object_pose[:,2]-env.kinematics()[2])<1e-6
    # Each contact evaluation starts at most a little inside a finger (< half its thickness).
    assert deepest<thick/2, deepest
    result.update(side_push_object_moved=moved,side_push_max_depth=deepest,side_push_outcome=reason,
                  side_push_turn=float(env.object_pose[0,2]-start[0,2]))
    # The same approach without push ends as a finger penetration.
    base,info_base,_,_=approach(BASE_MODE,half+thick/2)
    assert not base.object_push and base.REASONS[int(info_base['reason'][0])]=='finger_penetration'

    # 7. Pushed off the tabletop: the object falls; push_failure, terminal, unsafe penalty.
    def tiny(env):
        x,y=(float(v) for v in env.object_pose[0,:2])
        return (x,y,1.,0.,.002,.002)
    env,info,_,_=approach(TASK_MODE,half+thick/2,table=tiny)
    assert env.REASONS[int(info['reason'][0])]=='push_failure' and bool(info['object_dropped'][0])
    assert not bool(info['grasp_missed'][0])
    result['drop_object_shift']=float(info['object_shift'][0])

    # 8. A straight approach is still captured (no entry audit needed with push).
    env,info,_,_=approach(TASK_MODE,0.,table=big,steps=80)
    assert bool(env.grasped[0]) and env.REASONS[int(info['reason'][0])] in ('running','success'), env.REASONS[int(info['reason'][0])]
    result['straight_captured']=True

    # 9. Grasp-missed rule: closing, nothing caught and zero opening.
    probe=make_batch(3,device,TASK_MODE,SEED)
    probe.opening=probe.tensor([0.,.01,0.])
    yes=torch.ones(3,dtype=torch.bool,device=device); no=~yes
    missed=probe.push_grasp_missed(yes,no,no,torch.tensor([True,True,False],device=device),no)
    assert missed.tolist()==[True,False,False]
    assert not probe.push_grasp_missed(yes,no,no,yes,yes).any()
    return result
