"""Fixture for A grasp-and-drive-away: success rule and its bounds, removed terms, distance potential."""


def validate_runaway(device):
    env=make_batch(1,device,TASK_MODE,SEED)
    ref=make_batch(1,device,LEGACY_MODE,SEED)
    assert env.task_runaway and not getattr(ref,'task_runaway',False) and env.paper=='A'
    w=env.reward_weights
    D,C,P=env.runaway_distance,env.runaway_clearance,env.runaway_progress
    result=dict(device=device,mode=TASK_MODE,distance=D,clearance=C,progress=P)

    def act(e,drive):
        lo,hi=e.arm.kin.u_lower,e.arm.kin.u_upper
        return torch.cat((e.tensor([drive]),2*(e.arm.q-lo)/(hi-lo)-1),-1)

    def phi(e):
        away=(e.drive.pose[:,:2]-e.grasp_base[:,:2]).norm(dim=-1).clamp_max(D)
        return torch.where(e.grasped,P*away/D,0.)

    # Episode: straight approach to the object ahead of the open fingers, then reverse away.
    for e in (env,ref):
        _,ee,yaw,_=e.kinematics()
        e.object_pose=torch.cat((ee+rotate(yaw,e.tensor([[.075,0.]])),yaw[:,None]),-1)
        e.entry[:]=False
        e.shaping_phi=e.shaping_potential()
    grasped_at=success_at=None
    for step in range(200):
        drive=(.1,0.) if grasped_at is None else (-1.,0.)
        before=env.episode_components.clone(); before_ref=ref.episode_components.clone()
        phi0=phi(env); detected0=env.detected.clone()
        a=env.step(act(env,drive)); b=ref.step(act(ref,drive))
        if bool((a[2]|a[3])[0]):
            success_at=step
            break
        gained=env.episode_components-before
        gained_ref=ref.episode_components-before_ref
        if grasped_at is None and bool(env.grasped[0]):
            grasped_at=step
        assert torch.equal(a[0],b[0]) and torch.equal(env.drive.pose,ref.drive.pose)
        assert float(gained[0,3])==0. and float(gained[0,4])==0.
        torch.testing.assert_close(gained[:,[0,2,5]],gained_ref[:,[0,2,5]],rtol=0,atol=0)
        expected=w['detection']*(env.detected.double()-detected0.double())+phi(env)-phi0
        torch.testing.assert_close(gained[:,1],expected,rtol=0,atol=1e-12)
        away=float((env.drive.pose[0,:2]-env.grasp_base[0,:2]).norm())
        assert not (bool(env.grasped[0]) and away>=D and float(env.clearance()[0])>=C)
    assert grasped_at is not None and success_at is not None, (grasped_at,success_at)
    info=a[5]
    gained=info['components']-before
    assert env.REASONS[int(info['reason'][0])]=='success', env.REASONS[int(info['reason'][0])]
    # The lane resets after the terminal step; the loop showed no earlier success.
    torch.testing.assert_close(gained[0,4],torch.tensor(float(w['success_bonus']),dtype=gained.dtype,device=gained.device))
    assert float(gained[0,3])==0.
    assert int(b[5]['reason'][0])!=5
    result.update(grasp_step=grasped_at,success_step=success_at,away_before_success=away)

    # Bounds of the success rule, on both sides of each threshold (task_finish only).
    action=torch.zeros((1,*env.action_space.shape),dtype=torch.float64,device=device)
    one=torch.ones(1,dtype=torch.bool,device=device)
    current=torch.zeros(1,dtype=torch.long,device=device)

    def judge(away,clearance=None,held=True):
        f=make_batch(1,device,TASK_MODE,SEED)
        f.phase.fill_(held); f.grasped.fill_(held); f.stage.fill_(2 if held else 0)
        pose=f.drive.pose.clone()
        if clearance is not None:
            # Base below the table along -y, placed by bisection at the wanted clearance.
            lo,hi=-3.,0.
            for _ in range(60):
                mid=(lo+hi)/2
                f.drive.pose=pose.clone(); f.drive.pose[0,:2]=f.tensor([.15,mid])
                if float(f.clearance()[0])>clearance: lo=mid
                else: hi=mid
            f.drive.pose=pose.clone(); f.drive.pose[0,:2]=f.tensor([.15,lo])
        else:
            f.drive.pose=pose.clone(); f.drive.pose[0,0]-=away
        # Grasp position straight back along +x from the base (away from the table side).
        f.grasp_base=f.drive.pose.clone(); f.grasp_base[0,0]+=away if clearance is not None else 0.
        if clearance is None: f.grasp_base[0,:2]=pose[0,:2]
        r,_=f.task_finish(action,one,(f.stage.clone(),f.kinematics()[1]),current)
        return int(r[0]),float(f.clearance()[0])
    eps=1e-9
    assert judge(D+eps)[0]==5 and judge(D-eps)[0]==0 and judge(D)[0]==5
    assert judge(D+.1,held=False)[0]!=5
    near=[judge(D+.1,c) for c in (C-1e-6,C+1e-6)]
    assert near[0][0]!=5 and near[0][1]<C and near[1][0]==5 and near[1][1]>=C, near
    result['clearance_cases']=near
    # Settings: refused out of range, accepted at the boundary.
    saved={k:globals().get(k) for k in ('RUNAWAY_DISTANCE','RUNAWAY_CLEARANCE','RUNAWAY_PROGRESS')}
    try:
        for key,bad,good in (('RUNAWAY_DISTANCE',0.,1e-6),('RUNAWAY_CLEARANCE',-1e-6,0.),('RUNAWAY_PROGRESS',-1e-6,0.)):
            globals()[key]=bad
            try:
                make_batch(1,device,TASK_MODE,SEED)
            except ValueError:
                pass
            else:
                raise AssertionError(f'{key}={bad} accepted')
            globals()[key]=good
            make_batch(1,device,TASK_MODE,SEED)
            globals()[key]=saved[key]
    finally:
        for k,v in saved.items():
            if v is None: globals().pop(k,None)
            else: globals()[k]=v
    return result
