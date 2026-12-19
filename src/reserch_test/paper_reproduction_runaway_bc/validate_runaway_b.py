"""Fixture for B grasp-and-drive-away: success rule and bounds, bonus, distance potential."""


def validate_runaway(device):
    env=make_batch(1,device,TASK_MODE,SEED)
    assert env.task_runaway and env.paper=='B' and not getattr(make_batch(1,device,LEGACY_MODE,SEED),'task_runaway',False)
    D,C,P,B=env.runaway_distance,env.runaway_clearance,env.runaway_progress,env.runaway_bonus
    result=dict(device=device,mode=TASK_MODE,distance=D,clearance=C,progress=P,bonus=B)
    action=torch.zeros((1,*env.action_space.shape),dtype=torch.float64,device=device)
    one=torch.ones(1,dtype=torch.bool,device=device)
    current=torch.zeros(1,dtype=torch.long,device=device)

    def state(mode,away,clearance=None,held=True,hold=0.,object_shift=0.):
        f=make_batch(1,device,mode,SEED)
        f.phase.fill_(held); f.grasped.fill_(held); f.hold.fill_(hold); f.stage.fill_(2 if held else 0)
        pose=f.drive.pose.clone()
        if clearance is not None:
            # Base below the table along -y at the wanted clearance (bisection), grasp position behind it.
            lo,hi=-3.,0.
            for _ in range(60):
                mid=(lo+hi)/2
                f.drive.pose=pose.clone(); f.drive.pose[0,:2]=f.tensor([.15,mid])
                if float(f.clearance()[0])>clearance: lo=mid
                else: hi=mid
            f.drive.pose=pose.clone(); f.drive.pose[0,:2]=f.tensor([.15,lo])
            f.grasp_base=f.drive.pose.clone(); f.grasp_base[0,0]+=away
        else:
            f.grasp_base=pose.clone(); f.drive.pose=pose.clone(); f.drive.pose[0,0]-=away
        f.object_pose=f.object_pose.clone(); f.object_pose[0,0]=f.guide[0,0]+object_shift
        return f

    def judge(*args,**kw):
        f=state(*args,**kw)
        f.shaping_phi=f.shaping_potential()
        r,terms=f.task_finish(action,one,(f.stage.clone(),f.kinematics()[1]),current)
        return int(r[0]),terms[0],float(f.clearance()[0])
    eps=1e-9
    # Distance bound on both sides, at the exact threshold, and without holding.
    hit,terms,_=judge(TASK_MODE,D+eps)
    assert hit==5 and abs(float(terms[4])-B)<1e-12, (hit,terms)
    miss,terms,_=judge(TASK_MODE,D-eps)
    assert miss==0 and float(terms[4])==0.
    assert judge(TASK_MODE,D)[0]==5 and judge(TASK_MODE,D+.1,held=False)[0]!=5
    # Clearance bound on both sides.
    near=[judge(TASK_MODE,D+.1,c)[::2] for c in (C-1e-6,C+1e-6)]
    assert near[0][0]!=5 and near[0][1]<C and near[1][0]==5 and near[1][1]>=C, near
    # The old success (held 2 s, object 0.16 m from the guide) no longer ends the episode; it does in the legacy mode.
    assert judge(TASK_MODE,0.,hold=2.,object_shift=.16)[0]==0
    assert judge(LEGACY_MODE,0.,hold=2.,object_shift=.16)[0]==5
    # Potential: the second component exceeds the legacy one by P*[held]*min(d, D)/D.
    for away,held in ((.7,True),(D+.3,True),(.7,False),(0.,True)):
        new=state(TASK_MODE,away,held=held).shaping_potential()
        old=state(LEGACY_MODE,away,held=held).shaping_potential()
        torch.testing.assert_close(new[:,0],old[:,0],rtol=0,atol=0)
        expected=P*min(away,D)/D if held else 0.
        torch.testing.assert_close(new[0,1]-old[0,1],torch.tensor(expected,dtype=new.dtype,device=new.device),rtol=0,atol=1e-12)
    result['clearance_cases']=near
    # Settings: refused out of range, accepted at the boundary.
    keys=('RUNAWAY_DISTANCE','RUNAWAY_CLEARANCE','RUNAWAY_PROGRESS','RUNAWAY_SUCCESS_BONUS')
    saved={k:globals().get(k) for k in keys}
    try:
        for key,bad,good in zip(keys,(0.,-1e-6,-1e-6,-1e-6),(1e-6,0.,0.,0.)):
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
