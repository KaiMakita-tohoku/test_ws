"""Fixture for B Runaway2: once held, the approach terms stop; everything else as Runaway (v1)."""


def validate_runaway2(device):
    env=make_batch(1,device,TASK_MODE,SEED)
    old=make_batch(1,device,RUNAWAY1_MODE,SEED)
    assert env.task_runaway and env.runaway_freeze and old.task_runaway and not old.runaway_freeze
    assert not getattr(make_batch(1,device,LEGACY_MODE,SEED),'task_runaway',False)
    D,P=env.runaway_distance,env.runaway_progress
    action=torch.zeros((1,*env.action_space.shape),dtype=torch.float64,device=device)
    current=torch.zeros(1,dtype=torch.long,device=device)

    def step(mode,before,after,held,was):
        # Base moved along -x from `before` to `after` metres behind the grasp position in one step.
        f=make_batch(1,device,mode,SEED)
        f.phase.fill_(held); f.grasped.fill_(held); f.hold.fill_(2.5); f.stage.fill_(3 if held else 0)
        pose=f.drive.pose.clone()
        f.grasp_base=pose.clone()
        f.drive.pose=pose.clone(); f.drive.pose[0,0]-=before
        f.shaping_phi=f.shaping_potential()
        context=(f.stage.clone(),f.kinematics()[1])
        f.drive.pose=pose.clone(); f.drive.pose[0,0]-=after
        was_phase=torch.full((1,),was,dtype=torch.bool,device=device)
        reason,terms=f.task_finish(action,was_phase,context,current)
        return int(reason[0]),terms[0]
    cases=[]
    for before,after in ((.3,.7),(1.2,D+.2),(0.,.05)):
        # Carried (held before and after): approach potential and heading penalty are 0;
        # the second component is only the distance potential (hold is past its 2 s cap).
        r2,t2=step(TASK_MODE,before,after,True,True)
        r1,t1=step(RUNAWAY1_MODE,before,after,True,True)
        assert r2==r1, (r2,r1)
        assert float(t2[0])==0. and float(t2[1])==0., t2
        expected=P*(min(after,D)-min(before,D))/D
        assert abs(float(t2[3])-expected)<1e-12, (float(t2[3]),expected)
        torch.testing.assert_close(t2[[2,4,5]],t1[[2,4,5]],rtol=0,atol=0)
        assert float(t1[0])!=0. and float(t1[1])!=0.  # the first rules paid them (the reason for this version)
        # Grasp step (held now, not before): the approach potential is paid as before; heading penalty 0.
        g2,s2=step(TASK_MODE,before,after,True,False)
        g1,s1=step(RUNAWAY1_MODE,before,after,True,False)
        assert g2==g1 and float(s2[0])==float(s1[0]) and float(s2[1])==0.
        # Not held: identical to the first rules.
        n2,u2=step(TASK_MODE,before,after,False,False)
        n1,u1=step(RUNAWAY1_MODE,before,after,False,False)
        assert n2==n1
        torch.testing.assert_close(u2,u1,rtol=0,atol=0)
        cases.append(dict(before=before,after=after,second=float(t2[3]),first_v1=float(t1[0]),heading_v1=float(t1[1])))
    # The potentials of a lane that is not held are those of the first rules.
    for away in (0.,.5,D+.3):
        a=make_batch(1,device,TASK_MODE,SEED); b=make_batch(1,device,RUNAWAY1_MODE,SEED)
        for f in (a,b):
            f.grasp_base=f.drive.pose.clone(); f.drive.pose=f.drive.pose.clone(); f.drive.pose[0,0]-=away
        torch.testing.assert_close(a.shaping_potential(),b.shaping_potential(),rtol=0,atol=0)
    # The first drive-away fixture still passes in its own mode.
    validate_runaway(device,RUNAWAY1_MODE)
    return dict(device=device,mode=TASK_MODE,cases=cases)
