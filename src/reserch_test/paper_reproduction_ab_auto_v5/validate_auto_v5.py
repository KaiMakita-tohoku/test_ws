"""Fixtures for A/B-I-Auto-v5: A's transport terms and B's pre-grasp penalty as potential differences."""


def validate_auto_v5(device,steps=30,lanes=8):
    v4_mode=TASK_MODE.replace('_V5','_V4')
    env=make_batch(lanes,device,TASK_MODE,SEED)
    ref=make_batch(lanes,device,v4_mode,SEED)
    assert env.auto_v5 and env.auto_v4 and not ref.auto_v5
    w=env.reward_weights
    result=dict(device=device,paper=env.paper)
    generator=torch.Generator(device=device).manual_seed(2)
    if env.paper=='A':
        # Put half of the lanes in the carrying stages (2 and 3) in both environments.
        for e in (env,ref):
            e.stage[:lanes//4]=2
            e.stage[lanes//4:lanes//2]=3
            e.shaping_phi=e.shaping_potential()
    else:
        # Guide point (reward/observation target only) within 0.2 m of the gripper, so the
        # 0.1 m boundary is crossed in both directions.
        _,ee,_,_=env.kinematics()
        offset=(torch.rand((lanes,2),generator=generator,device=device,dtype=ee.dtype)*2-1)*.2
        for e in (env,ref):
            e.guide[:,:2]=ee+offset
            e.shaping_phi=e.shaping_potential()

    def carry(e):
        base=e.drive.pose
        goal=e.destination-base[:,:2]
        heading=wrap_angle(torch.atan2(goal[:,1],goal[:,0])-base[:,2])
        return (w['transport_heading']*heading.cos()
                +w['transport_object']*torch.exp(-2*(e.object_pose[:,:2]-e.destination).square().sum(-1))
                +w['transport_goal']*torch.exp(-goal.square().sum(-1)))

    def pregrasp(e):
        _,ee,yaw,_=e.kinematics()
        gd=(ee-e.guide[:,:2]).norm(dim=-1)
        angle=wrap_angle(yaw-e.guide[:,2]).abs()
        return torch.where(gd<=.1,-w['pregrasp_penalty']*(angle+10*gd),0.),gd

    generator=torch.Generator(device=device).manual_seed(0)
    checked=active=crossings=0
    for _ in range(steps):
        action=(torch.rand((lanes,5),generator=generator,device=device,dtype=torch.float64)*2-1)*.5
        before=env.episode_components.clone(); before_ref=ref.episode_components.clone()
        if env.paper=='A':
            stage0=env.stage.clone()
            phi0=torch.where((stage0==2)|(stage0==3),carry(env),0.)
        else:
            phi0,gd0=pregrasp(env)
        a=env.step(action); b=ref.step(action)
        assert torch.equal(a[0],b[0]) and torch.equal(a[2],b[2]) and torch.equal(a[3],b[3])
        keep=~(a[2]|a[3])
        diff=(env.episode_components-before)-(ref.episode_components-before_ref)
        if env.paper=='A':
            assert torch.equal(env.stage,ref.stage)
            now=carry(env)
            phi1=torch.where((env.stage==2)|(env.stage==3),now,0.)
            per_step=torch.where((stage0==2)|(stage0==3),now,0.)  # v4 term, gated by the old stage
            torch.testing.assert_close(diff[keep,1],(phi1-phi0)[keep],rtol=0,atol=1e-9)
            torch.testing.assert_close(diff[keep,3],-per_step[keep],rtol=0,atol=1e-9)
            others=diff[keep][:,[0,2,4,5]]
            active+=int((keep&((stage0==2)|(stage0==3))).sum())
        else:
            phi1,gd1=pregrasp(env)
            torch.testing.assert_close(diff[keep,0],(phi1-phi0)[keep],rtol=0,atol=1e-9)
            torch.testing.assert_close(diff[keep,2],-phi1[keep],rtol=0,atol=1e-9)
            others=diff[keep][:,[1,3,4,5]]
            active+=int((keep&(gd1<=.1)).sum())
            crossings+=int((keep&((gd0<=.1)!=(gd1<=.1))).sum())
        torch.testing.assert_close(others,torch.zeros_like(others),rtol=0,atol=0)
        checked+=int(keep.sum())
    assert active>0,active
    result.update(lane_steps=checked,active_lane_steps=active)
    if env.paper=='B':
        assert crossings>0,crossings
        result['boundary_crossings']=crossings
    return result
