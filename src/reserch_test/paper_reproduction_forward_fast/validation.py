def verify_full_rollout(device):
    from dataclasses import replace
    config=replace(standard_ppo(),steps=4,batch=16,epochs=1)
    def trainer():
        env=make_batch(4,device,TASK_MODE,SEED)
        env.drive.time[:2]=cfg.duration-cfg.dt*.5
        learner=LoggedTrainer(PPOEnvironment(env),config,device,SEED)
        # Trainer init resets all lanes.
        env.drive.time[:2]=cfg.duration-cfg.dt*.5
        return learner
    eager,fast=trainer(),trainer()
    enable_backend(fast.env.env,'FULL_GRAPH')
    a,b=RolloutGraph(eager),RolloutGraph(fast)
    gen=torch.Generator(device=device).manual_seed(SEED+7)
    for _ in range(3):
        a.trainer.env.begin_rollout()
        b.trainer.env.begin_rollout()
        action_noise=torch.randn(a.policy_noise.shape,device=device,generator=gen)
        reset_noise=torch.rand(a.reset_noise.shape,device=device,dtype=torch.float64,
                               generator=gen)*2-1
        expected,ea,er,_=a.collect(policy_noise=action_noise,reset_noise=reset_noise,capture=False)
        actual,aa,ar,_=b.collect(policy_noise=action_noise,reset_noise=reset_noise)
        for name in expected:
            torch.testing.assert_close(expected[name],actual[name],rtol=1e-6,atol=2e-6)
        for x,y in ((ea,aa),(er,ar),(a.trainer.obs,b.trainer.obs)):
            torch.testing.assert_close(x,y,rtol=1e-6,atol=2e-6)
        for (ao,ak),(bo,bk) in zip(a.slots,b.slots):
            torch.testing.assert_close(getattr(ao,ak),getattr(bo,bk),rtol=0,atol=1e-8)
    return dict(replays=3,rollout_steps=4,lanes=4,shared_random_tapes=True)


def verify_physics_kernels(device):
    generator=torch.Generator(device=device).manual_seed(SEED)
    offsets=torch.linspace(-1e-8,1e-8,257,device=device,dtype=torch.float64)
    corners=torch.tensor([[-.25,-.2],[.25,-.2],[.25,.2],[-.25,.2]],
                         device=device,dtype=torch.float64)
    pose=torch.stack((.5+offsets,torch.zeros_like(offsets)),dim=-1)
    polygons=corners+pose[:,None]
    torch.testing.assert_close(drive_sat(polygons,corners[None]),
                               polygons_overlap(polygons[:,None],corners[None]))
    n,c,t,j=31,9,24,5
    h=torch.full((n,1),.02,device=device,dtype=torch.float64)
    def noise(shape):
        return torch.randn(shape,generator=generator,device=device,dtype=torch.float64)
    full=noise((n,j))
    first=full[:,None]+.01*noise((n,c,j))
    tail=first[:,:,None]+.005*noise((n,c,t,j)).cumsum(2)
    valid=torch.ones((n,c,t),device=device,dtype=torch.bool)
    valid[1::3,2::3,3]=False
    sequence=torch.cat((full[:,None,None].expand(-1,c,-1,-1),first[:,:,None],tail),2)
    v=sequence.diff(dim=2)/h[:,:,None,None]
    a=v.diff(dim=2)/h[:,:,None,None]
    expected=valid.all(-1)&(v.abs()<=2.+1e-9).all((2,3))&(a.abs()<=80.+1e-8).all((2,3))
    torch.testing.assert_close(certify_braking(full,first,tail,valid,h,2.,80.),expected)
    low=noise((n,1,3,2))
    high=low+.25
    hull=noise((n,8,8,2))
    axes=noise((n,8,30,2))
    dot=hull@axes.mT
    minimum=low@axes.clamp_min(0).mT+high@axes.clamp_max(0).mT
    maximum=high@axes.clamp_min(0).mT+low@axes.clamp_max(0).mT
    active=(torch.arange(n,device=device)%2)==0
    expected=~((dot.amax(-2).unsqueeze(-2)<minimum-1e-12)|
               (maximum<dot.amin(-2).unsqueeze(-2)-1e-12)).any(-1)
    torch.testing.assert_close(swept_sat(hull,axes,low,high,active),
                               expected&active[:,None,None])
    return dict(sat_boundary_cases=len(offsets),braking_candidates=n*c,swept_pairs=n*8*3)
