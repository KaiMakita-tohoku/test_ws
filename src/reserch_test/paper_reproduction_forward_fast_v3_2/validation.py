def seed_event_fixtures(env):
    """Six distinct first-step cases. These states are used only in validation."""
    _,ee,yaw,_=env.kinematics()
    env.entry[0]=True
    env.opening[0]=.04
    env.object_pose[0,:2]=ee[0]
    env.object_pose[0,2]=yaw[0]
    env.drive.pose[1,:2]=env.tensor(env.c.table_pose[:2])
    env.drive.time[2]=env.c.duration-env.c.dt*.25
    env.grasped[3]=True
    env.phase[3]=True
    env.normal_grasp[3]=True
    env.grasp_base[3]=env.drive.pose[3]
    env.grasp_base[3,0]+=1.
    env.reason[4]=7
    env.drive.pose[5,:2]=env.tensor(env.c.table_pose[:2])
    env.grasped[5]=True
    env.phase[5]=True
    env.normal_grasp[5]=True
    env.grasp_base[5]=env.drive.pose[5]


def validate_statistics(device,*,steps,rollouts):
    from dataclasses import replace
    lanes=1024 if steps==50 else 8
    config=replace(standard_ppo(),steps=steps,batch=1024 if steps==50 else 8)
    def make(force_cuda):
        env=make_batch(lanes,device,TASK_MODE,SEED)
        adapter=PPOEnvironment(env)
        adapter.audit_events=True
        trainer=LoggedTrainer(adapter,config,device,SEED)
        with torch.no_grad():
            trainer.policy.action_net.weight.zero_()
            trainer.policy.action_net.bias.copy_(env.tensor([-1.,0.,0.,0.]))
        if force_cuda:
            enable_backend(env,'FULL_GRAPH')
        return trainer

    cuda=torch.device(device).type=='cuda'
    reference,optimized=make(False),make(cuda)
    a,b=RolloutGraph(reference),RolloutGraph(optimized)
    b.forced_actions=torch.empty_like(b.storage['action'])
    random=torch.Generator(device=device).manual_seed(SEED+19)
    rows=[]
    for i in range(rollouts):
        for learner in (reference,optimized):
            env=learner.env.env
            env.reset(seed=SEED+i)
            seed_event_fixtures(env)
            learner.obs.copy_(env.observe())
            learner.env.begin_rollout()
        noise=torch.randn(a.policy_noise.shape,device=device,generator=random)
        noise[0].zero_()
        resets=torch.rand(a.reset_noise.shape,device=device,dtype=torch.float64,generator=random)*2-1
        ref,adv,ret,_=a.collect(policy_noise=noise,reset_noise=resets,capture=False)
        b.forced_actions.copy_(ref['action'])
        actual,new_adv,new_ret,_=b.collect(policy_noise=noise,reset_noise=resets,capture=cuda)
        for name in ref:
            torch.testing.assert_close(ref[name],actual[name],rtol=1e-6,atol=2e-6)
        torch.testing.assert_close(adv,new_adv,rtol=1e-6,atol=2e-6)
        torch.testing.assert_close(ret,new_ret,rtol=1e-6,atol=2e-6)
        torch.testing.assert_close(reference.obs,optimized.obs,rtol=1e-6,atol=2e-6)
        expected_state,actual_state=capture(reference.env.env),capture(optimized.env.env)
        for group,values in expected_state.items():
            for name,value in values.items():
                tolerance=1e-7 if (group,name)==('arm','acceleration') else 1e-8
                torch.testing.assert_close(value,actual_state[group][name],rtol=0,atol=tolerance)
        a_rows=check_event_tape(a,ref)
        b_rows=check_event_tape(b,actual)
        assert a_rows==b_rows
        torch.testing.assert_close(a.event_tape,b.event_tape,rtol=1e-6,atol=2e-6)
        for name in TRACE_NAMES:
            if name not in ('pick_speed','stopped_seconds','time'):
                col=TRACE_NAMES.index(name)
                torch.testing.assert_close(a.event_tape[...,col],b.event_tape[...,col],rtol=0,atol=0)
        assert b_rows['success']>=1 and b_rows['grasps']>=1 and b_rows['faults']>=1
        torch.testing.assert_close(b.event_tape[0,:6,1].long(),
                                  torch.tensor([0,1,6,5,7,1],device=device))
        assert int(optimized.env.fault_step[4])==0 and int(optimized.env.fault_code[4])==7
        rows.append(b_rows)
    return dict(device=str(device),captured=cuda,lanes=lanes,steps=steps,rollouts=rows)
