def validate_ab(device):
    from dataclasses import replace
    from tempfile import TemporaryDirectory

    env=make_batch(4,device,TASK_MODE,SEED)
    settings=replace(standard_ppo(),steps=4,batch=16,epochs=1)
    trainer=LoggedTrainer(PPOEnvironment(env),settings,device,SEED)
    assert trainer.obs.shape==(4,36 if MODE=='A' else 23)
    trainer.env.begin_rollout()
    stored,adv,ret,_=trainer.collect()
    assert stored['action'].shape==(4,4,6)
    assert stored['reward'].shape==(4,4)
    assert all(bool(t.isfinite().all()) for t in (*stored.values(),adv,ret))
    if bool(trainer.env.fault_code.any()):
        raise RuntimeError(f'Task smoke failed: {trainer.env.fault_code.tolist()}')
    assert bool(trainer.update(stored,adv,ret).isfinite().all())
    with TemporaryDirectory() as folder:
        path=Path(folder)/'smoke.pt'
        checkpoint(trainer,path)
        sample,_,_,_=trainer.collect()
        restarted=LoggedTrainer(PPOEnvironment(make_batch(4,device,TASK_MODE,SEED)),settings,device,SEED)
        load_checkpoint(restarted,path)
        replay,_,_,_=restarted.collect()
        for key in sample:
            torch.testing.assert_close(sample[key],replay[key],atol=1e-8,rtol=0)
    fixture=make_batch(1,device,TASK_MODE,SEED)
    action=torch.zeros((1,6),dtype=torch.float64,device=device)
    phase=torch.ones(1,dtype=torch.bool,device=device)
    current=torch.zeros(1,dtype=torch.long,device=device)
    if MODE=='A':
        # Symbolic supported release and subsequent retreat, as in the adapter.
        fixture.stage.fill_(3)
        fixture.phase.fill_(True)
        fixture.grasped.fill_(True)
        fixture.object_pose[0,:2]=fixture.destination
        context=fixture.task_begin(action,phase,phase)
        fixture.grasped.zero_()
        a,terms=fixture.task_finish(action,phase,context,current)
        assert a.tolist()==[0] and fixture.stage.tolist()==[4]
        assert float(terms[0,3])>=9.8
        fixture.arm.reset(phase,fixture.initial_q[None])
        a,_=fixture.task_finish(action,phase,(fixture.stage.clone(),fixture.kinematics()[1]),current)
        assert a.tolist()==[5]
    else:
        fixture.phase.fill_(True)
        fixture.grasped.fill_(True)
        fixture.hold.fill_(2.)
        fixture.object_pose[:,0]=fixture.guide[:,0]+.16
        a,_=fixture.task_finish(action,phase,(fixture.stage.clone(),fixture.kinematics()[1]),current)
        assert a.tolist()==[5]
        # B's 1/15-second control period leaves a fractional final tick.
        timed=make_batch(4,device,TASK_MODE,SEED)
        before=timed.drive.time.clone()
        command=torch.zeros((4,6),device=device)
        command[:,0]=-1.
        _,_,_,_,_,info=timed.step(command)
        assert not bool((info['reason']!=0).any())
        torch.testing.assert_close(info['time']-before,torch.full_like(before,1/15),rtol=0,atol=1e-12)
    return dict(device=device,steps=16,checkpoint_replay=True,finite=True,task_fixture=True)
