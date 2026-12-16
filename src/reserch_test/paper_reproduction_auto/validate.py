def validate(device):
    from dataclasses import replace
    from tempfile import TemporaryDirectory

    env=make_batch(1,device,TASK_MODE,SEED)
    action=env.tensor([[0.,0.,0.,0.]])
    obs,_,term,trunc,_,info=env.step(action)
    assert obs.shape==(1,16) and env.action_space.shape==(4,)
    assert not bool((term|trunc).any()) and not bool(info['held'][0])
    assert abs(float(info['opening'][0])-cfg.opening)<1e-12

    # The front/side audit still receives the original swept geometry.
    def audit(old,new):
        dtype=env.opening
        flags=torch.tensor([False],device=device)
        return env.sweep.audit(env.tensor([old]),torch.zeros_like(dtype),env.tensor([new]),
                               torch.zeros_like(dtype),env.opening,flags,flags,~flags)
    entry,_,hit,_=audit((.056,0.),(.052,0.))
    assert bool(entry[0]) and not bool(hit[0])
    entry,_,hit,_=audit((0.,.075),(0.,.018))
    assert bool(hit[0]) and not bool(entry[0])

    front=make_batch(1,device,TASK_MODE,SEED)
    u=front.tensor([cfg.initial_arm])
    front.arm.reset(torch.tensor([True],device=device),u)
    transform,_,_=front.arm.forward_kinematics()
    u[:,0]=torch.atan2(transform[:,1,0],transform[:,0,0])-front.drive.heading_offset
    front.arm.reset(torch.tensor([True],device=device),u)
    _,ee,yaw,_=front.kinematics()
    front.object_pose=torch.cat((ee+rotate(yaw,front.tensor([[.056,0.]])),yaw[:,None]),-1)
    _,_,t0,t1,_,event=front.step(front.tensor([[1.,0.,0.,0.]]))
    assert not bool((t0|t1)[0])
    assert int(event['automatic_closure_starts'][0])==1
    assert float(event['opening'][0])<cfg.opening and not bool(event['held'][0])

    # Start from a legal post-entry pose and let the actual substep close.
    env.reset(seed=SEED)
    _,ee,yaw,_=env.kinematics()
    env.object_pose=torch.cat((ee,yaw[:,None]),-1)
    # Mark a previous legal entry. The first grip update must travel before capture.
    env.entry[:]=True
    _,_,term,trunc,_,info=env.step(action)
    assert not bool((term|trunc).any()) and not bool(info['held'][0])
    assert float(info['opening'][0])<cfg.opening
    for _ in range(3):
        _,_,term,trunc,_,info=env.step(action)
        if bool(info['held'][0]):
            break
    assert bool(info['held'][0]) and not bool((term|trunc).any())
    pose=env.attached_pose.clone()
    _,_,term,trunc,_,info=env.step(env.tensor([[-.5,0.,0.,0.]]))
    assert bool(info['held'][0]) and int(info['reason'][0])!=4
    _,ee,yaw,_=env.kinematics()
    torch.testing.assert_close(info['object_pose'][:,:2],ee+rotate(yaw,pose[:,:2]),atol=1e-10,rtol=0)
    env.grasp_base[0,0]+=1.
    _,_,term,trunc,_,info=env.step(action)
    assert bool(term[0]) and not bool(trunc[0]) and int(info['reason'][0])==5
    assert not bool(env.grasped[0]) and abs(float(env.opening[0])-cfg.opening)<1e-12

    escaped=make_batch(1,device,TASK_MODE,SEED)
    _,ee,yaw,_=escaped.kinematics()
    escaped.object_pose=torch.cat((ee+rotate(yaw,escaped.tensor([[.15,0.]])),yaw[:,None]),-1)
    escaped.opening[:]=.065
    escaped.entry[:]=True
    _,_,_,_,_,info=escaped.step(action)
    assert not bool(info['grasped'][0]) and float(info['opening'][0])>.065

    collision=make_batch(1,device,TASK_MODE,SEED)
    collision.drive.pose[0,:2]=collision.tensor(cfg.table_pose[:2])
    _,_,term,_,_,info=collision.step(action)
    assert bool(term[0]) and int(info['reason'][0])==1

    penetration=make_batch(1,device,TASK_MODE,SEED)
    _,ee,yaw,_=penetration.kinematics()
    side=cfg.opening/2+cfg.finger_thickness/2
    obj_xy=ee+rotate(yaw,penetration.tensor([[0.,side]]))
    penetration.object_pose=torch.cat((obj_xy,yaw[:,None]),-1)
    _,_,term,_,_,info=penetration.step(action)
    assert bool(term[0]) and int(info['reason'][0])==2 and not bool(info['grasped'][0])

    settings=replace(standard_ppo(),steps=4,batch=8,epochs=1)
    trainer=LoggedTrainer(PPOEnvironment(make_batch(2,device,TASK_MODE,SEED)),settings,device,SEED)
    trainer.env.begin_rollout()
    storage,adv,returns,_=trainer.collect()
    assert storage['action'].shape==(4,2,4)
    assert all(bool(t.isfinite().all()) for t in (*storage.values(),adv,returns))
    assert not bool(trainer.env.fault_code.any())
    assert bool(trainer.update(storage,adv,returns).isfinite().all())
    with TemporaryDirectory() as d:
        path=Path(d)/'auto_smoke.pt'
        checkpoint(trainer,path)
        expected,_,_,_=trainer.collect()
        restored=LoggedTrainer(PPOEnvironment(make_batch(2,device,TASK_MODE,SEED)),settings,device,SEED)
        load_checkpoint(restored,path)
        actual,_,_,_=restored.collect()
        for k in expected:
            torch.testing.assert_close(expected[k],actual[k],rtol=0,atol=1e-8)
    return dict(device=device,smoke_transitions=8,checkpoint_replay=True,gripper_fixtures=True)
