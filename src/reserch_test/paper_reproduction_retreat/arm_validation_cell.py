if RUN_EQUIVALENCE_TESTS:
    from single_pickplace.rl.gpu_certificate import DeviceArmCertifier

    def validate_arm(device):
        env=make_reference('C_ORIGINAL')
        env.reset(seed=42)
        ref=env.e.arm
        checker=DeviceArmCertifier(ref,device,compile_checks=False)
        u=torch.tensor(ref.reference.q,device=device,dtype=torch.float64)[None]
        kin=ArmKinematics(ARM_MODEL_DATA).to(device)
        arm=BatchedArm(kin,checker,u)
        zero=torch.zeros_like(u)
        full,qd,qdd,valid=height_motion(u,zero,zero,checker)
        np.testing.assert_allclose(full.cpu(),ref.q[None],atol=1e-11,rtol=0)
        assert bool(valid.all()) and not bool(qd.any()) and not bool(qdd.any())
        target=u+u.new_tensor([[.01,0.,0.]])
        accepted,unresolved=arm.propose(target,torch.ones(1,dtype=torch.bool,device=device),node_budget=3)
        assert bool(accepted[0]) and not bool(unresolved[0])
        ref.step(target[0].cpu().numpy(),.02)
        q,qd,qdd,valid=arm.advance(u.new_tensor([.02]),torch.ones(1,dtype=torch.bool,device=device))
        for ours,theirs in ((q,ref.q),(qd,ref.qd),(qdd,ref.qdd)):
            np.testing.assert_allclose(ours.cpu(),theirs[None],atol=1e-10,rtol=0)
        env.reset(seed=42)
        e,d=env.e,env.e.drive
        arm=BatchedArm(kin,DeviceArmCertifier(e.arm,device,compile_checks=False),u)
        t=lambda x: torch.as_tensor(np.asarray(x),dtype=torch.float64,device=device)
        local=[(xy-d.base_pose[:2])@rotation(d.base_pose[2])
               for xy in e.robot.collision_footprints().values()]
        config=DriveConfig(**{k:getattr(e.c,k) for k in DriveConfig.__annotations__})
        drive=BatchedDrive(t([d.base_pose]),t(local),t([table.polygon() for table in e.tables]),
            axle_offset=t(d.axle_offset),heading_offset=d.heading_offset,track=d.track,
            wheel_signs=t(list(d.wheel_signs.values())),wheel_radius=d.wheel_radius,config=config)
        motion=MotionBatch(drive,arm,node_budget=3)
        action=t([[.2,.1,0.,0.,-1.]])
        actual=motion.step(action,torch.ones(1,dtype=torch.bool,device=device))
        env.step(action[0].cpu().numpy())
        assert not bool(actual.unresolved[0]) and not bool(actual.collision_parts.any())
        np.testing.assert_allclose(actual.base.cpu(),e.drive.base_pose[None],rtol=0,atol=1e-12)
        np.testing.assert_allclose(actual.ee.cpu(),e.state()[1][None],rtol=0,atol=1e-10)
        env.close()
        return {'ordinary_small_swivel_reference_match':True,'joined_control_step_match':True}

    validation['arm_cpu']=validate_arm('cpu')
    if torch.cuda.is_available():
        validation['arm_cuda']=validate_arm(DEVICE)
