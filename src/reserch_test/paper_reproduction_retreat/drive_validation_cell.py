def validate_drive(device='cpu'):
    from single_pickplace.manipulator_environment import motion_collisions, rotation

    env=make_reference('C_ORIGINAL')
    env.reset(seed=42)
    e=env.e
    d,c=e.drive,e.c
    ts=lambda x: torch.as_tensor(np.asarray(x),dtype=torch.float64,device=device)
    local={k:(p-d.base_pose[:2])@rotation(d.base_pose[2])
           for k,p in e.robot.collision_footprints().items()}
    names=list(local)
    tables=ts([t.polygon() for t in e.tables])
    config=DriveConfig(**{k:getattr(c,k) for k in DriveConfig.__annotations__})
    rng=np.random.default_rng(92)
    pose=np.vstack((d.base_pose,e.scene.table.pose,rng.uniform(-1.5,1.5,(254,3))))
    commands=rng.uniform(-1,1,(256,2))
    commands[:2]=[[1.,.8],[.99,-.7]]
    max_error=0.
    try:
        for n in (1,16,64,256):
            drive=BatchedDrive(ts(pose[:n]),ts(list(local.values())),tables,
                axle_offset=ts(d.axle_offset),heading_offset=d.heading_offset,track=d.track,
                wheel_signs=ts(list(d.wheel_signs.values())),wheel_radius=d.wheel_radius,
                config=config)
            motion,duration=drive.begin_control(ts(commands[:n]))
            available=torch.ones(n,dtype=torch.bool,device=device)
            dt=duration.clamp_max(c.arm_dt)
            parts,_,_=drive.substep(motion,dt,available)
            for i in range(n):
                d.reset(pose[i]);e.sync()
                applied=np.clip(commands[i]*[c.max_speed,c.max_yaw_rate],
                    -np.array([c.acceleration,c.angular_acceleration])*c.dt,
                    np.array([c.acceleration,c.angular_acceleration])*c.dt)
                hit=motion_collisions(e.robot,d,e.scene,*applied,c.arm_dt,max_translation=.01,max_rotation=.01)
                expected,wheels=d.predict(*applied,c.arm_dt)
                np.testing.assert_array_equal(parts[i].cpu(),[name in hit['parts'] for name in names])
                err=max(np.max(np.abs(expected-drive.pose[i].cpu().numpy())),
                        np.max(np.abs(list(wheels.values())-drive.wheels[i].cpu().numpy())))
                max_error=max(max_error,float(err))
            saved=drive.pose.clone()
            mask=torch.arange(n,device=device)==0
            drive.reset(ts(pose[:n])+1.,mask)
            torch.testing.assert_close(drive.pose[1:],saved[1:],atol=0.,rtol=0.)
        assert max_error<1e-12
        return dict(max_state_abs_error=max_error,batched_sizes=[1,16,64,256],collision_mismatches=0)
    finally:
        env.close()


if RUN_EQUIVALENCE_TESTS:
    validation['drive_cpu']=validate_drive()
    if torch.cuda.is_available():
        validation['drive_cuda']=validate_drive(DEVICE)
