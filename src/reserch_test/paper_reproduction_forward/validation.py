def validate_forward(device):
    env = make_batch(16, device, TASK_MODE, SEED)
    drive = env.drive
    action = env.tensor([[x, y, 0., 0.] for x, y in
                         [(-1.,1.), (-.5,0.), (0.,0.), (1.,0.)] * 4])
    active = torch.ones(16, dtype=torch.bool, device=device)
    speeds = []
    for _ in range(16):
        before = drive.velocity.clone()
        velocity, duration = drive.begin_control(action)
        assert bool(((velocity-before).abs() <= duration[:,None]*drive.accel+1e-12).all())
        for k in range(math.ceil(cfg.dt/cfg.arm_dt)):
            h = (duration-k*cfg.arm_dt).clamp(0.,cfg.arm_dt)
            drive.substep(velocity,h,active)
            speeds.append(drive.velocity.clone())
    history = torch.stack(speeds)
    assert bool((history[..., 0]>=0).all() and (history[..., 0]<=cfg.max_speed+1e-12).all())
    assert bool((history[:,0,0]==0).all() and (history[:,0,1]>0).all())
    assert bool((history[:,0,0]-history[:,0,1]*drive.track/2<0).all())
    torch.testing.assert_close(history[-1,:4,0], env.tensor([0.,.25,.5,1.])*cfg.max_speed)
    drive.reset(drive.pose, active)
    assert bool((drive.velocity==0).all())
    # Exercise the real environment with a partial timeout/reset.
    env.reset(seed=SEED)
    env.drive.time[:4]=cfg.duration-cfg.dt*.5
    _,_,term,trunc,_,info=env.step(action)
    assert bool(trunc[:4].all() and not (term|trunc)[4:].any())
    assert bool((info['negative_speed_substeps']==0).all())
    assert bool((env.drive.velocity[:4]==0).all())
    return dict(steps=len(speeds), partial_reset=True, pivot_and_reverse_wheel=True)


def verify_backend(backend, device, lanes=16, steps=12):
    a=make_batch(lanes,device,TASK_MODE,SEED)
    b=make_batch(lanes,device,TASK_MODE,SEED)
    for env in (a,b):
        env.drive.time[:lanes//2]=cfg.duration-cfg.dt*.5
    enable_backend(b,backend)
    driver=torch.Generator(device=device).manual_seed(SEED+1)
    for step in range(steps):
        action=torch.rand((lanes,4),generator=driver,device=device)*2-1
        if step==steps//2:
            # Both recurrent states remain in their original buffers, including
            # the slots captured by CUDA Graph.
            for env in (a,b):
                env.drive.time[:lanes//2].fill_(cfg.duration-cfg.dt*.5)
        expected=a.step(action,record_fault=True)
        actual=b.step(action,record_fault=True)
        for x,y in zip(expected[:5],actual[:5]):
            torch.testing.assert_close(x,y,rtol=0,atol=1e-8)
        for key in ('velocity','joints','opening','object_pose','reason',
                    'new_normal_grasp','reset_failed','negative_speed_substeps'):
            torch.testing.assert_close(expected[-1][key],actual[-1][key],rtol=0,atol=1e-8)
        for (ao,ak),(bo,bk) in zip(state_slots(a),state_slots(b)):
            torch.testing.assert_close(getattr(ao,ak),getattr(bo,bk),rtol=0,atol=1e-8)
        torch.testing.assert_close(a.generator.get_state(),b.generator.get_state())
    if backend=='FUSED':
        shape=(37,lanes)
        vals=[torch.rand(shape,generator=driver,device=device) for _ in range(5)]
        store=dict(zip(('reward','value','next_value','terminated','truncated'),vals))
        store['terminated']=vals[3]<.1
        store['truncated']=vals[4]<.1
        e=gae(*store.values(),.99,.95)
        f=triton_gae(store,.99,.95)
        for x,y in zip(e,f):
            torch.testing.assert_close(x,y,rtol=1e-6,atol=2e-6)
    from dataclasses import replace
    short=replace(standard_ppo(),steps=4,batch=8,epochs=1)
    def make():
        return LoggedTrainer(PPOEnvironment(make_batch(2,device,TASK_MODE,SEED)),
                             short,device,SEED)
    left,right=make(),make()
    storage,adv,ret,_=left.collect()
    enable_optimizer(right,backend)
    rng=torch.cuda.get_rng_state(device)
    expected=left.update(storage,adv,ret)
    torch.cuda.set_rng_state(rng,device)
    actual=right.update(storage,adv,ret)
    torch.testing.assert_close(expected,actual,rtol=2e-4,atol=2e-6)
    for p,q in zip(left.policy.parameters(),right.policy.parameters()):
        torch.testing.assert_close(p,q,rtol=2e-4,atol=2e-6)
    return dict(lanes=lanes,steps=steps,timeout_resets=True,backend=backend,
                fixed_rollout_optimizer=True)


def choose_execution(ctx):
    device=ctx['DEVICE']
    requested=ctx['BACKEND']
    selected=ctx['TRAINING_PRESET']
    if requested not in ('AUTO','EAGER','COMPILE','CUDA_GRAPH','FUSED'):
        raise ValueError(f'Unknown BACKEND: {requested}')
    if not torch.cuda.is_available() or torch.device(device).type!='cuda':
        raise RuntimeError('このNotebookの本学習と性能比較にはCUDAが必要です')
    if ctx['RESUME_TRAINING']:
        saved=torch.load(ctx['CHECKPOINT_PATH'],map_location='cpu',weights_only=True)
        if saved['mode']!=ctx['TASK_MODE']:
            raise ValueError('Checkpoint is for a different task')
        if requested=='AUTO':
            requested=saved.get('backend','EAGER')
        elif requested!=saved.get('backend','EAGER'):
            raise ValueError('Resume with the checkpoint backend')
        if selected=='AUTO_FAST':
            selected=saved['rollout_settings']['training_preset']
    backends=('EAGER','CUDA_GRAPH','COMPILE','FUSED') if requested=='AUTO' else (requested,)
    presets=('STANDARD','FAST','THROUGHPUT') if selected=='AUTO_FAST' else (selected,)
    # Compilation and first capture are reported separately from steady timing.
    rows=[]
    for backend in backends:
        try:
            if backend=='FUSED' and triton is None:
                raise RuntimeError('Triton unavailable')
            setup=perf_counter()
            verification=verify_backend(backend,device)
            verified_seconds=perf_counter()-setup
        except (RuntimeError, AssertionError, ImportError) as exc:
            rows.append(dict(backend=backend,error=repr(exc)))
            if requested!='AUTO':
                raise
            continue
        for preset in presets:
            try:
                row=benchmark_forward(ctx,backend,preset,screen=True) if (
                    ctx['RUN_SHORT_BENCHMARK'] or len(backends)>1 or len(presets)>1) else {}
                rows.append(dict(row,backend=backend,preset=preset,verification=verification,
                                 verification_seconds=verified_seconds))
            except (RuntimeError, AssertionError, ImportError) as exc:
                rows.append(dict(backend=backend,preset=preset,error=repr(exc)))
                if requested!='AUTO' and len(presets)==1:
                    raise
            finally:
                torch.cuda.empty_cache()
    valid=[r for r in rows if 'error' not in r]
    if not valid:
        raise RuntimeError(f'No CUDA configuration passed: {rows}')
    valid.sort(key=lambda r:r.get('training_tps',0),reverse=True)
    best=valid[0]
    if ctx['RUN_SHORT_BENCHMARK']:
        for candidate in valid:
            try:
                measured=benchmark_forward(ctx,candidate['backend'],candidate['preset'],screen=False)
                rows.append(dict(measured,backend=candidate['backend'],preset=candidate['preset']))
                best=candidate
                break
            except (RuntimeError,AssertionError,ImportError) as exc:
                rows.append(dict(backend=candidate['backend'],preset=candidate['preset'],
                                 screen=False,error=repr(exc)))
        else:
            raise RuntimeError(f'No configuration completed a full rollout: {rows}')
    ctx['TRAINING_PRESET']=best['preset']
    ctx['SELECTED_BACKEND']=best['backend']
    lanes,ppo=preset_settings(best['preset'])
    print(json.dumps(dict(backend=best['backend'],preset=best['preset'],lanes=lanes,ppo=vars(ppo))))
    return rows


def benchmark_forward(ctx, backend, preset, *, screen):
    from statistics import median
    from dataclasses import replace
    device=ctx['DEVICE']
    n,settings=preset_settings(preset)
    if screen:
        settings=replace(settings,steps=min(8,settings.steps))
    env=ctx['make_batch'](n,device,ctx['TASK_MODE'],ctx['SEED'])
    trainer=LoggedTrainer(PPOEnvironment(env),settings,device,ctx['SEED'])
    enable_backend(env,backend)
    enable_optimizer(trainer,backend)
    def measure():
        trainer.env.begin_rollout()
        sync(device)
        start=perf_counter()
        storage,adv,ret,_=trainer.collect()
        sync(device)
        collected=perf_counter()
        if bool(trainer.env.fault_code.any()) or not all(
                bool(x.isfinite().all()) for x in (*storage.values(),adv,ret)):
            raise RuntimeError('Invalid environment rollout during benchmark')
        t0=perf_counter()
        metrics=trainer.update(storage,adv,ret)
        sync(device)
        update=perf_counter()-t0
        if not bool(metrics.isfinite().all()):
            raise RuntimeError('Nonfinite optimizer metrics during benchmark')
        return collected-start,update
    cold=sum(measure())
    torch.cuda.reset_peak_memory_stats(device)
    samples=[measure(),measure()]
    collect=median(s[0] for s in samples)
    update=median(s[1] for s in samples)
    tps=n*settings.steps/(collect+update)
    return dict(screen=screen,cold_rollout_s=cold,collect_s=collect,update_s=update,
                collect_tps=n*settings.steps/collect,training_tps=tps,samples=samples,
                estimated_seconds=None if screen else {str(k):k/tps for k in (3_000_000,10_000_000,30_000_000)},
                peak_bytes=torch.cuda.max_memory_allocated(device),
                config=vars(settings),**rollout_settings(trainer))
