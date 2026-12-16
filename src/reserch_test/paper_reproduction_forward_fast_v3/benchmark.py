"""Stage graph verification, then scale without promoting experimental layouts."""
from statistics import median

GRAPH_BACKENDS=('CUDA_GRAPH','COMPILE_GRAPH','FULL_GRAPH')
V2_REFERENCE=dict(EAGER=1790.97,COMPILE=1968.54,FUSED=1919.23)
SCALE_PRESETS=('THROUGHPUT','THROUGHPUT2048','THROUGHPUT4096',
               'THROUGHPUT8192','THROUGHPUT16384')
BENCH_ERRORS=(RuntimeError,AssertionError,ImportError,OSError,AttributeError)
BENCH_PHASES=('verification','screen','scaling','full_rollout')


def budget_layout(preset,budget):
    n,conf=preset_settings(preset)
    rollout=n*conf.steps
    updates=math.ceil(rollout/conf.batch)*conf.epochs
    rounds=math.ceil(budget/rollout)
    return dict(training_lanes=n,training_steps=conf.steps,
                training_rollout_size=rollout,training_minibatch=conf.batch,
                training_epochs=conf.epochs,training_gae_lambda=conf.gae,
                planned_budget=budget,actual_transitions_at_boundary=rounds*rollout,
                rollout_updates_at_budget=rounds,optimizer_updates_at_budget=rounds*updates,
                automatically_eligible=n<=1024)


def choose_execution(ctx):
    log_dir=ctx['VALIDATION_LOG_DIR']
    device=ctx['DEVICE']
    requested=ctx['BACKEND']
    preset=ctx['TRAINING_PRESET']
    auto_preset=preset=='AUTO_FAST'
    if requested not in ('AUTO','EAGER','COMPILE','FUSED',*GRAPH_BACKENDS):
        raise ValueError(f'Unknown backend {requested}')
    if torch.device(device).type!='cuda' or not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this benchmark')
    if ctx['RESUME_TRAINING']:
        saved=torch.load(ctx['CHECKPOINT_PATH'],map_location='cpu',weights_only=True)
        if saved['mode']!=ctx['TASK_MODE']:
            raise ValueError('Checkpoint task differs')
        if requested=='AUTO':
            requested=saved['backend']
        elif requested!=saved['backend']:
            raise ValueError('Checkpoint backend differs')
        if auto_preset:
            preset=saved['rollout_settings']['training_preset']
            auto_preset=False

    rows=[dict(phase='historical_v2',backend=k,training_tps=v,preset='THROUGHPUT',
               source='C_IR_AUTO_FORWARD_THROUGHPUT_20261216_205334_370366/execution.json')
          for k,v in V2_REFERENCE.items()]
    def append(row):
        rows.append(row)
        (log_dir/'performance_and_validation.json').write_text(json.dumps(rows,indent=2))
        return row

    def validate_one(backend):
        try:
            if backend in ('FUSED','FULL_GRAPH') and triton is None:
                raise RuntimeError('Triton unavailable')
            started=perf_counter()
            detail=verify_backend(backend,device,log_dir=log_dir)
            (log_dir/f'{backend}_validation.json').write_text(json.dumps(detail,indent=2))
            append(dict(phase='verification',backend=backend,seconds=perf_counter()-started,
                        validation=detail))
            return True
        except BENCH_ERRORS as exc:
            append(record_failure(log_dir,backend,'verification',exc))
            if requested!='AUTO':
                raise
            return False

    def measure(backend,name,phase):
        try:
            result=benchmark_forward(ctx,backend,name,screen=phase!='full_rollout')
            return append(dict(result,phase=phase,backend=backend,preset=name,
                               **budget_layout(name,ctx['TOTAL_TIMESTEPS'])))
        except BENCH_ERRORS as exc:
            append(record_failure(log_dir,backend,phase,exc,preset=name))
            if requested!='AUTO' and phase!='scaling':
                raise
            return None
        finally:
            torch.cuda.empty_cache()

    backends=(*GRAPH_BACKENDS,'COMPILE') if requested=='AUTO' else (requested,)
    validated=[backend for backend in backends if validate_one(backend)]
    if not validated and requested=='AUTO' and validate_one('EAGER'):
        validated=['EAGER']
    if not validated:
        raise RuntimeError(f'No verified CUDA backend. See {log_dir}')

    default='THROUGHPUT' if auto_preset else preset
    if not ctx['RUN_SHORT_BENCHMARK']:
        if requested=='AUTO' or auto_preset:
            raise ValueError('Select explicit BACKEND and TRAINING_PRESET to skip the benchmark')
        ctx['SELECTED_BACKEND']=validated[0]
        ctx['TRAINING_PRESET']=default
        return rows

    screened=[row for backend in validated if (row:=measure(backend,default,'screen'))]
    if not screened:
        raise RuntimeError(f'No CUDA candidate completed the screen. See {log_dir}')
    ranked=sorted(screened,key=lambda r:r['training_tps'],reverse=True)

    if auto_preset and ctx['BENCHMARK_LARGE_PRESETS']:
        # Scale one verified graph path, or the fastest remaining path if all graphs failed.
        candidate=next((r for r in ranked if r['backend'] in GRAPH_BACKENDS),ranked[0])
        previous=candidate['training_tps']
        low_gain=0
        for name in SCALE_PRESETS[1:]:
            result=measure(candidate['backend'],name,'scaling')
            if result is None:
                append(dict(phase='scaling_stop',preset=name,reason='candidate_failed'))
                break
            gain=result['training_tps']/previous-1
            low_gain=low_gain+1 if gain<.05 else 0
            previous=result['training_tps']
            if low_gain>=2 or result['gpu_memory_fraction']>=.70 or result['first_collection_s']>=120:
                append(dict(phase='scaling_stop',preset=name,reason='saturation_memory_or_setup_limit'))
                break

    # Scaling measurements above 1024 lanes are never an automatic training finalist.
    finalists=[]
    for candidate in ranked:
        result=measure(candidate['backend'],candidate['preset'],'full_rollout')
        if result is not None:
            finalists.append(result)
        if len(finalists)>=ctx['FULL_ROLLOUT_FINALISTS']:
            break
    if not finalists:
        raise RuntimeError(f'No candidate completed a normal rollout. See {log_dir}')
    winner=max(finalists,key=lambda r:r['training_tps'])
    ctx['TRAINING_PRESET']=winner['preset']
    ctx['SELECTED_BACKEND']=winner['backend']
    append(dict(phase='selected',backend=winner['backend'],preset=winner['preset'],
                training_tps=winner['training_tps'],
                **budget_layout(winner['preset'],ctx['TOTAL_TIMESTEPS'])))
    print(json.dumps(rows[-1],ensure_ascii=False))
    return rows


def profile_forward_components(ctx,folder):
    """Dependency-preserving raw trace of the physics components on CUDA."""
    from functools import wraps
    from torch.profiler import ProfilerActivity,profile,record_function
    env=ctx['make_batch'](64,ctx['DEVICE'],ctx['TASK_MODE'],ctx['SEED'])
    parts=((env,'step','environment_step'),(env,'kinematics','fk'),
           (env.arm,'target','fk_jacobian_dls'),(env.arm,'step','arm_constraint_and_brake'),
           (env.drive,'substep','base_integration_and_sat'),(env.sweep,'audit','finger_sweep'),
           (env,'clearance','clearance'),(env,'reset_candidates','reset_kinematics_and_sat'))
    def instrument(original,label):
        @wraps(original)
        def wrapped(*args,**kwargs):
            with record_function(label):
                return original(*args,**kwargs)
        return wrapped
    for obj,key,label in parts:
        setattr(obj,key,instrument(getattr(obj,key),label))
    action=torch.zeros((64,4),device=env.device)
    env.step(action)
    sync(env.device)
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True) as profiler:
        for _ in range(3):
            env.step(action)
        sync(env.device)
    path=folder/'eager_physics_chrome_trace.json'
    profiler.export_chrome_trace(str(path))
    return dict(trace=path.name,backend='EAGER',lanes=64,steps=3)
