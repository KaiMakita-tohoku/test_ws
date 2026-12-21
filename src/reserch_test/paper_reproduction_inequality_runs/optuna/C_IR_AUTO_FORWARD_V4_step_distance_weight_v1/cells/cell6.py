"""Named tensor comparisons and durable CUDA failure reports."""
import traceback

# Position, velocity and acceleration differ by one and two divisions by dt.
# Keep events exact. Physical constraint violation budgets are checked separately.
def comparison_budget(name, tensor):
    if not tensor.is_floating_point():
        return 0., 0.
    if 'parameter' in name:
        return 2e-6, 2e-4
    if 'arm.acceleration' in name:
        return 1e-7, 1e-8
    if name.endswith('arm.velocity'):
        return 2e-9, 1e-9
    if tensor.dtype==torch.float32:
        return 2e-6, 1e-6
    return 1e-8, 0.


class NamedComparison:
    def __init__(self, backend, folder):
        self.backend=backend
        self.folder=Path(folder)
        self.peaks={}
        self.context={}

    def close(self,name,ref,actual):
        atol,rtol=comparison_budget(name,ref)
        detail=dict(name=name,dtype=str(ref.dtype),shape=list(ref.shape),atol=atol,rtol=rtol)
        if ref.is_floating_point() and ref.shape==actual.shape:
            delta=torch.where(ref==actual,0.,(ref-actual).abs())
            relative_floor=max(atol,torch.finfo(ref.dtype).eps)
            near_zero=ref.abs()<=relative_floor
            ratio=torch.where(near_zero,0.,delta/ref.abs().clamp_min(relative_floor))
            if ref.numel():
                maxima=torch.stack((delta.amax(),ratio.amax(),
                    torch.where(near_zero,delta,0.).amax())).detach().cpu().tolist()
                detail.update(max_absolute_error=maxima[0],max_relative_error=maxima[1],
                              near_zero_max_absolute_error=maxima[2],relative_floor=relative_floor,
                              near_zero_count=int(near_zero.sum()))
                previous=self.peaks.get(name)
                if previous is None or maxima[0]>previous['max_absolute_error']:
                    self.peaks[name]=detail.copy()
        try:
            torch.testing.assert_close(actual,ref,rtol=rtol,atol=atol)
        except AssertionError as exc:
            if ref.shape==actual.shape:
                equal=(torch.isclose(ref,actual,rtol=rtol,atol=atol)
                       if ref.is_floating_point() else ref==actual)
                indexes=(~equal).nonzero()[:32]
                detail['indices']=indexes.cpu().tolist()
                if indexes.numel() and ref.ndim:
                    where=tuple(indexes.T)
                    detail.update(reference=ref[where].cpu().tolist(),actual=actual[where].cpu().tolist())
                elif ref.ndim==0:
                    detail.update(reference=ref.item(),actual=actual.item())
            self.folder.mkdir(parents=True,exist_ok=True)
            path=self.folder/f'{self.backend}_comparison.pt'
            torch.save(dict(detail=detail,reference=clone_tree(ref.cpu()),actual=clone_tree(actual.cpu()),
                            context=self.context),path)
            raise AssertionError(f'{name}: {detail}; replay={path.name}') from exc


def record_failure(folder,backend,phase,exc,*,preset=None):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    name='_'.join(x for x in (backend,preset,phase) if x is not None)
    path=folder/f'{name}.traceback.txt'
    stack=''.join(traceback.format_exception(type(exc),exc,exc.__traceback__))
    path.write_text(stack)
    return dict(backend=backend,preset=preset,phase=phase,error=repr(exc),traceback=stack,traceback_file=path.name)


def assert_physical_limits(env,extras):
    # These are numerical residual bounds, not relaxed limits in the simulator.
    limits=env.opening.new_tensor((1e-9,1e-9,1e-8))
    if bool((extras['arm_errors']>limits).any()):
        raise AssertionError(f'Arm constraint residual: {extras["arm_errors"].cpu().tolist()}')
    if bool(extras['negative_speed_substeps'].any()):
        raise AssertionError('Negative substep speed')
    if bool((env.drive.velocity[:,0]>env.c.max_speed+1e-12).any()):
        raise AssertionError('Maximum base velocity exceeded')


def diagnostic_cpu_state(env):
    return {group:{key:val.detach().cpu() for key,val in row.items()}
            for group,row in capture(env).items()}


def save_validation_replay(folder,backend,step,states,action,**extra):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    torch.save(dict(step=step,backend=backend,states=[{g:{k:x.cpu() for k,x in row.items()}
        for g,row in state.items()} for state in states],action=action.cpu(),
        **{name:x.cpu() for name,x in extra.items()}),folder/f'{backend}_replay.pt')


def compare_physics_step(check,a,b,expected,actual):
    for name,x,y in zip(('observation','reward','terminated','truncated','terminal_observation'),
                        expected[:5],actual[:5]):
        check.close('step.'+name,x,y)
    for key in ('base','velocity','ee','joints','opening','object_pose','reason','phase',
                'held','new_normal_grasp','reset_failed','negative_speed_substeps','arm_counts'):
        check.close('step.'+key,expected[-1][key],actual[-1][key])
    if 'entry_before_reset' in expected[-1]:
        check.close('step.entry_before_reset',expected[-1]['entry_before_reset'],actual[-1]['entry_before_reset'])
    original,optimized=capture(a),capture(b)
    for group,values in original.items():
        for key,x in values.items():
            check.close(group+'.'+key,x,optimized[group][key])
    check.close('reset_rng',a.generator.get_state(),b.generator.get_state())
    assert_physical_limits(a,expected[-1])
    assert_physical_limits(b,actual[-1])


def capture_transfer_audit(env):
    """Report Python-visible host transfers during one representative uncaptured step."""
    from torch.utils._python_dispatch import TorchDispatchMode
    copies=[]
    class Transfers(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs=kwargs or {}
            if func in (torch.ops.aten._to_copy.default,torch.ops.aten.copy_.default):
                if func==torch.ops.aten._to_copy.default:
                    src=args[0]
                    dst=kwargs.get('device')
                else:
                    src=args[1]
                    dst=args[0].device
                if isinstance(src,torch.Tensor) and src.device.type=='cpu' and dst is not None and torch.device(dst).type=='cuda':
                    copies.append(dict(operator=str(func),shape=list(src.shape),
                                       stack=''.join(traceback.format_stack(limit=16))))
            return func(*args,**kwargs)
    action=torch.zeros((env.num_envs,4),device=env.device)
    env.drive.time[:env.num_envs//2].fill_(env.c.duration-env.c.dt*.5)
    with Transfers():
        env.step(action,record_fault=True)
    return copies

def validate(device):
    from dataclasses import replace
    from tempfile import TemporaryDirectory

    v1_mode='C_IR_AUTO_FORWARD'  # entry-rule fixtures; the v2 rules: validate_auto_v2
    env=make_batch(1,device,v1_mode,SEED)
    action=env.tensor([[-1.,0.,0.,0.]])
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

    front=make_batch(1,device,v1_mode,SEED)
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

    escaped=make_batch(1,device,v1_mode,SEED)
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


def verify_backend(backend, device, lanes=16, steps=12, *, log_dir):
    check=NamedComparison(backend,log_dir)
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
        prior=(capture(a),capture(b))
        try:
            expected=a.step(action,record_fault=True)
            actual=b.step(action,record_fault=True)
        except Exception:
            save_validation_replay(log_dir,backend,step,prior,action)
            raise
        try:
            compare_physics_step(check,a,b,expected,actual)
        except (AssertionError,RuntimeError):
            save_validation_replay(log_dir,backend,step,prior,action)
            raise

    if backend in GRAPH_BACKENDS:
        graph= b.step if backend!='FULL_GRAPH' else None
        if graph is not None and graph.graph is None:
            raise AssertionError('Expected a captured step graph after parity replay')
    if backend in ('FUSED','FULL_GRAPH'):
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
    check.close('ppo.parameter_update_metrics',expected,actual)
    for (name,p),q in zip(left.policy.named_parameters(),right.policy.parameters()):
        check.close('ppo.parameter.'+name,p,q)
    rollout_check=dict(rollout=verify_full_rollout(device,check), physics=verify_physics_kernels(device)) if backend=='FULL_GRAPH' else None
    if backend in GRAPH_BACKENDS:
        from tempfile import TemporaryDirectory
        checkpoint_test=make()
        enable_backend(checkpoint_test.env.env,backend)
        checkpoint_test.collect()
        with TemporaryDirectory() as folder:
            path=Path(folder)/'graph_resume.pt'
            checkpoint(checkpoint_test,path)
            checkpoint_test.env.begin_rollout()
            expected={k:x.clone() for k,x in checkpoint_test.collect()[0].items()}
            restored=make()
            load_checkpoint(restored,path)
            enable_backend(restored.env.env,backend)
            restored.env.begin_rollout()
            actual=restored.collect()[0]
            for name in expected:
                check.close('checkpoint.'+name,expected[name],actual[name])
            check.close('checkpoint.reset_rng',checkpoint_test.env.env.generator.get_state(),
                        restored.env.env.generator.get_state())
    return dict(lanes=lanes,steps=steps,timeout_resets=True,backend=backend,rollout_graph=rollout_check,
                fixed_rollout_optimizer=True,continuous_error_peaks=check.peaks)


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


def training_layout_smoke(ctx):
    from dataclasses import replace
    n,config=preset_settings(ctx['TRAINING_PRESET'])
    smoke_config=replace(config,steps=4,epochs=1)
    device=ctx['DEVICE']
    backend=ctx['SELECTED_BACKEND']
    env=make_batch(n,device,ctx['TASK_MODE'],ctx['SEED'])
    trainer=LoggedTrainer(PPOEnvironment(env),smoke_config,device,ctx['SEED'])
    enable_backend(env,backend)
    enable_optimizer(trainer,backend)
    trainer.env.begin_rollout()
    storage,adv,ret,_=trainer.collect()
    if bool(trainer.env.fault_code.any()):
        trainer.env.save_fault(trainer,ctx['VALIDATION_LOG_DIR'],storage)
        raise RuntimeError('Environment fault during the training-layout smoke check')
    if not all(bool(x.isfinite().all()) for x in (*storage.values(),adv,ret)):
        raise RuntimeError('Nonfinite rollout during the training-layout smoke check')
    metrics=trainer.update(storage,adv,ret)
    if not bool(metrics.isfinite().all()):
        raise RuntimeError('Nonfinite PPO metrics during the training-layout smoke check')
    if not all(bool(p.isfinite().all()) for p in trainer.policy.parameters()):
        raise RuntimeError('Nonfinite model parameters during the training-layout smoke check')
    return dict(backend=backend,num_envs=n,steps=4,transitions=n*4,epochs=1,
                minibatch=smoke_config.batch,finite=True,environment_faults=0)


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
    first_collection,first_update=measure()
    graph_capture_seconds=(getattr(getattr(trainer,'rollout_graph',None),'capture_seconds',None)
                           or getattr(env.step,'capture_seconds',None))
    cold=first_collection+first_update
    torch.cuda.reset_peak_memory_stats(device)
    samples=[measure(),measure()]
    collect=median(s[0] for s in samples)
    update=median(s[1] for s in samples)
    tps=n*settings.steps/(collect+update)
    return dict(screen=screen,cold_rollout_s=cold,first_collection_s=first_collection,
                first_update_s=first_update,collection_graph_capture_s=graph_capture_seconds,
                collection_setup_overhead_s=max(0.,first_collection-collect-(graph_capture_seconds or 0.)),
                gpu_memory_fraction=torch.cuda.max_memory_allocated(device)/torch.cuda.get_device_properties(device).total_memory,collect_s=collect,update_s=update,
                collect_tps=n*settings.steps/collect,training_tps=tps,samples=samples,
                estimated_seconds=None if screen else {str(k):k/tps for k in (3_000_000,10_000_000,30_000_000)},
                peak_bytes=torch.cuda.max_memory_allocated(device),
                config=vars(settings),**rollout_settings(trainer))

def verify_full_rollout(device,check):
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
    for replay in range(3):
        a.trainer.env.begin_rollout()
        b.trainer.env.begin_rollout()
        action_noise=torch.randn(a.policy_noise.shape,device=device,generator=gen)
        reset_noise=torch.rand(a.reset_noise.shape,device=device,dtype=torch.float64,
                               generator=gen)*2-1
        check.context={'replay':replay}
        before=(capture(eager.env.env),capture(fast.env.env))
        expected,ea,er,_=a.collect(policy_noise=action_noise,reset_noise=reset_noise,capture=False)
        try:
            actual,aa,ar,_=b.collect(policy_noise=action_noise,reset_noise=reset_noise)
            for name in expected:
                check.close('rollout.'+name,expected[name],actual[name])
            for name,x,y in (('advantage',ea,aa),('return',er,ar),('observation',a.trainer.obs,b.trainer.obs)):
                check.close('rollout.'+name,x,y)
            for group,values in capture(eager.env.env).items():
                optimized=capture(fast.env.env)[group]
                for key,value in values.items():
                    check.close(group+'.'+key,value,optimized[key])
            for (ao,ak),(bo,bk) in zip(a.slots,b.slots):
                if ao is a.adapter:
                    check.close('diagnostics.'+ak,getattr(ao,ak),getattr(bo,bk))
        except Exception:
            save_validation_replay(check.folder,'FULL_GRAPH_rollout',replay,before,action_noise,
                                   reset_noise=reset_noise)
            raise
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
    full[0].zero_()
    first[0].zero_()
    tail[0].zero_()
    sequence=torch.cat((full[:,None,None].expand(-1,c,-1,-1),first[:,:,None],tail),2)
    v=sequence.diff(dim=2)/h[:,:,None,None]
    a=v.diff(dim=2)/h[:,:,None,None]
    expected=valid.all(-1)&(v.abs()<=2.+1e-9).all((2,3))&(a.abs()<=80.+1e-8).all((2,3))
    torch.testing.assert_close(certify_braking(full,first,tail,valid,h,2.,80.),expected)
    mask=torch.arange(n*c,device=device).reshape(n,c)%3!=0
    # Both storage widths exercise the same zero comparison and both output branches.
    def check_certificate(full,first,tail,valid,h,prevalid):
        return certify_braking(full,first,tail,valid,h,2.,80.,prevalid=prevalid)
    compiled=torch.compile(check_certificate,fullgraph=True,
                           options={'triton.cudagraphs':False})
    for dtype in (torch.bool,torch.uint8):
        flags=mask.to(dtype)
        torch.testing.assert_close(check_certificate(full,first,tail,valid,h,flags),expected&mask)
        torch.testing.assert_close(compiled(full,first,tail,valid,h,flags),expected&mask)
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


"""Stage comparisons using identical state, action and reset tapes."""
OBS_FIELDS=('ee_base_x_m','ee_base_y_m','object_gripper_x_m','object_gripper_y_m',
            'object_base_x_m','object_base_y_m','joint_0_rad','joint_1_rad','joint_3_rad',
            'joint_0_rad_s','joint_1_rad_s','joint_3_rad_s','opening_fraction','phase',
            'grasp_base_x_m','grasp_base_y_m')


def comparison_record(name,reference,actual,*,rtol,atol,timeline=True):
    # CPU work is limited to a failed comparison and the rollout boundary.
    if not reference.is_floating_point():
        bad=reference!=actual
    else:
        bad=~torch.isclose(actual,reference,rtol=rtol,atol=atol)
    if not bool(bad.any()):
        return None
    r,a,mask=reference.detach().cpu(),actual.detach().cpu(),bad.cpu()
    indexes=mask.nonzero()
    first=tuple(indexes[0].tolist())
    error=(a.double()-r.double()).abs().nan_to_num(nan=float('inf'))
    max_i=int(torch.where(mask,error,-1.).flatten().argmax())
    maximum=tuple(int(x) for x in torch.unravel_index(torch.tensor(max_i),r.shape))
    def point(index):
        out=dict(index=index,reference=r[index].item(),actual=a[index].item())
        if timeline and len(index)>=2:
            out.update(step=index[0],lane=index[1])
        if name in ('obs','terminal_obs','next_obs') and len(index)==3:
            out['observation_component']=OBS_FIELDS[index[2]]
        return out
    return dict(tensor=name,shape=list(r.shape),dtype=str(reference.dtype),
                reference_device=str(reference.device),actual_device=str(actual.device),
                mismatched_elements=len(indexes),affected_lanes=(
                    indexes[:,1].unique().tolist() if timeline and indexes.shape[1]>=2 else []),
                max_absolute_error=error[maximum].item(),first=point(first),maximum=point(maximum),
                atol=atol,rtol=rtol)


def cpu_tree(data):
    if isinstance(data,dict):
        return {k:cpu_tree(v) for k,v in data.items()}
    if isinstance(data,torch.Tensor):
        return data.detach().cpu()
    return data


DISCRETE_STATE=('arm.brake_ready','arm.brake_age','arm.brake_length','env.entry','env.departing','env.grasped')


def is_discrete_state(name,value):
    return not value.is_floating_point() or name.endswith(DISCRETE_STATE)


def compare_and_save(a,b,ref,actual,extra_ref,extra_actual,initial,noise,resets,folder,backend,rollout):
    records=[]
    deviations=[]
    for name,x in ref.items():
        detail=comparison_record(name,x,actual[name],atol=2e-6,rtol=1e-6)
        if detail:
            records.append(detail)
    for name,x in extra_ref.items():
        is_state=name.startswith(('pre_reset.','post_reset.'))
        exact=(name in ('reason','reset_mask','fault','grasped','new_grasp','collision_after_grasp','entry')
               or is_state and is_discrete_state(name,x))
        atol=(1e-7 if name.endswith('arm.acceleration') else 1e-8) if is_state else 2e-6
        detail=comparison_record(name,x,extra_actual[name],atol=0. if exact else atol,
                                 rtol=0. if exact or is_state else 1e-6)
        if detail:
            (deviations if is_state and not exact else records).append(detail)
    deviation_summary={d['tensor']:dict(max_absolute_error=d['max_absolute_error'],
                       elements_above_state_tolerance=d['mismatched_elements'],
                       lanes=len(d['affected_lanes'])) for d in deviations}
    if not records:
        return deviation_summary
    def describe(record):
        first=record['first']
        return (first.get('step',10**9),first.get('lane',10**9))
    records.sort(key=describe)
    first=records[0]['first']
    step,lane=first['step'],first['lane']
    def timestep(g,buffer):
        trace=dict(zip(TRACE_NAMES,g.event_tape[step,lane].cpu().tolist()))
        trace.update(action=buffer['action'][step,lane].cpu().tolist(),
                     reward=float(buffer['reward'][step,lane]),
                     terminated=bool(buffer['terminated'][step,lane]),
                     truncated=bool(buffer['truncated'][step,lane]),
                     reset_mask=bool(trace['done']))
        return trace
    stem=f'{backend}_{ref["obs"].shape[1]}lanes_rollout{rollout}'
    folder.mkdir(parents=True,exist_ok=True)
    (folder/f'{stem}.json').write_text(json.dumps(dict(
        backend=backend,rollout=rollout,first_detected=records[0],comparisons=records,
        continuous_state_deviation=deviation_summary,
        reference_event=timestep(a,ref),actual_event=timestep(b,actual),
        observation_fields=OBS_FIELDS,replay=f'{stem}.pt'),indent=2))
    torch.save(cpu_tree(dict(initial=initial,raw_actions=ref['action'],policy_noise=noise,
                   reset_noise=resets,policy=a.trainer.policy.state_dict(),
                   config=vars(a.trainer.config),lane=lane,step=step,
                   reference_lane={k:x[:,lane] for k,x in {**ref,**extra_ref}.items()},
                   actual_lane={k:x[:,lane] for k,x in {**actual,**extra_actual}.items()})),
               folder/f'{stem}.pt')
    raise AssertionError(f'{backend} rollout {rollout}, {records[0]["tensor"]}, step {step}, lane {lane}: {stem}.json')


def audit_trace(graph,adv,ret):
    result=dict(advantage=adv,returns=ret,**graph.physics_tape)
    for key in ('reason','fault','grasped','collision_after_grasp'):
        result[key]=graph.event_tape[...,TRACE_NAMES.index(key)]
    result['new_grasp']=graph.event_tape[...,TRACE_NAMES.index('new_normal_grasp')]
    result['reset_mask']=graph.event_tape[...,TRACE_NAMES.index('done')]
    return result


def reference_snapshot(env):
    # collect() has a bool argument named capture; this keeps the state function reachable.
    return capture(env)


def one_step_collect(graph,states,noise,resets,*,capture):
    """Advance every step from the reference state of that step (graph: the captured tick)."""
    trainer=graph.trainer
    graph.policy_noise.copy_(noise)
    graph.reset_noise.copy_(resets)
    if capture and graph.graph is None:
        graph.capture()
    for t,(state,obs) in enumerate(states):
        restore(graph.env,state)
        trainer.obs.copy_(obs)
        graph.seed_buffers()
        graph.index.fill_(t)
        if capture:
            graph.child.replay()
        else:
            with graph.bound_state():
                graph.tick()
        # Adapter counters and fault records accumulate over the rollout as in collect().
        for (obj,key),value in zip(graph.slots,graph.inputs):
            getattr(obj,key).copy_(value)
        for name,groups in graph.diagnostics.items():
            target=getattr(graph.adapter,name)
            for group,row in groups.items():
                for key,val in row.items():
                    target[group][key].copy_(val)
    trainer.obs.copy_(graph.observation)
    graph.adapter.index=len(states)
    cfg=trainer.config
    adv,ret=gae(*(graph.storage[k] for k in ('reward','value','next_value','terminated','truncated')),
                cfg.gamma,cfg.gae)
    return graph.storage,adv,ret


def validate_statistics(device,*,steps,rollouts,lanes=None,backend='FULL_GRAPH',log_dir=None):
    from dataclasses import replace
    torch._dynamo.reset()
    lanes=lanes or (1024 if steps==50 else 8)
    config=replace(standard_ppo(),steps=steps,batch=1024 if steps==50 else 8)
    cuda=torch.device(device).type=='cuda'
    folder=Path(log_dir or 'statistics_v3_3_failures')
    def make(mode):
        env=make_batch(lanes,device,TASK_MODE,SEED)
        adapter=PPOEnvironment(env)
        adapter.audit_events=True
        adapter.audit_physics=True
        trainer=LoggedTrainer(adapter,config,device,SEED)
        with torch.no_grad():
            trainer.policy.action_net.weight.zero_()
            trainer.policy.action_net.bias.copy_(env.tensor([-1.,0.,0.,0.]))
        if cuda:
            enable_backend(env,mode)
        return trainer
    reference,optimized=make('EAGER'),make(backend)
    reference.env.env.reset(seed=SEED)
    seed_event_fixtures(reference.env.env)
    reference.obs.copy_(reference.env.env.observe())
    restore(optimized.env.env,capture(reference.env.env))
    optimized.obs.copy_(reference.obs)
    optimized.policy.load_state_dict(reference.policy.state_dict())
    a,b=RolloutGraph(reference),RolloutGraph(optimized)
    b.forced_actions=torch.empty_like(b.storage['action'])
    random=torch.Generator(device=device).manual_seed(SEED+19)
    rows=[]
    for i in range(rollouts):
        if i:
            restore(optimized.env.env,capture(reference.env.env))
            optimized.obs.copy_(reference.obs)
        for learner in (reference,optimized):
            learner.env.begin_rollout()
        initial=dict(reference=capture(reference.env.env),optimized=capture(optimized.env.env),
                     reference_obs=reference.obs.clone(),optimized_obs=optimized.obs.clone())
        noise=torch.randn(a.policy_noise.shape,device=device,generator=random)
        if i==0:
            noise[0].zero_()
        resets=torch.rand(a.reset_noise.shape,device=device,dtype=torch.float64,generator=random)*2-1
        graph_mode=cuda and backend=='FULL_GRAPH'
        states=[]
        try:
            ref,adv,ret,_=a.collect(policy_noise=noise,reset_noise=resets,capture=False,states=states)
            b.forced_actions.copy_(ref['action'])
            # Free-running trajectory: recorded, not a gate.
            traj,traj_adv,traj_ret,_=b.collect(policy_noise=noise,reset_noise=resets,capture=graph_mode)
            try:
                trajectory=dict(passed=True,continuous_state_deviation=compare_and_save(
                    a,b,ref,traj,audit_trace(a,adv,ret),audit_trace(b,traj_adv,traj_ret),
                    initial,noise,resets,folder,f'{backend}_trajectory',i))
            except AssertionError as error:
                trajectory=dict(passed=False,first_difference=str(error))
            # Gate: one step from each reference state.
            restore(optimized.env.env,initial['reference'])
            optimized.env.begin_rollout()
            actual,new_adv,new_ret=one_step_collect(b,states,noise,resets,capture=graph_mode)
            del states
        except Exception:
            folder.mkdir(parents=True,exist_ok=True)
            torch.save(cpu_tree(dict(initial=initial,policy_noise=noise,reset_noise=resets,
                       policy=reference.policy.state_dict(),config=vars(config))),
                       folder/f'{backend}_{lanes}lanes_rollout{i}_capture_replay.pt')
            raise
        deviation=compare_and_save(a,b,ref,actual,audit_trace(a,adv,ret),audit_trace(b,new_adv,new_ret),
                                   initial,noise,resets,folder,backend,i)
        a_rows,b_rows=check_event_tape(a,ref),check_event_tape(b,actual)
        assert a_rows==b_rows
        if i==0:
            torch.testing.assert_close(b.event_tape[0,:6,1].long(),
                                      torch.tensor([0,1,6,5,7,1],device=device))
            assert b_rows['success']>=1 and b_rows['grasps']>=1 and b_rows['faults']>=1
        torch.testing.assert_close(reference.obs,optimized.obs,rtol=1e-6,atol=2e-6)
        final_state={}
        for group,values in capture(reference.env.env).items():
            actual_state=capture(optimized.env.env)[group]
            for name,value in values.items():
                if is_discrete_state(f'{group}.{name}',value):
                    torch.testing.assert_close(value,actual_state[name],rtol=0,atol=0)
                else:
                    error=(value.double()-actual_state[name].double()).abs().nan_to_num(nan=float('inf'))
                    final_state[f'{group}.{name}']=float(error.max()) if error.numel() else 0.
        rows.append(dict(b_rows,continuous_state_deviation=deviation,trajectory=trajectory,
                         final_state_max_abs={k:v for k,v in final_state.items() if v>0}))
    # Compare a fixed real rollout minibatch update separately. The planted-fault
    # rollout is never used for this update or any training.
    if cuda and steps==50 and backend=='FULL_GRAPH':
        check=NamedComparison('fixed_ppo',folder)
        x,y=make('EAGER'),make('EAGER')
        enable_optimizer(y,backend)
        sample=standard_ppo().batch
        action_noise=torch.randn(a.policy_noise.shape,device=device,generator=random)
        clean=RolloutGraph(x)
        x.env.begin_rollout()
        data,advantage,returns,_=clean.collect(policy_noise=action_noise,capture=False)
        if bool(x.env.fault_code.any()):
            raise RuntimeError('Unexpected fault in clean PPO comparison')
        flat=[data[k].flatten(0,1)[:sample] for k in ('obs','action','logp')]
        batch=tuple(flat+[advantage.flatten()[:sample],returns.flatten()[:sample]])
        check.close('ppo.parameter_update_metrics',optimizer_minibatch(x,batch),optimizer_minibatch(y,batch))
        for (name,p),q in zip(x.policy.named_parameters(),y.policy.parameters()):
            check.close('ppo.parameter.'+name,p,q)
    return dict(device=str(device),captured=cuda and backend=='FULL_GRAPH',backend=backend,
                lanes=lanes,steps=steps,rollouts=rows)

"""Reproduce the saved 64-lane rollout prefix and save all arm decisions."""
from dataclasses import replace

SAVED_ARM_CASE='forward_v3_3_validation/20261217_142700_527314/COMPILE_64lanes_rollout0.pt'
DISCRETE_ARM_FIELDS=('length','prevalid','tail_valid','valid','chosen','accepted','fallback','infeasible')


def locate_arm_case():
    relative=Path(SAVED_ARM_CASE)
    for base in (Path.cwd(),*Path.cwd().parents):
        for candidate in (base/relative,base/'src/reserch_test'/relative):
            if candidate.is_file():
                return candidate
    return None


def command_probe(arm,action):
    transform,tool,_=arm.forward_kinematics()
    yaw=torch.atan2(transform[:,1,0],transform[:,0,0])
    kin,q=arm.kin,arm.q
    eye=kin.dls_eye
    hi=(q[:,None]+eye*1e-5).clamp(kin.u_lower,kin.u_upper)
    lo=(q[:,None]-eye*1e-5).clamp(kin.u_lower,kin.u_upper)
    samples,valid=kin.constrained_angles(torch.stack((hi,lo)))
    points=kin(samples.nan_to_num(),frames_needed=False)[1][...,:2]
    diff=(points[0]-points[1])/(hi-lo).diagonal(dim1=-2,dim2=-1).clamp_min(1e-12)[...,None]
    jac=torch.where(valid.all(0)[...,None],diff,0).transpose(-1,-2)
    x,y=action[:,2:4].unbind(-1)
    delta=.04*torch.stack((yaw.cos()*x-yaw.sin()*y,yaw.sin()*x+yaw.cos()*y),-1)
    solved=torch.linalg.solve_ex(jac@jac.mT+.045**2*torch.eye(2,device=q.device,dtype=q.dtype),delta[...,None])[0]
    return dict(fk_transform=transform,fk_tool=tool,jacobian=jac,dls_delta=(jac.mT@solved).squeeze(-1))


def replay_arm_case(path,device,folder):
    bundle=torch.load(path,map_location='cpu',weights_only=True)
    assert bundle['raw_actions'].shape[1]==64
    rows={}
    cuda=torch.device(device).type=='cuda'
    # The old arithmetic is diagnostic only. No state is shared between runs.
    for implementation,legacy in (('EAGER_legacy',True),('COMPILE_legacy',True),
                                   ('EAGER_fixed',False),('COMPILE_fixed',False)):
        if implementation.startswith('COMPILE') and not cuda:
            continue
        env=make_batch(64,device,TASK_MODE,SEED)
        restore(env,bundle['initial']['reference'])
        env.arm.legacy_brake_rounding=legacy
        env.arm.trace_arm=True
        env.trace_arm=True
        if implementation.startswith('COMPILE'):
            enable_backend(env,'COMPILE')
        tape=[]
        for step in range(7):
            action=bundle['raw_actions'][step].to(device).clamp(-1,1).double()
            env.rollout_reset_noise=bundle['reset_noise'][step].to(device)
            command=command_probe(env.arm,action)
            env.step(action,record_fault=True)
            tape.append((command,env.arm_substeps))
        # Transfer after the full prefix, never inside the physics substep.
        rows[implementation]=[(cpu_tree({k:v[[43,60]] for k,v in command.items()}),
            [cpu_tree({k:v[[43,60]] for k,v in tick.items()}) for tick in ticks])
            for command,ticks in tape]
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    torch.save(rows,folder/'arm_64lanes_steps0_6.pt')
    differences={}
    for mode in ('legacy','fixed'):
        if 'COMPILE_'+mode not in rows:
            continue
        first_float=first_branch=first_significant=None
        for step,(left,right) in enumerate(zip(rows['EAGER_'+mode],rows['COMPILE_'+mode])):
            for substep,(x,y) in enumerate(zip(left[1],right[1])):
                for name,value in x.items():
                    other=y[name]
                    if torch.equal(value,other):
                        continue
                    if name in DISCRETE_ARM_FIELDS and first_branch is None:
                        first_branch=dict(step=step,substep=substep,tensor=name,
                                          eager=value.tolist(),compiled=other.tolist())
                    if name in DISCRETE_ARM_FIELDS:
                        continue
                    error=float((value.double()-other.double()).abs().max())
                    if first_float is None:
                        first_float=dict(step=step,substep=substep,tensor=name,max_abs=error)
                    # Above the state tolerance used by validate_statistics.
                    if first_significant is None and error>1e-8:
                        first_significant=dict(step=step,substep=substep,tensor=name,max_abs=error,
                                               eager=value.tolist(),compiled=other.tolist())
        differences[mode]=dict(first_continuous=first_float,first_discrete=first_branch,
                               first_significant=first_significant)
    result=dict(case=str(path),lanes=[43,60],device=str(device),compiled=cuda,differences=differences)
    (folder/'arm_64lanes_steps0_6.json').write_text(json.dumps(result,indent=2))
    return result


def verify_brake_boundary(device):
    """Both sides of the shifted boundary, the fixture values, and tail feasibility."""
    f64=dict(dtype=torch.float64,device=device)
    tol=BRAKE_RATIO_TOLERANCE
    eps=torch.finfo(torch.float64).eps
    # accel=2, h=1 makes ratio equal to the rate, so each case is an exact ratio.
    cases=[]
    for n in (1.,2.,7.,27.,50.):
        cases+=[(n-1e-6,n),(n*(1-4*eps),n),(n,n),(n+3e-13*n,n),(n+.5*tol,n),
                (n+2*tol,n+1),(n+1e-6,n+1)]
    ratios=torch.tensor([c[0] for c in cases],**f64)
    expected=torch.tensor([c[1] for c in cases],**f64)
    rates=ratios[:,None,None].expand(-1,1,5)
    ratio,length=braking_tick_count(rates,torch.ones((len(cases),1),**f64),2.,64)
    torch.testing.assert_close(length[:,0],expected,atol=0,rtol=0)
    # Saved fixture values (COMPILE_64lanes_rollout0, step 6, lane 43, joint 1).
    peak=torch.tensor([1.080000000000001,1.0799999999999994],**f64)
    h=torch.full((2,1),.02,**f64)
    fixture=braking_tick_count(peak[:,None,None].expand(-1,1,5),h,4.,51)[1]
    torch.testing.assert_close(fixture[:,0],torch.tensor([27.,27.],**f64),atol=0,rtol=0)
    # Integrate the stored tail for each length and check the discrete limit with no tolerance.
    accel,dt=4.,.02
    v0=ratios*accel*dt/2
    L=length[:,0]
    ticks=torch.arange(0,65,**f64)
    age=ticks[None].minimum(L[:,None])
    progress=age-age*(age+1)/(2*L[:,None])
    position=dt*progress*v0[:,None]
    velocity=torch.cat((v0[:,None],position.diff(dim=1)/dt),1)
    deceleration=velocity.diff(dim=1).abs()/dt
    assert bool((deceleration<=accel).all()), float(deceleration.max())
    assert bool((velocity[:,-1]==0).all())
    bound=accel/2*(1+tol)
    assert bool((v0/(L*dt)<=bound).all())
    result=dict(cases=len(cases),fixture_lengths=fixture[:,0].tolist(),
                max_deceleration=float(deceleration.max()),accel=accel,tolerance=tol)
    if torch.device(device).type=='cuda':
        compiled=torch.compile(braking_tick_count,fullgraph=True,dynamic=False)
        torch.testing.assert_close(compiled(rates,torch.ones((len(cases),1),**f64),2.,64)[1],length,atol=0,rtol=0)
        result['compiled_equal']=True
    return result


def verify_fixed_gae(device):
    rng=torch.Generator(device=device).manual_seed(SEED+97)
    values=[torch.rand((50,64),generator=rng,device=device) for _ in range(5)]
    keys=('reward','value','next_value','terminated','truncated')
    values[3]=values[3]<.1
    values[4]=values[4]<.1
    expected=gae(*values,.99,.95)
    actual=triton_gae(dict(zip(keys,values)),.99,.95)
    for x,y in zip(expected,actual):
        torch.testing.assert_close(x,y,atol=2e-6,rtol=1e-6)
    return dict(steps=50,lanes=64)


"""Fixtures for C-IR-Auto-Forward-v2: IR break-beam closure and finger contact at the object width."""


def validate_auto_v2(device):
    def batch():
        env=make_batch(1,device,TASK_MODE,SEED)
        assert env.auto_v2 and env.action_space.shape==(4,)
        return env

    # The forward drive maps action[0] in [-1,1] to [0,v_max]; -1 stops. The arm command is relative.
    stop=(-1.,0.,0.,0.)
    forward=(-.9,0.,0.,0.)

    def place(env,x,y=0.):
        _,ee,yaw,_=env.kinematics()
        env.object_pose=torch.cat((ee+rotate(yaw,env.tensor([[x,y]])),yaw[:,None]),-1)
        env.entry[:]=False

    result={}

    def straight(from_tip=None):
        # Straight approach: the fingers stay open until the object cuts the IR beam, then
        # close and stop at the object's width (never through it) and capture it.
        env=batch()
        if from_tip is not None:
            env.ir_beam_from_tip=from_tip
        beam_x=env.sweep.tip-env.ir_beam_from_tip
        place(env,.075)
        start_x=None
        for _ in range(80):
            _,_,_,before=env.kinematics()
            _,_,term,trunc,_,info=env.step(env.tensor([forward]))
            _,_,_,rel=env.kinematics()
            if start_x is None and int(info['automatic_closure_count'][0])>0:
                start_x=float(rel[0,0])
                # The front face reached the beam during this step and not before it.
                assert float(rel[0,0])-float(env.sweep.size[0])/2<=beam_x+1e-9<float(before[0,0])-float(env.sweep.size[0])/2+1e-9
            if start_x is None:
                assert abs(float(env.opening[0])-cfg.opening)<1e-12, 'closed before the beam broke'
            if bool(env.grasped[0]) or bool((term|trunc)[0]):
                break
        assert start_x is not None and bool(env.grasped[0]) and int(info['reason'][0]) in (0,5), info['reason'].tolist()
        assert int(info['automatic_closure_count'][0])==1
        outline=rectangle(env.attached_pose[:,:2],env.attached_pose[:,2],env.sweep.size)
        width=float(2*outline[...,1].abs().amax(-1)[0])
        # Captured at the object's width: the fingers stopped on it (they track its width each
        # substep, so the value can trail the capture-time width by the substep's yaw drift).
        assert width-1e-6<=float(env.opening[0])<=width+1e-8, (float(env.opening[0]),width)
        return dict(beam_from_tip=env.ir_beam_from_tip,closure_start_x=start_x,
                    opening=float(env.opening[0]),object_width=width)

    result['straight']=straight()
    # A beam nearer the fingertips starts the closure earlier; the fingers stop at the object.
    result['straight_beam_near_tip']=straight(.01)
    assert result['straight_beam_near_tip']['closure_start_x']>result['straight']['closure_start_x']

    # Partly inserted and stopped short of the beam: no closure, fingers stay open.
    env=batch()
    place(env,.075)
    for _ in range(60):
        _,_,term,trunc,_,info=env.step(env.tensor([forward]))
        if bool(env.entry[0]):
            break
    assert bool(env.entry[0])
    for _ in range(5):
        _,_,term,trunc,_,info=env.step(env.tensor([stop]))
    _,_,_,rel=env.kinematics()
    assert float(rel[0,0])-float(env.sweep.size[0])/2>env.sweep.tip-env.ir_beam_from_tip, 'object reached the beam'
    assert abs(float(env.opening[0])-cfg.opening)<1e-12 and not bool((term|trunc)[0])
    assert int(info['automatic_closure_count'][0])==0
    result['partial_stop']=dict(x=float(rel[0,0]),opening=float(env.opening[0]))

    # Wholly inside: close, capture at the width, and hold until reset.
    env=batch()
    place(env,0.)
    env.entry[:]=True
    for _ in range(6):
        _,_,term,trunc,_,info=env.step(env.tensor([stop]))
        if bool(info['held'][0]):
            break
    assert bool(info['held'][0]) and float(env.opening[0])>.03, (float(env.opening[0]),info['reason'].tolist())
    for _ in range(3):
        _,_,term,trunc,_,info=env.step(env.tensor([stop]))
        assert bool(info['held'][0])

    # Object leaves the cavity before capture: the beam clears and the fingers reopen.
    env=batch()
    place(env,.15)
    env.opening[:]=.065
    env.entry[:]=True
    env.ir_broken[:]=True
    env.closing_prev[:]=True
    _,_,_,_,_,info=env.step(env.tensor([stop]))
    assert not bool(info['grasped'][0]) and float(env.opening[0])>.065 and not bool(env.ir_broken[0])

    # The v1 mode in this Notebook keeps the swept front-entry rule.
    v1=make_batch(1,device,'C_IR_AUTO_FORWARD',SEED)
    assert not v1.auto_v2
    return dict(device=device,**result)


"""Fixtures for C-IR-Auto-Forward-v3: the distance term is a telescoping potential difference."""


def validate_auto_v3(device):
    env=make_batch(8,device,'C_IR_AUTO_FORWARD_V3',SEED)
    assert env.auto_v2 and env.auto_v3
    _,_,_,rel=env.kinematics()
    torch.testing.assert_close(env.approach_phi,-rel.norm(dim=-1),rtol=0,atol=0)
    generator=torch.Generator(device=device).manual_seed(0)
    checked=0
    for _ in range(20):
        action=torch.rand((8,4),generator=generator,device=device,dtype=torch.float64)*2-1
        before=env.episode_components[:,0].clone()
        phi_before=env.approach_phi.clone()
        was_phase=env.phase.clone()
        _,_,term,trunc,_,info=env.step(action)
        keep=~(term|trunc)&~was_phase
        gained=env.episode_components[:,0]-before
        _,_,_,rel=env.kinematics()
        torch.testing.assert_close(env.approach_phi[keep],-rel.norm(dim=-1)[keep],rtol=0,atol=0)
        torch.testing.assert_close(gained[keep],(env.approach_phi-phi_before)[keep],rtol=0,atol=1e-12)
        checked+=int(keep.sum())
    # Stopping still pays nothing on the distance term (the penalty per step is gone).
    still=make_batch(1,device,'C_IR_AUTO_FORWARD_V3',SEED)
    for _ in range(3):
        still.step(still.tensor([[-1.,0.,0.,0.]]))
    stopped=abs(float(still.episode_components[0,0]))
    assert stopped<1e-3, stopped
    # The v2 mode in this Notebook keeps the per-step penalty.
    v2=make_batch(1,device,'C_IR_AUTO_FORWARD_V2',SEED)
    assert v2.auto_v2 and not v2.auto_v3
    v2.step(v2.tensor([[-1.,0.,0.,0.]]))
    assert float(v2.episode_components[0,0])<-.05
    return dict(device=device,telescoping_lane_steps=checked,still_distance_sum=stopped)


"""Fixtures for C-IR-Auto-Forward-v4: potential difference plus a small per-step distance penalty."""


def validate_auto_v4(device):
    weight=float(globals().get('STEP_DISTANCE_WEIGHT',.03))
    env=make_batch(8,device,'C_IR_AUTO_FORWARD_V4',SEED)
    assert env.auto_v2 and env.auto_v3 and env.auto_v4 and env.step_distance_weight==weight
    generator=torch.Generator(device=device).manual_seed(0)
    checked=0
    for _ in range(20):
        action=torch.rand((8,4),generator=generator,device=device,dtype=torch.float64)*2-1
        before=env.episode_components[:,0].clone()
        phi_before=env.approach_phi.clone()
        was_phase=env.phase.clone()
        _,_,term,trunc,_,_=env.step(action)
        keep=~(term|trunc)&~was_phase
        gained=env.episode_components[:,0]-before
        _,_,_,rel=env.kinematics()
        phi=-rel.norm(dim=-1)
        torch.testing.assert_close(env.approach_phi[keep],phi[keep],rtol=0,atol=0)
        torch.testing.assert_close(gained[keep],(phi-phi_before+weight*phi)[keep],rtol=0,atol=1e-12)
        checked+=int(keep.sum())
    # Weight 0 reproduces the v3 mode bit for bit.
    previous=globals().get('STEP_DISTANCE_WEIGHT')
    globals()['STEP_DISTANCE_WEIGHT']=0.
    try:
        zero=make_batch(8,device,'C_IR_AUTO_FORWARD_V4',SEED)
    finally:
        if previous is None: globals().pop('STEP_DISTANCE_WEIGHT')
        else: globals()['STEP_DISTANCE_WEIGHT']=previous
    v3=make_batch(8,device,'C_IR_AUTO_FORWARD_V3',SEED)
    assert zero.step_distance_weight==0. and not v3.auto_v4 and v3.step_distance_weight==0.
    generator=torch.Generator(device=device).manual_seed(1)
    for _ in range(20):
        action=torch.rand((8,4),generator=generator,device=device,dtype=torch.float64)*2-1
        a=zero.step(action);b=v3.step(action)
        for x,y in zip(a[:4],b[:4]):
            assert torch.equal(x,y)
    assert torch.equal(zero.episode_components,v3.episode_components)
    # The weight is checked on both sides of its range.
    for bad in (-1e-6,1+1e-6):
        globals()['STEP_DISTANCE_WEIGHT']=bad
        try:
            make_batch(1,device,'C_IR_AUTO_FORWARD_V4',SEED)
        except ValueError:
            pass
        else:
            raise AssertionError(f'STEP_DISTANCE_WEIGHT={bad} accepted')
        finally:
            if previous is None: globals().pop('STEP_DISTANCE_WEIGHT')
            else: globals()['STEP_DISTANCE_WEIGHT']=previous
    # A whole episode spent standing still pays less than the collision penalty (10).
    still=make_batch(1,device,'C_IR_AUTO_FORWARD_V4',SEED)
    _,_,_,start=still.kinematics()
    steps=0
    while True:
        stopped=float(still.episode_components[0,0])  # distance sum before the step that ends it
        _,_,term,trunc,_,info=still.step(still.tensor([[-1.,0.,0.,0.]]))
        steps+=1
        if bool(term|trunc): break
    assert bool(trunc) and not bool(term), info['reason']
    assert -10.<stopped<0., stopped
    # Reset distances over many lanes bound the penalty of a whole episode.
    many=make_batch(1024,device,'C_IR_AUTO_FORWARD_V4',SEED)
    _,_,_,rel=many.kinematics()
    largest=float(rel.norm(dim=-1).max())
    bound=weight*largest*steps
    assert bound<10., (weight,largest,steps)
    return dict(device=device,weight=weight,lane_steps=checked,horizon_steps=steps,
                start_distance=float(start.norm()),still_distance_sum=stopped,
                largest_reset_distance=largest,whole_episode_bound=bound)
