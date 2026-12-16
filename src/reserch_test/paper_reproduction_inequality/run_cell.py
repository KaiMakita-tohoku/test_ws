from datetime import datetime
from zipfile import ZipFile, ZIP_DEFLATED

report={'cuda_available':torch.cuda.is_available(),'trained':False}
CUDA_VALIDATED=False
if RUN_CPU_VALIDATION:
    report['cpu_validation']=validate('cpu')
if RUN_CUDA_VALIDATION:
    if not torch.cuda.is_available():
        report['cuda_validation']='unmeasured: CUDA unavailable'
    else:
        report['cuda_validation']=validate(DEVICE)
        report['cpu_cuda_comparison']=compare_devices(DEVICE)
        CUDA_VALIDATED=True
preset_lanes, preset_ppo = preset_settings(TRAINING_PRESET)
out=Path('paper_reproduction_inequality_runs')/f'{TASK_MODE}_{TRAINING_PRESET}_{datetime.now():%Y%m%d_%H%M%S_%f}'
optional_cuda=(RUN_STANDARD_CUDA_SMOKE or RUN_LONG_CUDA_COMPARISON or RUN_CUDA_PROFILE or
               RUN_BENCHMARK or RUN_STANDARD_BENCHMARK or RUN_PRESET_BENCHMARK)
if RUN_TRAINING or RUN_EVALUATION or EXPORT_RESULTS or optional_cuda:
    out.mkdir(parents=True,exist_ok=False)
if optional_cuda and not CUDA_VALIDATED:
    if torch.cuda.is_available():
        raise RuntimeError('Run CUDA validation before the optional CUDA diagnostics')
    report['optional_cuda_diagnostics']='unmeasured: CUDA unavailable'
# --- standard smoke ---
if RUN_STANDARD_CUDA_SMOKE and CUDA_VALIDATED:
    result=measure_rollout(globals(),64,200,update=True,save_dir=out/'standard_smoke_fault')
    report['standard_cuda_smoke']=result
    if not result['ppo_updated'] or not all(result['finite'].values()):
        (out/'execution.json').write_text(json.dumps(report,indent=2))
        raise RuntimeError('Standard CUDA smoke failed; inspect execution.json')
# --- benchmark and training ---
if optional_cuda and CUDA_VALIDATED:
    if RUN_LONG_CUDA_COMPARISON:
        report['long_cpu_cuda_comparison']=compare_multi_reset(DEVICE,TASK_MODE)
    if RUN_CUDA_PROFILE:
        report['cuda_profile']=profile_cuda(globals(),out/'cuda_motion_trace.json')
    for enabled,label,length,sizes in (
        (RUN_BENCHMARK,'preliminary_benchmark',8,BENCHMARK_NUM_ENVS),
        (RUN_STANDARD_BENCHMARK,'standard_benchmark',200,BENCHMARK_STANDARD_NUM_ENVS),
    ):
        if enabled:
            report[label]=[]
            for n in sizes:
                try:
                    if length==8:
                        probe=make_batch(n,DEVICE,TASK_MODE,SEED)
                        actions=torch.zeros((n,5),dtype=torch.float32,device=DEVICE)
                        probe.step(actions)
                        samples=[]
                        for _ in range(3):
                            sync(DEVICE)
                            start=perf_counter()
                            for _ in range(8):
                                probe.step(actions)
                            sync(DEVICE)
                            samples.append(8*n/(perf_counter()-start))
                        del probe,actions
                    result=measure_rollout(globals(),n,length,update=True,
                                           save_dir=out/f'{label}_{n}_fault')
                    if length==8:
                        result.update(environment_tps=float(np.median(samples)),environment_tps_samples=samples)
                    report[label].append(result)
                except torch.cuda.OutOfMemoryError:
                    report[label].append(dict(lanes=n,rollout_steps=length,status='out_of_memory'))
                    break
if CUDA_VALIDATED and RUN_PRESET_BENCHMARK:
    report['preset_benchmark']=[]
    for name in BENCHMARK_PRESETS:
        n, config = preset_settings(name)
        try:
            result=measure_rollout(globals(),n,config.steps,update=True,
                                   save_dir=out/f'preset_{name}_fault')
            tps=result['training_tps']
            result.update(training_preset=name,extrapolated_hours={
                str(total):total/tps/3600 if tps and all(result['finite'].values()) else None
                for total in (3_000_000,10_000_000,30_000_000)})
        except torch.cuda.OutOfMemoryError:
            result=dict(training_preset=name,lanes=n,rollout_steps=config.steps,status='out_of_memory')
        report['preset_benchmark'].append(result)
trainer=None
if RUN_TRAINING:
    trainer=run_training(globals(),out)
    report['trained']=True
if RUN_EVALUATION:
    if trainer is None:
        if not CHECKPOINT_PATH:
            raise ValueError('Evaluation requires CHECKPOINT_PATH or a trained model')
        trainer=LoggedTrainer(PPOEnvironment(make_batch(preset_lanes,DEVICE,TASK_MODE,SEED)),preset_ppo,DEVICE,SEED)
        load_checkpoint(trainer,Path(CHECKPOINT_PATH))
    for flag in (False,True):
        evaluate(globals(),trainer,out/f'evaluation_{"sample" if flag else "det"}.json',100,flag,GENERATE_VIDEOS)
if EXPORT_RESULTS:
    plot_learning(out)
    (out/'execution.json').write_text(json.dumps(report,indent=2))
    for tag in ('summary','full'):
        with ZipFile(out.with_name(out.name+'_'+tag+'.zip'),'x',ZIP_DEFLATED) as archive:
            for f in out.rglob('*'):
                if f.is_file() and (tag=='full' or f.suffix not in ('.pt','.mp4') and 'witnesses' not in f.parts):
                    archive.write(f,f.relative_to(out))
print(json.dumps(report,indent=2))
