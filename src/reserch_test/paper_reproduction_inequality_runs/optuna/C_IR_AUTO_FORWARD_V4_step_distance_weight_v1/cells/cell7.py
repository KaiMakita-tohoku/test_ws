from datetime import datetime
from zipfile import ZipFile, ZIP_DEFLATED

report={'cuda_available':torch.cuda.is_available(),'trained':False}
CUDA_VALIDATED=False
TRAINING_SMOKE_PASSED=False
STANDARD_STATISTICS_PASSED=False
if RUN_CPU_VALIDATION:
    report['cpu_validation']=dict(drive=validate_forward('cpu'),auto_v2=validate_auto_v2('cpu'),auto_v3=validate_auto_v3('cpu'),auto_v4=validate_auto_v4('cpu'))
if RUN_CUDA_VALIDATION:
    if not torch.cuda.is_available():
        report['cuda_validation']='unmeasured: CUDA unavailable'
    else:
        report['cuda_validation']=dict(drive=validate_forward(DEVICE),task=validate(DEVICE),
                                     auto_v2=validate_auto_v2(DEVICE),auto_v3=validate_auto_v3(DEVICE),auto_v4=validate_auto_v4(DEVICE))
        CUDA_VALIDATED=True
if CUDA_VALIDATED:
    VALIDATION_LOG_DIR=Path('forward_auto_v4_validation')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    VALIDATION_LOG_DIR.mkdir(parents=True)
    if RUN_DETAILED_PROFILE:
        probe=make_batch(16,DEVICE,TASK_MODE,SEED)
        probe.arm.command_solver=graph_position_command
        (VALIDATION_LOG_DIR/'capture_transfer_audit.json').write_text(
            json.dumps(capture_transfer_audit(probe),indent=2))
        del probe
    try:
        # The arm is unchanged from v3.4; its saved v3.3 fixture belongs to the v1 task mode.
        report['arm_prefix']='skipped: v3.4 fixture (C_IR_AUTO_FORWARD); verified by the v3.4 Notebook'
        report['arm_boundary']=verify_brake_boundary(DEVICE)
        report['gae_fixed_rollout']=verify_fixed_gae(DEVICE)
        report['backend_results']=choose_execution(globals())
        if RUN_STATISTICS_VALIDATION:
            report['stats_short']=validate_statistics(DEVICE,steps=4,rollouts=3,
                                                       log_dir=VALIDATION_LOG_DIR)
        if RUN_STANDARD_STATISTICS_VALIDATION:
            report['stats_stages']=[]
            for lanes in (64,256,1024):
                for validation_backend in ('COMPILE','COMPILE_GRAPH','FULL_GRAPH'):
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
                    print(f'Statistics parity: {validation_backend}, {lanes} environments')
                    report['stats_stages'].append(validate_statistics(
                        DEVICE,lanes=lanes,steps=50,rollouts=3,backend=validation_backend,
                        log_dir=VALIDATION_LOG_DIR))
            full=report['stats_stages'][-1]
            report['stats_full']=full
            STANDARD_STATISTICS_PASSED=(full['captured'] and full['lanes']==1024
                                        and full['steps']==50 and len(full['rollouts'])==3)
            if not STANDARD_STATISTICS_PASSED:
                raise RuntimeError('通常サイズのCUDA統計照合が完了していません')
        if RUN_TRAINING:
            if not STANDARD_STATISTICS_PASSED:
                raise RuntimeError('本学習には通常サイズのCUDA統計照合が必要です')
            try:
                report['training_layout_smoke']=training_layout_smoke(globals())
                TRAINING_SMOKE_PASSED=True
            except Exception as exc:
                report['training_layout_smoke_error']=record_failure(
                    VALIDATION_LOG_DIR,SELECTED_BACKEND,'training_layout_smoke',exc,
                    preset=TRAINING_PRESET)
                raise
    except Exception as exc:
        report['validation_error']=record_failure(VALIDATION_LOG_DIR,BACKEND,'auto_v4_validation',exc)
        (VALIDATION_LOG_DIR/'execution.json').write_text(json.dumps(report,indent=2))
        if EXPORT_RESULTS:
            archive=VALIDATION_LOG_DIR.with_name(VALIDATION_LOG_DIR.name+'_summary.zip')
            with ZipFile(archive,'w',ZIP_DEFLATED) as z:
                for file in sorted(VALIDATION_LOG_DIR.iterdir()):
                    if file.is_file() and file.suffix in ('.json','.txt'):
                        z.write(file,file.name)
            print(f'Diagnostics: {VALIDATION_LOG_DIR}; summary: {archive}')
        raise
    finally:
        (VALIDATION_LOG_DIR/'execution.json').write_text(json.dumps(report,indent=2))
    if RUN_DETAILED_PROFILE:
        report['profile']=profile_forward_components(globals(),VALIDATION_LOG_DIR)
elif RUN_TRAINING:
    raise RuntimeError('CUDA検証を通過してから本学習を実行してください')
preset_lanes, preset_ppo = preset_settings('STANDARD' if TRAINING_PRESET=='AUTO_FAST' else TRAINING_PRESET)
out=Path('paper_reproduction_inequality_runs')/f'{TASK_MODE}_{TRAINING_PRESET}_v4_{datetime.now():%Y%m%d_%H%M%S_%f}'
optional_cuda=(RUN_STANDARD_CUDA_SMOKE or RUN_LONG_CUDA_COMPARISON or RUN_CUDA_PROFILE or
               RUN_BENCHMARK or RUN_STANDARD_BENCHMARK or RUN_PRESET_BENCHMARK)
if RUN_TRAINING or RUN_EVALUATION or EXPORT_RESULTS or optional_cuda:
    out.mkdir(parents=True,exist_ok=False)
if optional_cuda and not CUDA_VALIDATED:
    if torch.cuda.is_available():
        raise RuntimeError('Run CUDA validation before the optional CUDA diagnostics')
    report['optional_cuda_diagnostics']='unmeasured: CUDA unavailable'
if out.exists() and CUDA_VALIDATED:
    import shutil
    shutil.copytree(VALIDATION_LOG_DIR,out/'backend_validation')
