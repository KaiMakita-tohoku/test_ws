from datetime import datetime
from zipfile import ZipFile,ZIP_DEFLATED

report={'task':TASK_MODE,'cuda_available':torch.cuda.is_available()}
CUDA_VALIDATED=False
if RUN_CPU_VALIDATION:
    report['cpu_smoke']=validate_ab('cpu')
if RUN_CUDA_VALIDATION and torch.cuda.is_available():
    report['cuda_smoke']=validate_ab(DEVICE)
    CUDA_VALIDATED=True
if RUN_TRAINING and not CUDA_VALIDATED:
    raise RuntimeError('本学習にはCUDAと短縮CUDA検証の通過が必要です')
out=Path('paper_reproduction_ab_runs')/f'{TASK_MODE}_{TRAINING_PRESET}_{datetime.now():%Y%m%d_%H%M%S_%f}'
if RUN_TRAINING or RUN_EVALUATION or EXPORT_RESULTS:
    out.mkdir(parents=True,exist_ok=False)
trainer=run_training(globals(),out) if RUN_TRAINING else None
if RUN_EVALUATION:
    if trainer is None:
        if not CHECKPOINT_PATH:
            raise ValueError('Set CHECKPOINT_PATH for evaluation without training')
        n,settings=preset_settings(TRAINING_PRESET)
        trainer=LoggedTrainer(PPOEnvironment(make_batch(n,DEVICE,TASK_MODE,SEED)),settings,DEVICE,SEED)
        load_checkpoint(trainer,Path(CHECKPOINT_PATH))
    for sample in (False,True):
        evaluate(globals(),trainer,out/f'evaluation_{"sample" if sample else "det"}.json',20,sample,GENERATE_VIDEOS)
if EXPORT_RESULTS:
    plot_learning(out)
    (out/'execution.json').write_text(json.dumps(report,indent=2))
    for tag in ('summary','full'):
        with ZipFile(out.with_name(out.name+'_'+tag+'.zip'),'x',ZIP_DEFLATED) as archive:
            for f in out.rglob('*'):
                if f.is_file() and (tag=='full' or f.suffix not in ('.pt','.mp4') and 'witnesses' not in f.parts):
                    archive.write(f,f.relative_to(out))
print(json.dumps(report,indent=2))
