"""Generate the local Jupyter entry point without extra dependencies."""
import json
from pathlib import Path
cells=[]
def section(title,prose,code=''):
    cells.append(dict(cell_type='markdown',metadata={},source=f'## {title}\n\n{prose}'))
    if code:
        compile(code,'notebook','exec')
        cells.append(dict(cell_type='code',metadata={},source=code.strip(),execution_count=None,outputs=[]))
FLAGS=['RUN_KNOWLEDGE_VALIDATION','RUN_KNOWLEDGE_EXPORT','RUN_V23_AUDIT','RUN_ACTION_DISTRIBUTION_AUDIT',
       'RUN_V23_INTERMEDIATE_ANALYSIS','RUN_FIXED_OBSERVATION_TEST','RUN_EXPLORATION_CPU_TEST','RUN_EXPLORATION_OPTUNA',
       'RUN_CPU_VALIDATION','RUN_CPU_SMOKE_TRAINING','RUN_GPU_BENCHMARK','RUN_GPU_COMPARISON','APPROVE_GPU_COMPARISON',
       'RUN_EXTENDED_TRAINING','APPROVE_EXTENDED_TRAINING','RUN_FINAL_EVALUATION','RUN_EXPLORATION_ANALYSIS',
       'RUN_ADVANTAGE_ANALYSIS','RUN_GRADIENT_ANALYSIS','RUN_PLOT_EXPORT','RUN_VIDEO_EXPORT','RUN_RESULT_ARCHIVE']
section('概要','V23-Dを固定し、gSDE再サンプリング周期とclip/tanhを比較します。過去のモデルは診断専用です。')
section('起動・設定','ローカル仮想環境のKernelを選択します。別の作業ディレクトリでは PROJECT を指定します。',"""
import sys
from pathlib import Path
PROJECT=None
cwd=Path.cwd()
if PROJECT is None:
    PROJECT=next(p for base in (cwd,*cwd.parents) for p in
        (base,base/'reward_redesign_v24',base/'src/reserch_test/reward_redesign_v24') if (p/'runner24.py').exists())
PROJECT=Path(PROJECT).resolve()
sys.path.insert(0,str(PROJECT))
from runner24 import *
from diagnostics24 import audit,distribution,explore
from search24 import study
from validate24 import validate
from export24 import archive,plots,report,video
from experiment import hardware
torch.set_num_threads(1)
"""+'\n'+'\n'.join(f'{f}=False' for f in FLAGS)+"""
RESUME_OPTUNA_STUDY=True
RESUME_INTERRUPTED_TRIAL=False
DEVICE='cuda:0'
GPU_CONDITIONS=tuple(CONDITIONS)
N_ENVS,N_STEPS=64,64
TRAIN_SEED,TOTAL_TIMESTEPS=42,65536
N_EVAL_EPISODES=20
EVAL_INTERVALS=[0,16384,32768,49152,65536]
EXTENDED_TIMESTEPS=262144
STUDY_TRIALS=30
ARCHIVE_KIND='summary'
CHECKPOINTS=[]
RUNS=PROJECT/'runs'
EXPLORATION=options()

def cuda():
    d=torch.device(DEVICE)
    if d.type!='cuda' or not torch.cuda.is_available() or (d.index is not None and d.index>=torch.cuda.device_count()):
        raise RuntimeError('CUDA device is required for GPU execution')
    return str(d)

def progress(message):
    from IPython.display import clear_output
    clear_output(wait=True)
    print(message,flush=True)

print(sys.executable,hardware())
""")
section('知識の確認','索引の存在確認と知識ZIPの作成。',"""
if RUN_KNOWLEDGE_VALIDATION or RUN_KNOWLEDGE_EXPORT:
    sys.path.insert(0,str(PROJECT.parents[2]/'knowledge/tools'))
    from validate_knowledge import validate as knowledge_validate
    from export_knowledge import export
    if RUN_KNOWLEDGE_VALIDATION:
        print(knowledge_validate())
    if RUN_KNOWLEDGE_EXPORT:
        print(export())
""")
section('V23-Dの監査','元評価と再評価は別のデータとして保存します。',"""
if RUN_V23_AUDIT or RUN_ACTION_DISTRIBUTION_AUDIT or RUN_V23_INTERMEDIATE_ANALYSIS:
    audit(replay=RUN_V23_INTERMEDIATE_ANALYSIS)
""")
section('固定観測と物理探索','同じ潜在Actorのclip/tanh、近似一致診断、5秒・45秒のCPU探索。',"""
if RUN_FIXED_OBSERVATION_TEST:
    distribution()
if RUN_EXPLORATION_CPU_TEST:
    explore()
if RUN_EXPLORATION_OPTUNA:
    study(min(10,STUDY_TRIALS),RESUME_OPTUNA_STUDY)
    if STUDY_TRIALS>10:
        study(STUDY_TRIALS,True)
""")
section('CPU検証とベンチマーク','通常45秒設定の64並列で4,096遷移を処理します。',"""
if RUN_CPU_VALIDATION:
    print(validate(legacy=True))
if RUN_CPU_SMOKE_TRAINING:
    for c in GPU_CONDITIONS:
        train(c,RUNS/'cpu'/c,budget=N_ENVS*N_STEPS,n=N_ENVS,steps=N_STEPS,seed=TRAIN_SEED,
              seeds=SEEDS[:1],points=(),exp=EXPLORATION[c],resume=RESUME_INTERRUPTED_TRIAL,progress=progress)
if RUN_GPU_BENCHMARK:
    train('V24-A',RUNS/'benchmark',device=cuda(),n=N_ENVS,steps=2,budget=N_ENVS*2,seeds=[],points=())
""")
section('GPU学習と延長','比較・延長はそれぞれ実行と承認の両フラグが必要です。',"""
def gpu_run(c,folder,budget,resume):
    return train(c,folder,device=cuda(),n=N_ENVS,steps=N_STEPS,budget=budget,seed=TRAIN_SEED,
        exp=EXPLORATION[c],seeds=SEEDS[:N_EVAL_EPISODES],points=EVAL_INTERVALS,progress=progress,resume=resume)
if RUN_GPU_COMPARISON and APPROVE_GPU_COMPARISON:
    results=[gpu_run(c,RUNS/'gpu'/c,TOTAL_TIMESTEPS,RESUME_INTERRUPTED_TRIAL) for c in GPU_CONDITIONS]
    assert len({r['initial_actor'] for r in results})==1
if RUN_EXTENDED_TRAINING and APPROVE_EXTENDED_TRAINING:
    import shutil
    cuda()
    for c in GPU_CONDITIONS:
        target=RUNS/'extended'/c
        if not target.exists(): shutil.copytree(RUNS/'gpu'/c,target)
        gpu_run(c,target,EXTENDED_TIMESTEPS,True)
""")
section('評価・図・動画','選択したCheckpointの再評価に加え、保存済み探索結果から集計します。',"""
if RUN_FINAL_EVALUATION or RUN_VIDEO_EXPORT:
    from evaluation24 import evaluate_policy
    from IPython.display import Video,display
    for file in CHECKPOINTS:
        file=Path(file)
        if not file.is_absolute(): file=PROJECT/file
        settings=read(file.parent/'config.json')
        model=StablePPO.load(file,device='cpu')
        out=RUNS/'reevaluation'/settings['condition']/file.stem
        for mode,stochastic in [('deterministic',False),('stochastic',True)]:
            rows=evaluate_policy(model,settings['exploration'],SEEDS[:N_EVAL_EPISODES],stochastic,details=RUN_VIDEO_EXPORT)
            for p in video(rows,out/mode) if RUN_VIDEO_EXPORT else []:
                display(Video(str(p),embed=True))
            write(out/f'{mode}.json',rows)
if RUN_EXPLORATION_ANALYSIS or RUN_ADVANTAGE_ANALYSIS or RUN_GRADIENT_ANALYSIS or RUN_PLOT_EXPORT:
    plots()
    print(report())
if RUN_RESULT_ARCHIVE:
    print(archive(ARCHIVE_KIND))
""")
for i,cell in enumerate(cells): cell['id']=f'v24-{i}'
Path(__file__).with_name('planar_grasp_single_ppo_reward_redesign_v24.ipynb').write_text(json.dumps(
    dict(cells=cells,nbformat=4,nbformat_minor=5,
         metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')}),ensure_ascii=False,indent=2))
