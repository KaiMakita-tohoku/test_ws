import json
from pathlib import Path

FLAGS=('RUN_KNOWLEDGE_VALIDATION','RUN_OBSERVATION_AUDIT','RUN_FOOTPRINT_VALIDATION','RUN_LIDAR_GEOMETRY_VALIDATION',
       'RUN_DYNAMIC_PREDICTION_VALIDATION','RUN_V23_COLLISION_ANALYSIS','RUN_COUNTERFACTUAL_BRANCH_TEST',
       'RUN_OBSERVATION_DIAGNOSTICS','RUN_OBSERVATION_OPTUNA','RUN_CPU_VALIDATION','RUN_CPU_SMOKE_TRAINING',
       'RUN_GPU_BENCHMARK','RUN_GPU_COMPARISON','APPROVE_GPU_COMPARISON','RUN_EXTENDED_TRAINING',
       'APPROVE_EXTENDED_TRAINING','RUN_FINAL_EVALUATION','RUN_OBSERVATION_SENSITIVITY',
       'RUN_PLOT_EXPORT','RUN_VIDEO_EXPORT','RUN_RESULT_ARCHIVE')
cells=[]
def cell(title,body,code):
    cells.append(dict(cell_type='markdown',metadata={},source=f'## {title}\n\n{body}'))
    compile(code,'v25','exec')
    cells.append(dict(cell_type='code',metadata={},source=code.strip(),execution_count=None,outputs=[]))
cell('初期設定','既存のローカルPython Kernelを使用。V23-Dの報酬と学習構造を参照します。',"""
import sys
from pathlib import Path
cwd=Path.cwd()
PROJECT=next(p for root in (cwd,*cwd.parents) for p in (root,root/'src/reserch_test/reward_redesign_v25')
             if (p/'runner25.py').exists())
sys.path.insert(0,str(PROJECT))
from runner25 import *
from diagnostics25 import audit,geometry_validation,replay
from branches25 import branches
from classifiers25 import classifier
from validate25 import validate,benchmark
from publish25 import archive,figures,videos,sensitivity,optuna_geometry
from experiment import hardware
torch.set_num_threads(1)
"""+'\n'+'\n'.join(f'{f}=False' for f in FLAGS)+"""
DEVICE='cuda:0'
N_ENVS=64
N_STEPS=64
TRAIN_SEED=42
TOTAL_TIMESTEPS=65536
EXTENDED_TIMESTEPS=262144
N_EVAL_EPISODES=20
EVAL_INTERVALS=POINTS
GPU_CONDITIONS=tuple(CONDITIONS)
RESUME=False
CHECKPOINTS=[]
ARCHIVE_KIND='summary'

def cuda():
    device=torch.device(DEVICE)
    if device.type!='cuda' or not torch.cuda.is_available() or (device.index is not None and device.index>=torch.cuda.device_count()):
        raise RuntimeError('CUDA device required')
    return str(device)

print(sys.executable,hardware())
""")
cell('知識と観測・幾何','既存仕様と部位別の幾何精度を監査します。',"""
if RUN_KNOWLEDGE_VALIDATION:
    sys.path.insert(0,str(PROJECT.parents[2]/'knowledge/tools'))
    from validate_knowledge import validate as check_knowledge
    print(check_knowledge())
if RUN_OBSERVATION_AUDIT or RUN_FOOTPRINT_VALIDATION:
    audit()
if RUN_LIDAR_GEOMETRY_VALIDATION or RUN_FOOTPRINT_VALIDATION:
    geometry_validation()
""")
cell('衝突軌跡と分岐','V23-Dモデルは元ログの再評価にだけ使用します。',"""
if RUN_V23_COLLISION_ANALYSIS:
    replay()
if RUN_COUNTERFACTUAL_BRANCH_TEST or RUN_DYNAMIC_PREDICTION_VALIDATION:
    if not (ROOT/'raw/v23_replay.json').exists(): replay()
    branches()
if RUN_OBSERVATION_DIAGNOSTICS:
    classifier()
if RUN_OBSERVATION_OPTUNA:
    optuna_geometry()
""")
cell('CPU回帰・短縮学習','45秒タスク、64並列。観測のみが比較変数です。',"""
if RUN_CPU_VALIDATION:
    validate(legacy=True)
    benchmark()
if RUN_CPU_SMOKE_TRAINING:
    for condition in CONDITIONS:
        train(condition,ROOT/'cpu'/condition,n=N_ENVS,steps=N_STEPS,budget=N_ENVS*N_STEPS,
              seed=TRAIN_SEED,points=(),seeds=SEEDS[:1],resume=RESUME)
if RUN_GPU_BENCHMARK:
    train('V25-D',ROOT/'benchmark',device=cuda(),n=N_ENVS,steps=2,budget=N_ENVS*2,seeds=[],points=())
""")
cell('GPU実行','比較・延長には別々の実行フラグと承認が必要です。',"""
def run_gpu(condition,folder,budget,resume):
    return train(condition,folder,device=cuda(),n=N_ENVS,steps=N_STEPS,budget=budget,seed=TRAIN_SEED,
                 seeds=SEEDS[:N_EVAL_EPISODES],points=EVAL_INTERVALS,resume=resume)
if RUN_GPU_COMPARISON and APPROVE_GPU_COMPARISON:
    from preflight25 import preflight
    if RUN_EXTENDED_TRAINING or APPROVE_EXTENDED_TRAINING:
        raise ValueError('Extended training is outside the v25 comparison')
    preflight(cuda(),GPU_CONDITIONS,N_ENVS,N_STEPS,TOTAL_TIMESTEPS,TRAIN_SEED,
              SEEDS[:N_EVAL_EPISODES],EVAL_INTERVALS)
    paths=[ROOT/'gpu'/c for c in GPU_CONDITIONS]
    if not RESUME and any(p.exists() for p in paths):
        raise FileExistsError('A v25 GPU condition already has a run directory')
    for condition,folder in zip(GPU_CONDITIONS,paths):
        if RESUME and not (folder/'latest.json').exists() and folder.exists():
            raise FileExistsError(f'No checkpoint is available in {folder}')
        run_gpu(condition,folder,TOTAL_TIMESTEPS,RESUME and folder.exists())
if RUN_EXTENDED_TRAINING and APPROVE_EXTENDED_TRAINING:
    import shutil
    cuda()
    for condition in GPU_CONDITIONS:
        new=ROOT/'extended'/condition
        if not new.exists(): shutil.copytree(ROOT/'gpu'/condition,new)
        run_gpu(condition,new,EXTENDED_TIMESTEPS,True)
""")
cell('評価と生成物','保存した評価、図、動画、共有アーカイブを出力します。',"""
if RUN_FINAL_EVALUATION or RUN_OBSERVATION_SENSITIVITY:
    _,cfg,r,s,_=load()
    for file in CHECKPOINTS:
        path=Path(file)
        condition=read(path.parent/'config.json')['condition']
        model=StablePPO.load(path,device='cpu')
        if RUN_FINAL_EVALUATION:
            write(ROOT/'reevaluation'/condition/f'{path.stem}.json',
                  {mode:evaluate(model,condition,SEEDS[:N_EVAL_EPISODES],stochastic,cfg,r,s)
                   for mode,stochastic in [('deterministic',False),('stochastic',True)]})
        if RUN_OBSERVATION_SENSITIVITY:
            sensitivity(path)
if RUN_PLOT_EXPORT:
    figures()
if RUN_VIDEO_EXPORT:
    from IPython.display import Video,display
    for output in videos():
        display(Video(str(output),embed=True))
if RUN_RESULT_ARCHIVE:
    for kind in ('summary','full_logs','models_videos') if ARCHIVE_KIND=='all' else (ARCHIVE_KIND,):
        print(archive(kind))
""")
for i,c in enumerate(cells): c['id']=f'v25-{i}'
Path(__file__).with_name('planar_grasp_single_ppo_reward_redesign_v25.ipynb').write_text(json.dumps(
    dict(cells=cells,nbformat=4,nbformat_minor=5,
         metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'))),
    ensure_ascii=False,indent=2))
