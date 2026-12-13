from pathlib import Path
import json

name='planar_grasp_single_ppo_reward_redesign_v23.ipynb'
cells=[]
def section(title, prose, code=None):
    cells.append(dict(cell_type='markdown',metadata={},source='## '+title+'\n\n'+prose))
    if code:
        cells.append(dict(cell_type='code',metadata={},source=code.strip(),outputs=[],execution_count=None))

section('1. 実験概要','単一ActorとV22-Dの報酬を固定し、Critic安定化、Head別Advantage正規化、PCGradを段階比較します。')
section('2. 実行環境と設定','ワークスペースの既存Jupyter Kernelを使います。パスが自動解決できない場合は PROJECT を指定します。',"""
from pathlib import Path
import sys
PROJECT = None
root = Path.cwd()
candidates = [x for base in (root, *root.parents) for x in (
    base, base/'reward_redesign_v23', base/'src/reserch_test/reward_redesign_v23')]
PROJECT = Path(PROJECT).resolve() if PROJECT else next(p for p in candidates if (p/'runner23.py').exists())
sys.path.insert(0,str(PROJECT))
from runner23 import *
from experiment import hardware
from audit23 import audit
from diagnostics23 import fixed_tests, actor_tests, study
from split23 import split_diagnostic, w2_actor_diagnostic, w2_rare_critic
from validate23 import run as validate
from export23 import archive, reports, plots
torch.set_num_threads(1)

RUN_V22_AUDIT = False
RUN_CRITIC_AUDIT = False
RUN_CRITIC_FIXED_DATA_TEST = False
RUN_CRITIC_OPTUNA = False
RUN_HEAD_NORMALIZATION_TEST = False
RUN_NORMALIZATION_OPTUNA = False
RUN_GRADIENT_DIAGNOSTICS = False
RUN_GRADIENT_OPTUNA = False
RUN_FIXED_ROLLOUT_ACTOR_TEST = False
RUN_CPU_VALIDATION = False
RUN_CPU_SMOKE_TRAINING = False
RUN_GPU_BENCHMARK = False
RUN_GPU_COMPARISON = False
APPROVE_GPU_COMPARISON = False
RUN_EXTENDED_TRAINING = False
APPROVE_EXTENDED_TRAINING = False
RUN_FINAL_EVALUATION = False
RUN_CRITIC_ANALYSIS = False
RUN_ADVANTAGE_ANALYSIS = False
RUN_GRADIENT_ANALYSIS = False
RUN_PLOT_EXPORT = False
RUN_VIDEO_EXPORT = False
RUN_RESULT_ARCHIVE = False
RESUME_OPTUNA_STUDY = True
RESUME_INTERRUPTED_TRIAL = False

DEVICE = 'cuda:0'
GPU_CONDITIONS = CONDITIONS
N_ENVS, N_STEPS = 64, 64
TRAIN_SEED, TOTAL_TIMESTEPS = 42, 65536
N_EVAL_EPISODES = 20
EVAL_INTERVALS = [0,16384,32768,49152,65536]
EXTENDED_TIMESTEPS = 262144
STUDY_TRIALS = {'K':10,'N':10,'G':10}
CHECKPOINTS = []
ARCHIVE_KIND = 'summary'
ROOT = PROJECT/'runs'
CRITIC, NORMALIZER, SURGERY = DEFAULT_CRITIC, DEFAULT_NORMALIZER, DEFAULT_SURGERY

def require_cuda():
    device = torch.device(DEVICE)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('CUDA device is required')
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise RuntimeError(f'Unknown CUDA device {device}')
    return str(device)

def progress(message):
    from IPython.display import clear_output
    clear_output(wait=True)
    print(message,flush=True)

print(sys.executable, hardware())
""")
section('3. v22保存データの監査','全評価と全64 rolloutを集計します。','if RUN_V22_AUDIT or RUN_CRITIC_AUDIT:\n    audit()')
section('4. Critic実装の監査','既存Optimizer、目的関数とEVの条件を確認します。',"if RUN_CRITIC_AUDIT:\n    reports()\n    print((ROOT/'reports/critic_audit.md').read_text())")
section('5. 全rolloutの再分析','保存済み原ログからRMSEとEVを可視化します。','if RUN_CRITIC_ANALYSIS:\n    audit()\n    plots()')
section('6. 固定データによるCritic学習','保持レーン外の誤差を確認します。','if RUN_CRITIC_FIXED_DATA_TEST:\n    fixed_tests()\n    w2_rare_critic()')
section('7. Optimizer分離','Aは旧処理、B以降では独立クリップを使用します。')
section('8. Return正規化とPopArt','GAEは元の報酬スケールで計算します。')
section('9. Critic Optuna','K StudyをSQLiteで管理します。',"if RUN_CRITIC_OPTUNA:\n    study('K',STUDY_TRIALS['K'],RESUME_OPTUNA_STUDY)")
section('10. Head別Advantage正規化','信頼度と下限はrollout単位で固定します。',"if RUN_NORMALIZATION_OPTUNA:\n    study('N',STUDY_TRIALS['N'],RESUME_OPTUNA_STUDY)")
section('11. 希少Head','無イベント時にも限定したbootstrap信号を残します。','if RUN_HEAD_NORMALIZATION_TEST:\n    actor_tests()')
section('12. 勾配競合','Safety/Timeを固定診断で二分しました。','if RUN_GRADIENT_DIAGNOSTICS:\n    split_diagnostic()')
section('13. PCGrad','Cの混合Advantageと共通のclipping maskを使います。',"if RUN_GRADIENT_OPTUNA:\n    study('G',STUDY_TRIALS['G'],RESUME_OPTUNA_STUDY)")
section('14. 固定rolloutによるActor更新','Checkpointの収集時方策を復元します。','if RUN_FIXED_ROLLOUT_ACTOR_TEST:\n    actor_tests()\n    w2_actor_diagnostic()')
section('15. CPU回帰','保存報酬、物理同値、終端、勾配式とPopArtを確認します。','if RUN_CPU_VALIDATION:\n    validate(legacy=True)')
section('16. CPU短時間学習','通常45秒の環境で64×64を使用します。',"""
if RUN_CPU_SMOKE_TRAINING:
    for c in CONDITIONS:
        train(c,ROOT/'cpu'/c,budget=N_ENVS*N_STEPS,n=N_ENVS,steps=N_STEPS,
              seeds=SEEDS[:1],points=(),resume=RESUME_INTERRUPTED_TRIAL,progress=progress)
""")
section('17. GPUベンチマーク','短いCUDA rolloutで進捗と性能を測定します。',"""
if RUN_GPU_BENCHMARK:
    train('V23-A',ROOT/'benchmark',require_cuda(),n=N_ENVS,steps=2,budget=N_ENVS*2,seeds=[],points=())
""")
section('18. GPU比較学習','明示承認とCUDAが必要です。',"""
def gpu_run(c,folder,budget,resume):
    return train(c,folder,require_cuda(),n=N_ENVS,steps=N_STEPS,budget=budget,seed=TRAIN_SEED,
                 critic=CRITIC,normalizer=NORMALIZER,surgery=SURGERY,seeds=SEEDS[:N_EVAL_EPISODES],
                 points=EVAL_INTERVALS,resume=resume,progress=progress)
if RUN_GPU_COMPARISON and APPROVE_GPU_COMPARISON:
    outcomes=[gpu_run(c,ROOT/'gpu'/c,TOTAL_TIMESTEPS,RESUME_INTERRUPTED_TRIAL) for c in GPU_CONDITIONS]
    assert len({x['initial_actor'] for x in outcomes})==1
if RUN_EXTENDED_TRAINING and APPROVE_EXTENDED_TRAINING:
    import shutil
    require_cuda()
    for c in GPU_CONDITIONS:
        folder=ROOT/'extended'/c
        if not folder.exists():
            shutil.copytree(ROOT/'gpu'/c,folder)
        gpu_run(c,folder,EXTENDED_TIMESTEPS,True)
""")
section('19. 評価','CHECKPOINTSに指定されたモデルを共通seedで再評価します。',"""
from evaluation22 import evaluation
from algorithm23 import StablePPO, MultiPPO
def replay(path,videos=False):
    f=Path(path)
    if not f.is_absolute():
        f=PROJECT/f
    condition=read(f.parent/'config.json')['condition']
    model=(MultiPPO if condition=='V23-A' else StablePPO).load(f,device='cpu')
    _,cfg,region,sensors,_=load()
    out=ROOT/('videos' if videos else 'evaluation_replay')/condition/f.stem
    result={}
    for mode,stochastic in [('deterministic',False),('stochastic',True)]:
        result[mode]=evaluation(model,'V22-D',cfg,region,sensors,'cpu',SEEDS[:N_EVAL_EPISODES],stochastic,
                                SPEC,output=out/mode,videos=videos)
    write(out/'metrics.json',result)
    return out
if RUN_FINAL_EVALUATION:
    for file in CHECKPOINTS:
        replay(file)
""")
section('20. Critic・Advantage・勾配分析','保存ログを再利用します。','if RUN_ADVANTAGE_ANALYSIS or RUN_GRADIENT_ANALYSIS:\n    actor_tests()\n    split_diagnostic()')
section('21. グラフと動画','該当しないイベントは動画manifestで未観測とします。',"""
if RUN_PLOT_EXPORT:
    plots()
if RUN_VIDEO_EXPORT:
    from IPython.display import Video,display
    for file in CHECKPOINTS:
        folder=replay(file,True)
        for movie in sorted(folder.rglob('*.mp4')):
            display(Video(str(movie),embed=True))
""")
section('22. レポート','保存ログから現在のレポートを更新します。','if RUN_PLOT_EXPORT or RUN_RESULT_ARCHIVE:\n    reports()')
section('23. ZIP','Summary、Full Logs、Models and Videosを指定できます。','if RUN_RESULT_ARCHIVE:\n    print(archive(ARCHIVE_KIND))')
notebook=dict(cells=cells,nbformat=4,nbformat_minor=5,
              metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
for index,cell in enumerate(cells):
    cell['id']=f'v23-cell-{index}'
    if cell['cell_type']=='code':
        compile(cell['source'],'notebook','exec')
Path(__file__).with_name(name).write_text(json.dumps(notebook,ensure_ascii=False,indent=2)+'\n')
