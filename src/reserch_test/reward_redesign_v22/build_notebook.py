"""Rebuild the authored local notebook (no network, no execution)."""
import json
from pathlib import Path
from textwrap import dedent

cells=[]
def add(kind,source):
    body=dedent(source).strip()
    record=dict(cell_type=kind,metadata={},id=f'v22-{len(cells):02d}',source=body.splitlines(keepends=True))
    if kind=='code':
        compile(body,record['id'],'exec')
        record.update(execution_count=None,outputs=[])
    cells.append(record)

def section(name,description,source):
    add('markdown',f'## {name}\n\n{description}')
    add('code',source)

add('markdown',"""# v22 モバイルマニピュレータ比較
単一Actorによる移動把持・搬送。A→Bで価値推定、B→CでAdvantage、C→Dで距離報酬構造を比較する。CPU検証と物理方策の成否を区別する。""")
section('2. ローカル環境と設定','リポジトリの仮想環境を使う。別ディレクトリではV22_PROJECT_ROOTを指定する。全実行・承認フラグは既定False。','''
from pathlib import Path
import os,sys
from IPython.display import display,Image,Video
p=Path(os.environ.get('V22_PROJECT_ROOT',Path.cwd())).expanduser().resolve()
ROOT=next((q for root in (p,*p.parents)
    for q in (root,root/'src/reserch_test/reward_redesign_v22',root/'reward_redesign_v22')
    if (q/'core.py').exists() and (q/'provenance.py').exists()),None)
if ROOT is None:
    raise FileNotFoundError('Set V22_PROJECT_ROOT to the project checkout or the v22 directory')
sys.path.insert(0,str(ROOT))
from experiment import CONDITIONS,POINTS,SEEDS,load,read,train,hardware,cpu_smoke
from rewards22 import DEFAULT
from provenance import hashes
import torch
torch.set_num_threads(1)
OUTPUT=ROOT/'runs'
RUN_V21_AUDIT=False
RUN_W2_EVENT_ANALYSIS=False
RUN_CPU_VALIDATION=False
RUN_REWARD_REPLAY_VALIDATION=False
RUN_REWARD_OPTUNA=False
RUN_MIXING_DIAGNOSTICS=False
RUN_CPU_SMOKE_TRAINING=False
RUN_GPU_BENCHMARK=False
RUN_GPU_COMPARISON=False
APPROVE_GPU_COMPARISON=False
RUN_EXTENDED_TRAINING=False
APPROVE_EXTENDED_TRAINING=False
RUN_FINAL_EVALUATION=False
RUN_ADVANTAGE_ANALYSIS=False
RUN_GRADIENT_ANALYSIS=False
RUN_PLOT_EXPORT=False
RUN_VIDEO_EXPORT=False
RUN_RESULT_ARCHIVE=False
RESUME_OPTUNA_STUDY=True
RESUME_INTERRUPTED_TRIAL=False
DEVICE='cuda:0'
GPU_CONDITIONS=CONDITIONS
N_ENVS,N_STEPS=64,64
TRAIN_SEED,TOTAL_TIMESTEPS,N_EVAL_EPISODES=42,65536,20
EVAL_INTERVALS=POINTS
R_TRIALS=220
M_TRIALS=20
EXTENSION_CONDITION='V22-D'
EXTENDED_TIMESTEPS=262144
CHECKPOINTS=[]
ARCHIVE_KINDS=['summary']
MIXING=dict(alpha=[1,1,1,1],floor=.25,clip=5.,mode='confidence')
selection=OUTPUT/'optuna'/'selected_reward.json'
REWARD_SPEC=read(selection)['spec'] if selection.exists() else DEFAULT
display(hardware())
print('Kernel',sys.executable,'| reward',REWARD_SPEC,'| mixing',MIXING)
''')
section('3. v21の保全監査','主要ファイルを事前SHA-256と照合する。','''
if RUN_V21_AUDIT:
    baseline=read(OUTPUT/'v21_sha256_before.json')
    assert hashes()==baseline
    print(len(baseline),'files unchanged')
''')
section('4. W2把持経験','v21全条件を再集計し、W2イベントの固定観測と生行動をチェックポイントで再評価する。','''
if RUN_W2_EVENT_ANALYSIS:
    from audit_v21 import audit
    result=audit(True)
    display([{k:e[k] for k in ('step','lane','episode','unsafe')} for e in result['grasp_reward_events']])
''')
section('5. 報酬構造','A–CはW2、Dは距離項だけを変更する。方向、進入、分岐時の物理終了は既存条件を維持する。','''
from experiment import W2
display(W2)
''')
section('6. 価値Head','Criticのみ4出力。Actor MLP、行動層、gSDEを新規初期化し、同一seedのActorハッシュを照合する。','''
from core import HEADS
display(HEADS)
''')
section('7. GAEとMixing','成分別GAEの和を同じ価値予測による通常GAEと照合する。Bはミニバッチ正規化、C/Dの統計はrollout固定。','''
print('M0 / confidence',MIXING)
''')
section('8. CPU回帰','v21アーカイブ回帰とv22数値検証を実行する。','''
if RUN_CPU_VALIDATION:
    from notebook_workflow import regression
    from validation import validate
    regression(OUTPUT)
    display(validate(OUTPUT/'validation.json'))
''')
section('9. 固定軌跡','正しい停止、報酬同値とPBRSの終端処理を確認する。','''
if RUN_REWARD_REPLAY_VALIDATION:
    from validation import validate
    from search import replay_sets,replay_report
    display(validate(OUTPUT/'validation.json'))
    display(replay_report(replay_sets(),REWARD_SPEC))
''')
section('10. Study R','20 Trialの動作確認後にPilotへ進む。SQLiteは既存件数から不足分を実行する。','''
if RUN_REWARD_OPTUNA:
    from search import reward_search
    target=OUTPUT/'optuna'
    if (target/'studies.sqlite3').exists() and not RESUME_OPTUNA_STUDY:
        raise ValueError('Use a new output directory for a fresh Study')
    REWARD_SPEC=reward_search(target,R_TRIALS)
    display(REWARD_SPEC)
''')
section('11. Study M','CPU短縮学習済みの実rolloutを使用。探索目標は一次近似の勾配と稀少Head増幅であり、成功率ではない。','''
if RUN_MIXING_DIAGNOSTICS:
    from search import mixing_search
    base=OUTPUT/'cpu_selected/V22-C'
    display(len(mixing_search(OUTPUT/'optuna',base/'rollouts/000000128.npz',base/'checkpoint_0.zip',M_TRIALS).trials))
''')
section('12. CPU短縮学習','64環境で全4条件の更新・保存・復元を実行する。既存証跡がある場合は出力を上書きしない。','''
if RUN_CPU_SMOKE_TRAINING:
    from datetime import datetime
    display(cpu_smoke(OUTPUT/('cpu_notebook_'+datetime.now().strftime('%Y%m%d_%H%M%S'))))
''')
section('13. GPUベンチマーク','利用可能なCUDAを必須とする。','''
from notebook_workflow import gpu_device,benchmark
if RUN_GPU_BENCHMARK:
    display(benchmark(OUTPUT,gpu_device(DEVICE)))
''')
section('14. GPU比較と延長','初回は各65,536遷移。二重フラグが必要。復元時は環境がresetされる。','''
def progress(condition,steps,target,elapsed):
    start=progress.starts.setdefault(condition,0)
    rate=(steps-start)/max(elapsed,1e-6)
    progress.display.update(f'{condition} {steps:,}/{target:,} | {elapsed:.0f} s | 残り約 {(target-steps)/max(rate,1e-6):.0f} s')
progress.starts={}
if RUN_GPU_COMPARISON and APPROVE_GPU_COMPARISON:
    device=gpu_device(DEVICE)
    if not selection.exists():
        raise RuntimeError('CPU reward selection is required')
    progress.display=display('開始',display_id=True)
    initials=[]
    for name in GPU_CONDITIONS:
        folder=OUTPUT/'gpu'/name
        resume=RESUME_INTERRUPTED_TRIAL and folder.exists()
        if resume:
            progress.starts[name]=read(folder/'latest.json')['steps']
        if resume and progress.starts[name]>=TOTAL_TIMESTEPS:
            initials.append(read(folder/'initial.json')['actor_sha256'])
            continue
        out=train(name,folder,device,N_ENVS,N_STEPS,TOTAL_TIMESTEPS,TRAIN_SEED,REWARD_SPEC,MIXING,
                  seeds=SEEDS[:N_EVAL_EPISODES],points=EVAL_INTERVALS,resume=resume,progress=progress)
        initials.append(out['initial_actor'])
        assert len(set(initials))==1
if RUN_EXTENDED_TRAINING and APPROVE_EXTENDED_TRAINING:
    device=gpu_device(DEVICE)
    name=EXTENSION_CONDITION
    folder=OUTPUT/'gpu'/name
    saved=read(folder/'config.json')
    progress.starts[name]=read(folder/'latest.json')['steps']
    progress.display=display('延長',display_id=True)
    train(name,folder,device,saved['n'],saved['steps'],EXTENDED_TIMESTEPS,saved['seed'],
          saved['spec'],saved['mixing'],seeds=SEEDS[:N_EVAL_EPISODES],points=(EXTENDED_TIMESTEPS,),resume=True,progress=progress)
''')
section('15. 評価','保存時の実験設定を読み込み、決定論と確率的評価を再実行する。','''
def evaluate_checkpoint(file,videos):
    import json
    from stable_baselines3 import PPO
    from core import MultiPPO
    from evaluation22 import evaluation
    from experiment import write
    _,config,region,sensors,_=load()
    checkpoint=Path(file).expanduser()
    if not checkpoint.is_absolute():
        checkpoint=ROOT/checkpoint
    settings=read(checkpoint.parent/'config.json')
    name=settings['condition']
    model=(PPO if name=='V22-A' else MultiPPO).load(checkpoint,device='cpu')
    folder=OUTPUT/('videos' if videos else 'evaluation')/name/checkpoint.stem
    if videos:
        rows=evaluation(model,name,config,region,sensors,'cpu',SEEDS[:N_EVAL_EPISODES],False,
                        settings['spec'],output=folder,videos=True)
    else:
        rows={m:evaluation(model,name,config,region,sensors,'cpu',SEEDS[:N_EVAL_EPISODES],s,
                          settings['spec']) for m,s in [('deterministic',False),('stochastic',True)]}
    write(folder/'evaluation.json',rows)
    return folder
if RUN_FINAL_EVALUATION:
    for path in CHECKPOINTS:
        print(evaluate_checkpoint(path,False))
''')
section('16. Advantageと勾配','ロールアウトの保存済み数値と一次近似の勾配を集計する。','''
if RUN_ADVANTAGE_ANALYSIS or RUN_GRADIENT_ANALYSIS:
    from export22 import aggregate
    display(list(aggregate(OUTPUT)))
''')
section('17. 図','PNGと元データを保存して表示する。','''
if RUN_PLOT_EXPORT:
    from export22 import aggregate
    aggregate(OUTPUT)
    for path in sorted((OUTPUT/'figures').glob('*.png')):
        display(Image(filename=str(path)))
''')
section('18. 動画','CHECKPOINTSに初期・中間・最終モデルを設定する。未観測のイベントはmanifestに明記する。','''
if RUN_VIDEO_EXPORT:
    for path in CHECKPOINTS:
        folder=evaluate_checkpoint(path,True)
        for movie in sorted(folder.glob('*.mp4')):
            display(Video(filename=str(movie),embed=True))
''')
section('19. 結果レポート','CPU検証・設計・W2分析を表示する。GPU未実行状態は結果に明記する。','''
for name in ('executive_summary.md','validation_report.md','limitations.md'):
    report=ROOT/'reports'/name
    if report.exists():
        from IPython.display import Markdown
        display(Markdown(report.read_text()))
''')
section('20. ZIP','Summary、Full Logs、Models and Videosを選択可能。SQLiteはbackup APIを使う。','''
if RUN_RESULT_ARCHIVE:
    from export22 import archive
    for kind in ARCHIVE_KINDS:
        display(archive(OUTPUT,kind))
''')

output=Path(__file__).with_name('planar_grasp_single_ppo_reward_redesign_v22.ipynb')
output.write_text(json.dumps(dict(cells=cells,metadata={
    'kernelspec':{'display_name':'Python (.venv)','language':'python','name':'python3'},
    'language_info':{'name':'python','file_extension':'.py'}},nbformat=4,nbformat_minor=5),
    ensure_ascii=False,indent=1)+'\n')
