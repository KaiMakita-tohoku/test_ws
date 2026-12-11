"""Build the local, notebook-first v21 experiment."""
import json
from pathlib import Path
from textwrap import dedent

cells=[]
def cell(kind, source):
    entry=dict(cell_type=kind,metadata={},id=f'v21-{len(cells):02d}',
               source=dedent(source).strip().splitlines(keepends=True))
    if kind=='code':
        compile(''.join(entry['source']),entry['id'],'exec')
        entry.update(outputs=[],execution_count=None)
    cells.append(entry)

def section(title, description, source):
    cell('markdown',f'## {title}\n\n{description}')
    cell('code', source)

cell('markdown','''# 0. v21 ローカル報酬最適化

単一Actor・単一Criticの通常PPOで、v20-Dから報酬重みだけを変更する。固定軌跡のStage 1と、物理性能で選ぶStage 2・3を区別する。既存の研究記録と実験結果を保持する。''')

section('1. Python KernelとCUDA','既存の仮想環境を確認する。依存を自動インストールしない。起動場所がリポジトリ外の場合は環境変数 V21_PROJECT_ROOT またはこのセルの PROJECT_OVERRIDE を設定する。','''
import os
import sys
from pathlib import Path
from importlib.metadata import version
from IPython.display import display, Markdown, Image, Video
import torch

PROJECT_OVERRIDE = None
hint = PROJECT_OVERRIDE or os.environ.get('V21_PROJECT_ROOT')
origins = [Path(hint).expanduser().resolve()] if hint else [Path.cwd(), *Path.cwd().parents]
ROOT = next((candidate for parent in origins
             for candidate in (parent, parent/'src/reserch_test/reward_redesign_v21', parent/'reward_redesign_v21')
             if (candidate/'notebook_workflow.py').is_file()), None)
if ROOT is None:
    raise FileNotFoundError('PROJECT_OVERRIDE にv21ディレクトリまたはリポジトリルートを指定してください。')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from common import BASE, read, write
from notebook_workflow import (Progress, archive_results, benchmark, evaluate_saved,
                               gpu_device, ppo_parallel, regression, study_budget)
from learning import hardware, run
from runtime import load

display({'kernel':sys.executable, 'project':str(ROOT),
         'versions':{p:version(p) for p in ('torch','stable-baselines3','optuna','numpy','ipykernel')},
         'hardware':hardware()})
''')

section('2. 設定と実行フラグ','RUNはすべて既定False。GPU本学習、候補比較、延長にはそれぞれ承認フラグも必要。SQLiteは完了済み試行を保持し、設定Trial数までの不足分を実行する。','''
RUN_DATA_AUDIT = False
RUN_TRAJECTORY_COLLECTION = False
RUN_STAGE2_45S_DIAGNOSTICS = False
RUN_CPU_VALIDATION = False
RUN_REWARD_REPLAY_VALIDATION = False
RUN_OFFLINE_OPTUNA = False
RUN_OFFLINE_ANALYSIS = False
RUN_HISTORICAL_STOP_AUDIT = False
RUN_CORRECTED_STAGE1 = False
APPROVE_STAGE2_ADDITIONAL_REVIEW = False
RUN_HARDWARE_BENCHMARK = False
RUN_PPO_SMOKE_TEST = False
RUN_PPO_OPTUNA = False
APPROVE_PPO_OPTUNA = False
RUN_FINALIST_COMPARISON = False
APPROVE_FINALIST_COMPARISON = False
RUN_EXTENDED_TRAINING = False
APPROVE_EXTENDED_TRAINING = False
RUN_FINAL_EVALUATION = False
RUN_ADVANTAGE_ANALYSIS = False
RUN_VIDEO_EXPORT = False
RUN_RESULT_ARCHIVE = False
RESUME_OPTUNA_STUDY = True
RESUME_INTERRUPTED_TRIAL = False

DEVICE = 'cuda:0'
N_ENVS, N_STEPS = 64, 64
TRAIN_SEED, OPTUNA_SEED = 42, 42
OFFLINE_N_TRIALS, PPO_ADDITIONAL_TRIALS = 3000, 16
CORRECTED_STAGE1_TRIALS = 160
PPO_MIN_TIMESTEPS, PPO_MAX_TIMESTEPS = 16384, 65536
STAGE2_PHASE = 'initial'  # initial: W0–W7 / additional: TPE + pruning
PPO_EVAL_INTERVALS = [0,16384,32768,65536]
FINALIST_COUNT, FINALIST_TIMESTEPS, EXTENDED_TIMESTEPS = 4, 262144, 1048576
OPTUNA_N_WORKERS, N_EVAL_EPISODES = 1, 20
FINAL_TRAIN_SEEDS = [42,142,242]
OFFLINE_SAMPLER, PPO_SAMPLER, PRUNER = 'tpe', 'tpe', 'halving'
TPE_MULTIVARIATE = True
OUTPUT = ROOT/'runs'
STORAGE_URL = f'sqlite:///{OUTPUT/"optuna.sqlite3"}'
OFFLINE_STUDY, PPO_STUDY = 'v21_weights', 'v21_stage2_fixed8'
SEARCH_SPACE = read(ROOT/'configs/search_space_weights.json')
CHECKPOINTS = []
CHECKPOINT_REWARD_OVERRIDE = None  # 旧V20-Dを評価する場合は BASE
INTERRUPTED_DIRECTORY = None
EXTENSION_DIRECTORY = None
ANALYSIS_DIRECTORY = ROOT/'runs/full_rollout_cpu/checkpoints/v21_full_cpu_ppo/trial_00000'
COLLECTION_CHECKPOINT = None
COLLECTION_STEPS = 50
VIDEO_DIAGNOSTIC_REPLAY = False
SMOKE_ID = 'local_smoke'
EVALUATION_DEVICE = 'cpu'
DATASET = OUTPUT/'datasets'

def local_path(value):
    path=Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT/path).resolve()
settings = read(ROOT/'configs/default.json')
if not 1 <= N_EVAL_EPISODES <= min(len(settings[k]) for k in ('stage2_seeds','stage3_seeds','test_seeds')):
    raise ValueError('評価seed数が設定の範囲外です。')
for key in ('stage2_seeds','stage3_seeds','test_seeds'):
    settings[key] = settings[key][:N_EVAL_EPISODES]
settings.update(envs=N_ENVS,rollout=N_STEPS,seed=TRAIN_SEED,sampler_seed=OPTUNA_SEED,
                budget=PPO_MAX_TIMESTEPS,evaluation_every=PPO_MIN_TIMESTEPS,
                eval_points=PPO_EVAL_INTERVALS,min_steps=PPO_MIN_TIMESTEPS,
                ppo_sampler=PPO_SAMPLER,pruner=PRUNER,checkpoint_every=N_ENVS*N_STEPS)
torch.set_num_threads(settings['threads'])
display({'baseline':BASE,'search_space':SEARCH_SPACE,'stage2':settings,'storage':STORAGE_URL})
''')

section('3. v20監査','RUN_DATA_AUDITでGPUログを再集計。保存済み集計は再計算せず表示できる。','''
from analysis import audit
if RUN_DATA_AUDIT:
    audit(OUTPUT)
if RUN_HISTORICAL_STOP_AUDIT:
    from stop_audit import collect_audit
    from historical_stop_replay import representative_replays
    audit_result=collect_audit(OUTPUT/'stage2_diagnostics')
    representative_replays(OUTPUT/'stage2_diagnostics')
    display({k:{'source_files':len(v['source']),'saved_motion':len(v['saved_motion'])}
             for k,v in audit_result.items()})
if (OUTPUT/'audit.json').exists():
    display({k:v['evaluations']['65536'] for k,v in read(OUTPUT/'audit.json').items()})
''')
section('4. 報酬・環境・評価式','固定ランタイムのV20-D制御、147次元観測、5次元行動を共有する。以下の評価式設定は学習報酬から独立し、すべてのTrialに共通適用する。','''
from reward import GROUPS, environment
from learning import score
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
import inspect
# 最高段階のみを採用。安全性違反は0点。到達距離による補助点は最大0.02。
SCORE_SPEC = {'success':1.,'grasp':.70,'normal_grasp':.50,'entry':.30,
              'near_10cm':.15,'near_30cm':.05,'distance_bonus':.02}
settings['score_spec'] = SCORE_SPEC
display(GROUPS)
print(inspect.getsource(score))
''')
section('5. CPU軌跡収集','RUN_TRAJECTORY_COLLECTIONで20 seedの停止・決定論・確率探索を追加収集し、圧縮軌跡と分割済み特徴行列を保存する。探索済みStudyのデータを変えた場合はStudy名も変える。','''
from dataset import collect, prepare
if RUN_TRAJECTORY_COLLECTION:
    print(collect(DATASET,local_path(COLLECTION_CHECKPOINT) if COLLECTION_CHECKPOINT else None,COLLECTION_STEPS))
    print('dataset trajectories:',len(prepare(DATASET)))
if RUN_STAGE2_45S_DIAGNOSTICS:
    from stage2_diagnostics import collect_45s, display_values
    checkpoint=ROOT.parent/'reward_redesign_v20_20261210_130231_824474/comparison/V20-D/model.zip'
    destination=OUTPUT/'stage2_diagnostics'
    destination.mkdir(parents=True,exist_ok=True)
    display(display_values(collect_45s(destination,checkpoint)))
    display(read(destination/'near_dwell.json'))
''')
section('6. 報酬分解・再採点検証','RUN_REWARD_REPLAY_VALIDATIONで基準・変更重みの軌跡、実報酬、時間精算を照合し、JSONを保存する。','''
from analysis import validation
if RUN_REWARD_REPLAY_VALIDATION:
    validation(OUTPUT)
    display(read(OUTPUT/'reward_validation.json'))
''')
section('7. CPU回帰試験','RUN_CPU_VALIDATIONで保存済み回帰48件とv21テストを実行する。','''
if RUN_CPU_VALIDATION:
    cpu_tests = regression(OUTPUT)
    write(OUTPUT/'notebook_regression.json',{'tests':cpu_tests,'passed':True})
''')
section('8. Stage 1 オフラインOptuna','RUN_OFFLINE_OPTUNAで固定軌跡の不足Trialを評価し、SQLiteとPareto JSONを保存する。GPU学習は行わない。','''
from offline import study
if RUN_OFFLINE_OPTUNA:
    if not (DATASET/'features.npz').exists():
        prepare(DATASET)
    remaining=study_budget(STORAGE_URL,OFFLINE_STUDY,OFFLINE_N_TRIALS,RESUME_OPTUNA_STUDY)
    if remaining:
        progress=Progress(remaining)
        result=study(DATASET,STORAGE_URL,OFFLINE_STUDY,SEARCH_SPACE,remaining,OPTUNA_SEED,
                     settings['startup_trials'],random=OFFLINE_SAMPLER=='random',
                     on_trial=progress.trial,multivariate=TPE_MULTIVARIATE)
        display({k:result[k] for k in ('trials','feasible','front')})
    else:
        print('設定済み試行数に到達済みです。')
if RUN_CORRECTED_STAGE1:
    from corrected_stage1 import run_corrected
    corrected=run_corrected(OUTPUT,CORRECTED_STAGE1_TRIALS)
    display({k:corrected[k] for k in ('study','completed','all_conditions')})
    display(read(OUTPUT/'stage2_diagnostics/corrected_linear_program.json'))
''')
section('9. Pareto Front・重み重要度','RUN_OFFLINE_ANALYSISで既存StudyからPNGを生成・表示する。学習や報酬探索を再実行しない。','''
from notebook_workflow import visualize
if RUN_OFFLINE_ANALYSIS:
    visualize(OUTPUT,STORAGE_URL,OFFLINE_STUDY)
    candidate_file=DATASET/f'{OFFLINE_STUDY}_pareto.json'
    if candidate_file.exists():
        display(read(candidate_file)['candidates'])
''')
section('10. CPU・GPUベンチマーク','RUN_HARDWARE_BENCHMARKでCPUと利用可能な選択GPUを測定し、JSONを保存する。CUDAがなければCPUだけ測定する。','''
if RUN_HARDWARE_BENCHMARK:
    display(benchmark(OUTPUT,'cpu'))
    if torch.cuda.is_available():
        display(benchmark(OUTPUT,gpu_device(DEVICE)))
''')
section('11. Stage 2 PPO探索と短縮試験','RUN_PPO_SMOKE_TESTはCPUの2 Trial。initialではW0〜W7を65,536遷移までPruningなしで比較する。W3は診断専用。additionalは8条件の完了と修正版Stage 1の確認・追加承認後のみ有効。GPU実行はRUN_PPO_OPTUNAとAPPROVE_PPO_OPTUNAの両方が必要。','''
from stage2 import run_stage2
display(read(ROOT/'configs/stage2_initial.json'))
if RUN_PPO_SMOKE_TEST:
    smoke=settings|{'smoke':True,'envs':64,'rollout':4,'budget':512,
                    'checkpoint_every':256,'evaluation_every':512,'eval_points':[0,512],'log_rollouts':True,
                    'stage2_seeds':settings['stage2_seeds'][:2]}
    from learning import ppo_study
    name=f'v21_notebook_{SMOKE_ID}'
    remaining=study_budget(STORAGE_URL,name,2,RESUME_OPTUNA_STUDY)
    if remaining:
        progress=Progress(remaining)
        smoke_study=ppo_study(OUTPUT/'checkpoints',STORAGE_URL,name,SEARCH_SPACE,smoke,'cpu',remaining,
                              None,progress.rollout,progress.trial)
if RUN_PPO_OPTUNA and APPROVE_PPO_OPTUNA:
    target_device=gpu_device(DEVICE)
    if RESUME_INTERRUPTED_TRIAL:
        folder=local_path(INTERRUPTED_DIRECTORY)
        prior=read(folder/'provenance.json')
        run(folder,prior['weights'],prior['settings'],target_device,prior['seed'],resume=True,
            progress=Progress(1).rollout)
    else:
        if not RESUME_OPTUNA_STUDY:
            raise ValueError('The fixed queue uses a persistent Study; change PPO_STUDY to start a separate run.')
        run_stage2(OUTPUT,STORAGE_URL,PPO_STUDY,SEARCH_SPACE,settings,target_device,
                   STAGE2_PHASE,PPO_ADDITIONAL_TRIALS,OPTUNA_N_WORKERS,
                   review_approved=APPROVE_STAGE2_ADDITIONAL_REVIEW)
elif RUN_PPO_OPTUNA:
    print('PPO本探索には承認フラグが必要です。')
''')
section('12. Stage 3 候補比較・延長','候補比較と延長はそれぞれのRUNとAPPROVEが必要。比較は独立した初期重み、延長は保存モデルとOptimizerを使う。環境状態はresetされる。','''
import optuna
if RUN_FINALIST_COMPARISON and APPROVE_FINALIST_COMPARISON:
    device=gpu_device(DEVICE)
    candidates=[BASE,BASE|{k:BASE[k]*2 for k in ('distance','direction','entry')}]
    try:
        finished=optuna.load_study(study_name=PPO_STUDY,storage=STORAGE_URL)
    except KeyError:
        pass
    else:
        complete=[t for t in finished.get_trials(states=[optuna.trial.TrialState.COMPLETE])
                  if t.user_attrs.get('role')!='diagnostic_only']
        candidates.extend(BASE|t.params for t in sorted(complete,key=lambda t:-t.value))
    candidates=[w for i,w in enumerate(candidates) if w not in candidates[:i]][:FINALIST_COUNT]
    for i,weights in enumerate(candidates):
        for seed in FINAL_TRAIN_SEEDS:
            folder=OUTPUT/'finalists'/f'candidate_{i}_seed_{seed}'
            latest=folder/'latest.json'
            if latest.exists() and read(latest)['steps']>=FINALIST_TIMESTEPS:
                continue
            run(folder,weights,settings|{'budget':FINALIST_TIMESTEPS},device,seed,
                resume=latest.exists(),stage3=True,progress=Progress(1).rollout)
if RUN_EXTENDED_TRAINING and APPROVE_EXTENDED_TRAINING:
    folder=local_path(EXTENSION_DIRECTORY)
    prior=read(folder/'provenance.json')
    run(folder,prior['weights'],prior['settings']|{'budget':EXTENDED_TIMESTEPS},
        gpu_device(DEVICE),prior['seed'],resume=True,stage3=True,progress=Progress(1).rollout)
''')
section('13. 独立seedでの評価','RUN_FINAL_EVALUATIONでCHECKPOINTSを独立seedにより決定論・確率的に評価し、物理指標のJSONを保存する。','''
if RUN_FINAL_EVALUATION:
    if not CHECKPOINTS:
        raise ValueError('CHECKPOINTS を指定してください。')
    for checkpoint in CHECKPOINTS:
        path,metrics=evaluate_saved(local_path(checkpoint),OUTPUT/'evaluation',settings['test_seeds'],
                                    EVALUATION_DEVICE,weights=CHECKPOINT_REWARD_OVERRIDE)
        display({'output':str(path),'episodes':{k:len(v) for k,v in metrics.items()}})
''')
section('14. Advantage・成分別診断','RUN_ADVANTAGE_ANALYSISで保管済みPPOの生Advantageと報酬成分を表示する。単一CriticのAdvantageは成分へ分割しない。必要な全rolloutの観測・log-prob勾配がない場合は成分別勾配を未算出とする。','''
from notebook_workflow import analyze_learning
if RUN_ADVANTAGE_ANALYSIS:
    analyze_learning(local_path(ANALYSIS_DIRECTORY),OUTPUT/'figures')
''')
section('15. 学習結果と可視化','RUN_OFFLINE_ANALYSISで保存済み結果のグラフや試行要約を表示する。Stage 2未実行の条件には結果を作成しない。','''
if RUN_OFFLINE_ANALYSIS:
    from notebook_workflow import compare_learning
    compare_learning(OUTPUT)
    for figure in sorted((OUTPUT/'figures').glob('*.png')):
        display(Image(filename=str(figure)))
''')
section('16. 動画出力','RUN_VIDEO_EXPORTでCHECKPOINTSを評価して代表動画を保存・再生する。成功が未観測の場合は到達した代表試行を表示する。履歴の診断動画も表示できる。','''
if RUN_VIDEO_EXPORT:
    if CHECKPOINTS:
        for checkpoint in CHECKPOINTS:
            path,metrics=evaluate_saved(local_path(checkpoint),OUTPUT/'videos',settings['test_seeds'],
                EVALUATION_DEVICE,video=True,weights=CHECKPOINT_REWARD_OVERRIDE)
            print('搬送成功件数',sum(r['success'] for r in metrics['deterministic']))
            for video in sorted(path.glob('*.mp4')):
                display(Video(str(video),embed=True))
    elif VIDEO_DIAGNOSTIC_REPLAY:
        from notebook_workflow import diagnostic_video
        display(Video(str(diagnostic_video(OUTPUT)),embed=True))
    else:
        print('既存動画。保存済みV20-D方策と診断コントローラを別々に表示します。')
        for name in ('v20_deterministic_policy.mp4','v20_diagnostic_transport.mp4'):
            display(Video(str(ROOT/'reports'/name),embed=True))
''')
section('17. 保存とアーカイブ','RUN_RESULT_ARCHIVEでSQLiteの一貫したスナップショット、モデル、ログ、図、動画をZIPにまとめる。','''
if RUN_RESULT_ARCHIVE:
    print(archive_results(OUTPUT,STORAGE_URL))
''')
section('18. 研究の総括','固定軌跡と実際の方策性能を区別する。既存の検証と今回の出力先を確認する。','''
report=ROOT/'reports/stage1_results.md'
if report.exists():
    display(Markdown(report.read_text()))
print('現在の出力先',OUTPUT)
''')

output=Path(__file__).with_name('planar_grasp_single_ppo_reward_redesign_v21.ipynb')
output.write_text(json.dumps(dict(cells=cells,metadata={
    'kernelspec':{'display_name':'Python (.venv)','language':'python','name':'python3'},
    'language_info':{'name':'python','file_extension':'.py'}},nbformat=4,nbformat_minor=5),
    ensure_ascii=False,indent=1)+'\n')
