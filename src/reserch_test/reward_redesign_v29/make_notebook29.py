"""Regenerate the local v29 notebook."""
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
cells=[]
def section(title,body,code):
    cells.append(dict(cell_type='markdown', metadata={}, source=f'## {title}\n\n{body}'))
    cells.append(dict(cell_type='code',metadata={},source=code,outputs=[],execution_count=None))

section('1. 概要と設定','Aは関節角、Bは台車相対EE速度、Cは世界軸の絶対EE速度、Dは台車方位軸の絶対EE速度です。Notebookは既定で保存結果の場所を表示します。', '''
from pathlib import Path
import sys
for base in (Path.cwd(), *Path.cwd().parents):
    candidates = (base, base / "src/reserch_test/reward_redesign_v29", base / "reward_redesign_v29")
    directory = next((p for p in candidates if (p / "adapter29.py").exists()), None)
    if directory is not None:
        break
else:
    raise FileNotFoundError("Open this notebook within the experiment workspace")

if str(directory) not in sys.path:
    sys.path.insert(0, str(directory))
import diagnostics29 as diagnostics
import publish29 as publish
from runner29 import MODES, OUT, train
from bounds29 import bounds

RUN_KINEMATICS = False
RUN_TRACKING = False
RUN_DYNAMIC = False
RUN_EXPLORATION_5S = False
RUN_EXPLORATION_45S = False
RUN_CPU_TRAINING = False
RUN_REGRESSION = False
RUN_CPU_EVALUATION = False
RUN_FIGURES = False
RUN_VIDEO = False
RUN_ARCHIVE = False
RUN_GPU_COMPARISON = False
APPROVE_GPU_COMPARISON = False
GPU_CONDITIONS = ()
DEVICE = "cuda:0"
print(OUT)
'''.strip())
section('2. 座標系・追従','解析値、有限差分、ヤコビアン、制御追従を比較します。','''
if RUN_KINEMATICS:
    display(diagnostics.kinematics())
    display(bounds())
if RUN_TRACKING:
    diagnostics.tracking()
'''.strip())
section('3. 物理成立性','保存診断指令と人工初期状態を使用します。学習データから完全に独立しています。',
        'if RUN_DYNAMIC:\n    display(diagnostics.dynamic())')
section('4. 初期探索','5秒20 seedと45秒独立40 seed。C2は全条件でreferenceです。',
        'if RUN_EXPLORATION_5S:\n    diagnostics.exploration("pilot")\nif RUN_EXPLORATION_45S:\n    diagnostics.exploration("independent")')
section('5. CPU短時間学習と回帰','各4,096遷移です。既存CPU結果がある条件は再実行時にスキップします。',
        '''if RUN_CPU_TRAINING:
    for condition in MODES:
        if (OUT / "cpu" / condition / "summary_4096.json").exists():
            print(f"{condition}: existing result")
        else:
            display(train(condition))
if RUN_REGRESSION:
    display(diagnostics.validate_rollouts())
if RUN_CPU_EVALUATION:
    diagnostics.evaluate_cpu()''')
section('6. GPU比較','現時点では保留。承認時のみ明示的に対象条件を入力します。CUDAが必須です。',
        'if RUN_GPU_COMPARISON and APPROVE_GPU_COMPARISON:\n    diagnostics.gpu_comparison(GPU_CONDITIONS, DEVICE, APPROVE_GPU_COMPARISON)')
section('7. 図・動画・ZIP','保存済みデータからShared ZIPを3分割生成します。',
        '''if RUN_FIGURES:
    publish.figures()
if RUN_VIDEO:
    from IPython.display import Video
    display(Video(str(publish.video())))
if RUN_ARCHIVE:
    display(publish.archive())''')
notebook=dict(nbformat=4,nbformat_minor=4,cells=cells,
              metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
(HERE/'planar_grasp_single_ppo_reward_redesign_v29.ipynb').write_text(json.dumps(notebook,ensure_ascii=False,indent=2)+'\n')
