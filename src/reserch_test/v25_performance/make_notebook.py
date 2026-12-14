import json
from pathlib import Path
cells=[]
def cell(kind,text):
    data=dict(cell_type=kind,source=text,metadata={},id=f'perf-{len(cells)}')
    if kind=='code':
        compile(text,'notebook','exec')
        data.update(execution_count=None,outputs=[])
    cells.append(data)
cell('markdown','# v25 環境ボトルネック調査\n\n学習とは別のカーネルを使い、対象PCがアイドル時に計測する。既存v25は読み取り専用。')
cell('code',"""from pathlib import Path
import sys
HERE=next(path for root in (Path.cwd(),*Path.cwd().parents)
          for path in (root,root/'src/reserch_test/v25_performance') if (path/'profile_environment.py').exists())
sys.path.insert(0,str(HERE))
from profile_environment import profile,scaling,check_profile_equivalence,resources
from device_profile import matched_devices,update_candidates
from publish_performance import publish
RUN_ENVIRONMENT_PROFILE=False
RUN_SCALING=False
RUN_PPO_CANDIDATES=False
RUN_MATCHED_DEVICES=False
RUN_EQUIVALENCE=False
RUN_EXPORT=False
CPU_THREADS=1
PROFILE_STEPS=8
PROFILE_DEVICE="cpu"
THREAD_SWEEP=(1,2,4,8)
LANE_SWEEP=(1,4,8,16,32,64,128)
REPEATS=3
CUDA='cuda:0'
print(resources())
""")
cell('markdown','## 計測\n\n先に環境単体。スイープで有望な設定だけをPPOで比較する。CPU/CUDAの対照は64×64で、既存のデバイスベンチマークを呼ぶ。')
cell('code',"""if RUN_ENVIRONMENT_PROFILE:
    profile(64,PROFILE_STEPS,CPU_THREADS,PROFILE_DEVICE)
if RUN_SCALING:
    scaling(LANE_SWEEP,THREAD_SWEEP,REPEATS)
if RUN_PPO_CANDIDATES:
    update_candidates(repeats=REPEATS)
if RUN_MATCHED_DEVICES:
    matched_devices(REPEATS,CPU_THREADS,CUDA)
if RUN_EQUIVALENCE:
    print(check_profile_equivalence())
""")
cell('markdown','## 共有ZIP\n\n保存済み計測からMarkdown、図、JSONおよびZIPを再生成する。')
cell('code','if RUN_EXPORT:\n    print(publish())')
Path(__file__).with_name('benchmark_environment_v25.ipynb').write_text(json.dumps(dict(
    cells=cells,nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3'))),
    ensure_ascii=False,indent=2))
