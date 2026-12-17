"""Generate the CUDA-graph A-I/B-I Notebooks. The source Notebooks are read, never written."""
import json
from pathlib import Path

from source_patches import patched_sources, replace_once

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TARGETS = {
    'reproduction_A_jung_inequality_gpu.ipynb': ('reproduction_A_jung_inequality_fast_gpu.ipynb', 'A-I — jung'),
    'reproduction_B_fastgrasp_inequality_gpu.ipynb': ('reproduction_B_fastgrasp_inequality_fast_gpu.ipynb', 'B-I — fastgrasp'),
}

SETTINGS = '''
# Execution backend. 'GRAPH': the environment step, each PPO minibatch and the
# evaluation step replay CUDA graphs; transitions, updates and evaluations are
# bit-identical to 'EAGER' (the original execution path), only faster.
EXECUTION_BACKEND = 'GRAPH'
RUN_GRAPH_VALIDATION = True   # eager vs graph bitwise check; required before training with GRAPH
'''

INTRO = '''# {title} — CUDA Graph

元Notebook `{source}` と同じ環境・報酬・PPO・評価を、CUDA Graphで実行します。
定数の毎ステップ転送とPythonタプル添字を除き、FingerSweepの逐次判定を同値の状態遷移表に置き換えました。
起動時にeagerとの完全一致を確認してから学習します。生成元は `paper_reproduction_ab_fast/build.py` です。
'''

TRAINING_EDITS = [
    ("        raise RuntimeError('CUDA検証セルを先に実行してください')\n",
     "        raise RuntimeError('CUDA検証セルを先に実行してください')\n"
     "    if use_graph(device) and not ctx.get('GRAPH_VALIDATED'):\n"
     "        raise RuntimeError('CUDA Graphの一致検証を先に通過してください (RUN_GRAPH_VALIDATION)')\n"),
    ("                         reward_weights=env.reward_weights)",
     "                         reward_weights=env.reward_weights,\n"
     "                         execution_backend=ctx.get('EXECUTION_BACKEND','EAGER'))"),
]

# B-I: the generated Notebook runs only the approved Optuna search (main-cell training and evaluation off).
SETTING_OVERRIDES = {
    'reproduction_B_fastgrasp_inequality_gpu.ipynb': [
        ('RUN_TRAINING = True\n', 'RUN_TRAINING = False  # Optuna run only (2026-12-17); main-cell training off\n'),
        ('RUN_EVALUATION = True\n', 'RUN_EVALUATION = False\n'),
        ('GENERATE_VIDEOS = True\n', 'GENERATE_VIDEOS = False\n'),
        ('EXPORT_RESULTS = True\n', 'EXPORT_RESULTS = False\n'),
        # GPU approval 2026-12-17: B-I, 4 weights x 12 trials x 500k = 6M transitions.
        ('RUN_OPTUNA = False\n',
         'RUN_OPTUNA = True     # approved 2026-12-17: B-I, 4 weights x 12 trials x 500k = 6M transitions\n'),
        ("OPTUNA_STUDY_NAME = None          # None: {TASK_MODE}_reward_weights\n",
         "OPTUNA_STUDY_NAME = 'B_I_reward_weights_v1'  # None: {TASK_MODE}_reward_weights\n"),
        ('OPTUNA_TRIALS = 20\n', 'OPTUNA_TRIALS = 12\n'),
        ("OPTUNA_SEARCH_KEYS = None         # None: every weight; or a list of names from REWARD_WEIGHT_DEFAULTS\n",
         "OPTUNA_SEARCH_KEYS = ['radius','base_speed','pregrasp_penalty','approach_velocity']  # None: every weight\n"),
    ],
}

MAIN_EDITS = [
    ("CUDA_VALIDATED=False\n", "CUDA_VALIDATED=False\nGRAPH_VALIDATED=False\n"),
    ("    report['cuda_smoke']=validate_ab(DEVICE)\n    CUDA_VALIDATED=True\n",
     "    report['cuda_smoke']=validate_ab(DEVICE)\n    CUDA_VALIDATED=True\n"
     "    if EXECUTION_BACKEND=='GRAPH' and RUN_GRAPH_VALIDATION:\n"
     "        report['graph_validation']=validate_graph(DEVICE)\n"
     "        GRAPH_VALIDATED=True\n"
     "        print(json.dumps(report['graph_validation'],indent=2),flush=True)\n"),
    ("f'{TASK_MODE}_{TRAINING_PRESET}_{datetime.now():",
     "f'{TASK_MODE}_{TRAINING_PRESET}_{EXECUTION_BACKEND.lower()}_{datetime.now():"),
]


def build(source_name):
    target_name, title = TARGETS[source_name]
    source = ROOT / source_name
    raw = source.read_text()
    notebook = json.loads(raw)
    cells = notebook['cells']
    texts = patched_sources([''.join(c['source']) for c in cells])
    texts[0] = INTRO.format(title=title, source=source_name)
    for old, new in SETTING_OVERRIDES.get(source_name, []):
        texts[1] = replace_once(texts[1], old, new, 'cell 1')
    texts[1] = texts[1].rstrip('\n') + '\n' + SETTINGS
    for old, new in TRAINING_EDITS:
        texts[5] = replace_once(texts[5], old, new, 'cell 5')
    texts[7] = texts[7].rstrip('\n') + '\n\n' + (HERE / 'notebook_validation.py').read_text()
    for old, new in MAIN_EDITS:
        texts[8] = replace_once(texts[8], old, new, 'cell 8')
    for cell, text in zip(cells, texts):
        lines = text.split('\n')
        cell['source'] = [line + '\n' for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
        if cell['cell_type'] == 'code':
            compile(text, cell.get('id', 'cell'), 'exec')
            cell.update(execution_count=None, outputs=[])
    if notebook.get('nbformat_minor', 0) >= 5:
        for cell in cells:
            cell.setdefault('id', f'cell-{cells.index(cell)}')
    target = ROOT / target_name
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n')
    return target


if __name__ == '__main__':
    import sys
    # Optional filter, e.g. `python build.py B` rebuilds only the B Notebook.
    wanted = sys.argv[1:]
    for name in TARGETS:
        if not wanted or any(f'reproduction_{w}_' in name for w in wanted):
            print(build(name))
