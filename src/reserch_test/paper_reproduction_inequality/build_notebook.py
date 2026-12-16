from pathlib import Path
import json

ROOT=Path(__file__).resolve().parent

def build():
    previous=ROOT.parent/'paper_reproduction_retreat'
    paper=ROOT.parent/'paper_reproduction_gpu'
    c=json.loads((ROOT.parent/'reproduction_C_mobile_ppo_batch.ipynb').read_text())
    def source(i):return ''.join(c['cells'][i]['source'])
    def read(path):return path.read_text()
    cells=[]
    def add(kind,id,body):
        cell=dict(cell_type=kind,id=id,metadata={},source=body.splitlines(keepends=True))
        if kind=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('markdown','intro','# C-I / C-IR\n\n固定高さの離散不等式制約付きアーム。学習は明示的な実行フラグで開始。\n')
    add('code','settings',"""TASK_MODE = 'C_IR'
DEVICE = 'cuda:0'
TRAINING_PRESET = 'STANDARD'  # STANDARD / FAST128 / FAST256 / FAST512
SEED = 42
TOTAL_TIMESTEPS = 3_000_000
RUN_CPU_VALIDATION = True
RUN_CUDA_VALIDATION = True
RUN_STANDARD_CUDA_SMOKE = False
RUN_LONG_CUDA_COMPARISON = False
RUN_CUDA_PROFILE = False
RUN_BENCHMARK = False
RUN_STANDARD_BENCHMARK = False
RUN_PRESET_BENCHMARK = False
BENCHMARK_PRESETS = ['STANDARD','FAST128','FAST256','FAST512']
BENCHMARK_STANDARD_NUM_ENVS = [64]
RUN_TRAINING = False
RESUME_TRAINING = False
CHECKPOINT_PATH = None
RUN_EVALUATION = False
GENERATE_VIDEOS = False
EXPORT_RESULTS = True
BENCHMARK_NUM_ENVS = [64,128,256,512,1024,2048,4096]
MODE = 'C'
""")
    add('code','reference',source(3)+source(4)+source(5).split('# CPU smoke test')[0])
    model=json.loads(read(paper/'robot_model/arm_model.json'))
    kin=read(paper/'robot_model/arm_torch.py').replace(
        "model_file=Path(__file__).with_name('arm_model.json')","model").replace(
        "        model=json.loads(Path(model_file).read_text())\n","")
    drive=read(previous/'batched_drive.py').replace('from tensor_physics import rotate, polygons_overlap\n','')
    retreat=read(previous/'retreat_task.py').replace('    from tensor_physics import polygons_overlap\n','')
    add('code','physics',f'ARM_MODEL_DATA={model!r}\n'+kin+'\n'+read(paper/'tensor_physics.py')+'\n'+drive+'\n'+retreat)
    add('code','environment', '\n'.join(read(ROOT/x) for x in ('arm.py','fingers.py','environment.py')))
    add('code','ppo',read(paper/'learning.py')+'\n'+read(ROOT/'workflow.py'))
    add('code','setup',read(ROOT/'setup_cell.py'))
    add('code','validation',read(ROOT/'validate_cell.py'))
    prepare, rest = read(ROOT/'run_cell.py').split('# --- standard smoke ---\n',1)
    smoke, run = rest.split('# --- benchmark and training ---\n',1)
    add('code','prepare',prepare)
    add('code','standard-smoke',smoke)
    add('code','run',run)
    n=dict(nbformat=4,nbformat_minor=5,metadata=c['metadata'],cells=cells)
    (ROOT.parent/'reproduction_C_inequality_retreat_gpu.ipynb').write_text(json.dumps(n,ensure_ascii=False)+'\n')

if __name__=='__main__':
    build()
