"""Build a self-contained diagnostic notebook without editing the original."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parent

def build():
    original=json.loads((ROOT.parent/'reproduction_C_mobile_ppo_batch.ipynb').read_text())
    def source(index):
        return ''.join(original['cells'][index]['source'])
    cells=[]
    def add(kind,name,src):
        cell=dict(cell_type=kind,id=name,metadata={},source=src.splitlines(keepends=True))
        if kind=='code':
            cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('markdown','intro','# Mobile PPO + 退避\n\nCPU参照版とTorchの退避カーネルを検証します。GPUシミュレータは未完成で、本学習は無効です。\n')
    add('code','config',"""TASK_MODE = 'C_RETREAT'  # C_ORIGINAL or C_RETREAT
MODE = 'C'
DEVICE = 'cuda:0'
ENV_BACKEND = 'torch_cuda'
SEED = 42
NUM_ENVS = 64
N_STEPS = 200
TOTAL_TIMESTEPS = 3_000_000
RETREAT_DISTANCE = .75
RETREAT_CLEARANCE = .20
W_RETREAT = 5.
R_RETREAT_SUCCESS = 10.
RUN_EQUIVALENCE_TESTS = True
RUN_TASK_VALIDATION = True
RUN_BENCHMARK = False
RUN_TRAINING = False
RESUME_TRAINING = False
RUN_EVALUATION = False
GENERATE_VIDEOS = False
EXPORT_RESULTS = False
""")
    add('code','runtime',source(3))
    adapter=source(4).replace('    def reset(self,*,seed=None,options=None):',
        '    def make_physics(self,c):\n        return PlanarGraspEnv(c,record=self.record)\n    def reset(self,*,seed=None,options=None):')
    adapter=adapter.replace('self.e=PlanarGraspEnv(c,record=self.record)','self.e=self.make_physics(c)')
    adapter=adapter.replace('assert x.shape==self.observation_space.shape,(x.shape,self.observation_space.shape)',
                             "assert x.shape==({'A':36,'B':23,'C':13}[self.mode],),x.shape")
    add('code','reference',adapter+source(5).split('# CPU smoke test')[0])
    physics=(ROOT.parent/'paper_reproduction_gpu/tensor_physics.py').read_text()
    task=(ROOT/'retreat_task.py').read_text().replace('    from tensor_physics import polygons_overlap\n','')
    ref=(ROOT/'reference_cell.py').read_text().replace('from retreat_task import RetreatConfig, clearance_to_table, transition\n','')
    add('code','task',physics+'\n'+task+'\n'+ref)
    drive=(ROOT/'batched_drive.py').read_text().replace(
        'from tensor_physics import rotate, polygons_overlap\n','')
    add('code','tensor-drive',drive)
    add('code','tensor-certification',(ROOT/'c2_tensor.py').read_text())
    model_dir=ROOT.parent/'paper_reproduction_gpu/robot_model'
    kin=(model_dir/'arm_torch.py').read_text().replace(
        "model_file=Path(__file__).with_name('arm_model.json')","model").replace(
        '        model=json.loads(Path(model_file).read_text())\n','')
    arm=(ROOT/'batched_arm.py').read_text().replace(
        'from c2_tensor import certify_masked, height_motion\n','').replace(
        'from tensor_physics import quintic, quintic_at\n','')
    model=json.loads((model_dir/'arm_model.json').read_text())
    add('code','tensor-arm',f'ARM_MODEL_DATA = {model!r}\n'+kin+'\n'+arm)
    motion=(ROOT/'motion_batch.py').read_text().replace(
        'from tensor_physics import relative_position_command, rotate\n','')
    add('code','motion-substeps',motion)
    add('code','validation',(ROOT/'validate_cell.py').read_text()+'\n'+
        (ROOT/'drive_validation_cell.py').read_text()+'\n'+
        (ROOT/'arm_validation_cell.py').read_text()+'\nprint(json.dumps(validation,indent=2))\n')
    add('code','gates',"""if TASK_MODE not in ('C_ORIGINAL','C_RETREAT'):
    raise ValueError('Unknown TASK_MODE')
if RUN_TRAINING or RESUME_TRAINING or RUN_BENCHMARK or RUN_EVALUATION or GENERATE_VIDEOS:
    reason = 'CUDA is unavailable' if not torch.cuda.is_available() else 'CUDA trajectory certification and event parity are pending'
    raise RuntimeError('Full GPU environment unavailable: ' + reason)
if EXPORT_RESULTS:
    from datetime import datetime
    from zipfile import ZipFile, ZIP_DEFLATED
    path = Path(f'c_retreat_validation_{datetime.now():%Y%m%d_%H%M%S_%f}_summary.zip')
    with ZipFile(path, 'x', ZIP_DEFLATED) as archive:
        archive.writestr('validation.json', json.dumps(validation, indent=2))
    print(path)
""")
    nb=dict(nbformat=4,nbformat_minor=5,metadata=original['metadata'],cells=cells)
    (ROOT.parent/'reproduction_C_retreat_gpu.ipynb').write_text(json.dumps(nb,ensure_ascii=False)+'\n')

if __name__=='__main__':
    build()
