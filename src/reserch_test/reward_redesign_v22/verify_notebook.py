import ast,json,os
from tempfile import TemporaryDirectory
from pathlib import Path
from ipykernel.inprocess.manager import InProcessKernelManager
from provenance import HERE

original=Path.cwd()
book=json.loads((HERE/'planar_grasp_single_ppo_reward_redesign_v22.ipynb').read_text())
with TemporaryDirectory() as scratch:
    os.environ['V22_PROJECT_ROOT']=str(HERE)
    os.chdir(scratch)
    for _ in range(2):
        k=InProcessKernelManager()
        k.start_kernel()
        try:
            for cell in book['cells']:
                if cell['cell_type']=='code':
                    code=''.join(cell['source'])
                    ast.parse(code)
                    outcome=k.kernel.shell.run_cell(code)
                    outcome.raise_error()
            shell=k.kernel.shell.user_ns
            assert all(v is False for key,v in shell.items() if key.startswith(('RUN_','APPROVE_')))
        finally:
            kind=type(k.kernel.shell)
            k.shutdown_kernel()
            kind.clear_instance()
    os.chdir(original)
print('Two fresh in-process Jupyter kernels, all cells safe')
