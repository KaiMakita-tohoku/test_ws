"""Execute the notebook in fresh Jupyter kernels using the active Python."""
from pathlib import Path
import json
import os
import shutil
import sys
from tempfile import TemporaryDirectory
from ipykernel.inprocess.manager import InProcessKernelManager

root=Path(__file__).resolve().parent
book=json.loads((root/'planar_grasp_single_ppo_reward_redesign_v21.ipynb').read_text())
codes=[(c['id'],''.join(c['source'])) for c in book['cells'] if c['cell_type']=='code']
assert book['nbformat']==4 and len(codes)==18
for name,source in codes:
    compile(source,name,'exec')


def execute(kernel,code,timeout=300):
    request=kernel.execute(code)
    media=set()
    while True:
        msg=kernel.get_iopub_msg(timeout=timeout)
        if msg['parent_header'].get('msg_id')!=request:
            continue
        data=msg['content']
        if msg['msg_type']=='error':
            raise RuntimeError('\n'.join(data['traceback']))
        if msg['msg_type'] in ('display_data','execute_result'):
            media.update(data.get('data',{}))
        if msg['msg_type']=='status' and data['execution_state']=='idle':
            return media


def kernel_at(folder, function):
    original=Path.cwd()
    os.chdir(folder)
    os.environ['V21_PROJECT_ROOT']=str(root)
    km=InProcessKernelManager()
    km.start_kernel()
    client=km.client()
    client.start_channels()
    try:
        function(client)
    finally:
        client.stop_channels()
        shell=type(km.kernel.shell)
        km.shutdown_kernel()
        shell.clear_instance()
        os.chdir(original)


with TemporaryDirectory(prefix='v21-notebook-test-') as temporary:
    temp=Path(temporary)
    data=temp/'output'/'datasets'
    data.mkdir(parents=True)
    for name in ('dataset.json','features.npz'):
        shutil.copy(root/'runs'/'datasets'/name,data/name)
    snippets=dict(codes)
    def smoke(client):
        for name,source in codes:
            execute(client,source)
        execute(client,"assert not any(v for k,v in globals().copy().items() if k.startswith(('RUN_','APPROVE_')))")
        print('Default all cells safe; kernel bootstrap from unrelated CWD',flush=True)
        execute(client,f"OUTPUT=Path({str(temp/'output')!r}); DATASET=OUTPUT/'datasets'; STORAGE_URL=f'sqlite:///{{OUTPUT / \"optuna.sqlite3\"}}'")
        stage=lambda n: codes[n-1][1] # code sections 1 through 18
        execute(client,'RUN_TRAJECTORY_COLLECTION=True\nCOLLECTION_STEPS=2\n'+stage(5))
        execute(client,'RUN_REWARD_REPLAY_VALIDATION=True\n'+stage(6))
        execute(client,'RUN_OFFLINE_OPTUNA=True\nOFFLINE_N_TRIALS=4\n'+stage(8))
        execute(client,'RUN_PPO_SMOKE_TEST=True\n'+stage(11))
        print('CPU collection, reward replay, SQLite offline optimization and 2 CPU PPO trials succeeded',flush=True)
    kernel_at(temp,smoke)
    def restart(client):
        for _,source in codes[:2]:
            execute(client,source)
        execute(client,f"OUTPUT=Path({str(temp/'output')!r}); STORAGE_URL=f'sqlite:///{{OUTPUT / \"optuna.sqlite3\"}}'; DATASET=OUTPUT/'datasets'")
        execute(client,"import optuna\nassert len(optuna.load_study(study_name='v21_weights',storage=STORAGE_URL).trials)==4\n"
                "assert len(optuna.load_study(study_name='v21_notebook_local_smoke',storage=STORAGE_URL).get_trials(states=[optuna.trial.TrialState.COMPLETE]))==2")
        assert 'image/png' in execute(client,'RUN_OFFLINE_ANALYSIS=True\n'+codes[8][1])
        assert 'image/png' in execute(client,'RUN_OFFLINE_ANALYSIS=True\n'+codes[14][1])
        assert 'text/html' in execute(client,"RUN_VIDEO_EXPORT=True\nVIDEO_DIAGNOSTIC_REPLAY=True\n"+codes[15][1])
        execute(client,"from stable_baselines3 import PPO\nload()\n"
                "checkpoint=OUTPUT/'checkpoints/v21_notebook_local_smoke/trial_00000/checkpoint_512.zip'\n"
                "assert PPO.load(checkpoint,device='cpu').num_timesteps==512")
        execute(client,'RUN_RESULT_ARCHIVE=True\n'+codes[16][1])
        assert list((temp/'output').glob('v21_results_*.zip'))
        print('Fresh kernel reopened SQLite and checkpoint; figures, inline video and archive validated',flush=True)
    kernel_at(temp,restart)
