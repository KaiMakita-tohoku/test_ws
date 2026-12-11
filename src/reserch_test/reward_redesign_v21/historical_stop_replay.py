"""Replay representative stop controllers from frozen historical sources on CPU."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import ast
import json
import os
import subprocess
import sys

from common import HERE, write


def replay(path,version):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    contents=json.loads(path.read_text())
    bundle=None
    for cell in contents['cells']:
        if cell['cell_type']!='code':
            continue
        try:
            block=ast.parse(''.join(cell['source']))
        except SyntaxError:
            continue
        for node in block.body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ARCHIVE' for t in node.targets):
                if isinstance(node.value,ast.Call) and node.value.args:
                    bundle=json.loads(ast.literal_eval(node.value.args[0]))
                    break
        if bundle:
            break
    if not bundle or not {'sources','config','region'}<=bundle.keys():
        raise ValueError('Frozen sources/config were not found')
    with TemporaryDirectory(prefix='v21-history-stop-') as temp:
        for key,src in bundle['sources'].items():
            p=Path(temp).joinpath(*key.split('.'))
            target=(p/'__init__.py' if any(k.startswith(key+'.') for k in bundle['sources'])
                    else p.with_suffix('.py'))
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text(src)
        sys.path.insert(0,temp)
        from single_pickplace.rl.planar_grasp.config import TwistConfig
        from single_pickplace.sensors import Sensors
        from single_pickplace.transport import TransportEnv, Reward
        from single_pickplace.workflow import action_controller
        config=TwistConfig(**bundle['config'])
        env=TransportEnv(config,1,'cpu',bundle['region'],Reward(),Sensors(),
                         auto_reset=False,evaluation=True,**({'capture_trace':True} if version>=4 else {}))
        try:
            env._reset_indices([0],[20000])
            projection=action_controller('stop')
            driver='workflow.action_controller'
            if 6<=version<=14:
                from single_pickplace.exploration import high_speed_controller
                rng=np.random.default_rng(42)
                def projection(obs,step,env):
                    return high_speed_controller(env,'stop',rng)[0]
                driver='exploration.high_speed_controller'
            elif version>=19:
                from single_pickplace.diagnostics_v19 import normal_actions
                rng=np.random.default_rng(42)
                def projection(obs,step,env):
                    return normal_actions(env,'initial_stop',step,rng)[0]
                driver='diagnostics_v19.normal_actions'
            before=env.pose[0].cpu().numpy().copy()
            speed,yaw,pose,controls=[],[],[before],[]
            for i in range(10):
                action=np.asarray(projection(None,i,env),dtype=float)
                _,_,done,info=env.step(action.reshape(1,5))
                controls.append(action[:2].tolist())
                state=info[0]
                speed.append(state.get('base_speed'))
                # The environment tensor is the realized control velocity after physics.
                yaw.append(state.get('base_angular_velocity'))
                pose.append(env.pose[0].cpu().numpy().copy())
                if done[0]:
                    break
            delta=np.diff(np.asarray(pose),axis=0)
            dt=float(config.dt)
            return dict(driver=driver,seed=20000,allow_reverse=config.allow_reverse,steps=len(delta),
                        first_command=controls[0],commands=controls,
                        max_speed=max(abs(v) for v in speed if v is not None) if any(v is not None for v in speed) else None,
                        max_yaw_rate=max(abs(v) for v in yaw if v is not None) if any(v is not None for v in yaw) else None,
                        max_yaw_rate_from_pose=float(np.abs(delta[:,2]).max()/dt),
                        path_m=float(np.linalg.norm(delta[:,:2],axis=1).sum()),reason=state['reason'],
                        scope='representative_cpu_replay_not_original_telemetry')
        finally:
            env.close()


def representative_replays(output):
    root=HERE.parent
    def one(n):
        paths=sorted(root.glob(f'planar_grasp_colab_single_ppo_reward_redesign_v{n}.ipynb'))
        paths+=sorted((root/'archive/reward_redesign'/f'v{n:02d}').glob('*.ipynb'))
        if not paths:
            return str(n),dict(error='No frozen notebook')
        path=min(paths,key=lambda p: ('extension' in p.name,len(p.name)))
        command=[sys.executable,__file__,str(path),str(n)]
        env=os.environ|{'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
        proc=subprocess.run(command,capture_output=True,text=True,env=env,timeout=60)
        if proc.returncode:
            return str(n),dict(path=str(path.relative_to(root)),error=proc.stderr.strip().splitlines()[-1])
        return str(n),dict(path=str(path.relative_to(root)),**json.loads(proc.stdout.splitlines()[-1]))
    with ThreadPoolExecutor(max_workers=4) as pool:
        evidence=dict(pool.map(one,range(1,21)))
    write(output/'historical_representative_stop_replays.json',evidence)
    return evidence


if __name__=='__main__':
    if len(sys.argv)==3:
        print(json.dumps(replay(Path(sys.argv[1]),int(sys.argv[2]))))
    else:
        good=representative_replays(Path(sys.argv[1]))
        print({n:('error' if 'error' in v else v['path_m']) for n,v in good.items()})
