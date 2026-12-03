"""Replay the same A seeds and fixed actions under archived/current simulators."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
p=argparse.ArgumentParser();p.add_argument('--baseline',action='store_true');p.add_argument('--output',required=True);a=p.parse_args()
import torch,numpy as np
torch.set_num_threads(1)
if a.baseline:
 archive=json.loads((ROOT/'baseline/archive.json').read_text());ns={};exec(archive['loader'],ns);ns['NotebookBundleLoader'](archive['sources'],archive['packages']).install()
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.env import MixedTaskEnv,Phase
from dataclasses import replace
c=replace(TwistConfig(**json.loads((ROOT/'configs/default_config.json').read_text())),duration=.2)
e=MixedTaskEnv(c,20,'cpu',Phase('A',(1.,0.,0.)),(),auto_reset=False)
try:
 e._reset_indices(list(range(20)),list(range(81,101)))
 initial=e.observation().cpu().numpy().tolist();total=np.zeros(20)
 for _ in range(2):obs,r,done,info=e.step(np.c_[np.full(20,-1.),np.zeros((20,4))]);total+=r
 result={'initial_observations':initial,'terminal_observations':obs.tolist(),'returns':total.tolist(),
         'reasons':[i['reason'] for i in info]}
finally:e.close()
Path(a.output).write_text(json.dumps(result))
