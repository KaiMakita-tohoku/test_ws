"""Exact one-rollout collection/update clocks, without tracemalloc overhead."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
p=argparse.ArgumentParser();p.add_argument('--baseline',action='store_true');p.add_argument('--output',required=True);a=p.parse_args()
import torch
torch.set_num_threads(1)
if a.baseline:
 archive=json.loads((ROOT/'baseline/archive.json').read_text());ns={};exec(archive['loader'],ns);ns['NotebookBundleLoader'](archive['sources'],archive['packages']).install()
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.env import MixedTaskEnv,Phase
from single_pickplace.training import make_model
from stable_baselines3.common.callbacks import BaseCallback
from dataclasses import replace
class Clock(BaseCallback):
 def _on_step(self):return True
 def _on_rollout_start(self):self.started=time.perf_counter()
 def _on_rollout_end(self):self.collection=time.perf_counter()-self.started
c=replace(TwistConfig(**json.loads((ROOT/'configs/default_config.json').read_text())),duration=.2,n_epochs=1,batch_size=64)
env=MixedTaskEnv(c,64,'cpu',Phase('bench',(1.,0.,0.),pickup_only=True),(),seed=81)
try:
 model=make_model(env,c,81,rollout_steps=2);clock=Clock();original=model.train;updates=[]
 def timed_train():
  t=time.perf_counter();original();updates.append(time.perf_counter()-t)
 model.train=timed_train
 model.learn(128,callback=clock)
 result={'version':'v1' if a.baseline else 'v2','robots':64,'seed':81,'rollout_steps':2,'transitions':128,
  'collection_seconds':clock.collection,'steps_per_second':128/clock.collection,'ppo_update_seconds':updates[0],
  'tracemalloc_enabled':False,'scope':'one actual collected PPO rollout; initial reset excluded'}
finally:env.close()
Path(a.output).write_text(json.dumps(result,indent=2));print(result)
