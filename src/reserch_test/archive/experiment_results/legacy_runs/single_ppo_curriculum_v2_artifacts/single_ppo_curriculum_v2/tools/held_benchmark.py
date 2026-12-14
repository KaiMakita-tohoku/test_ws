import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
p=argparse.ArgumentParser();p.add_argument('--baseline',action='store_true');p.add_argument('--output',required=True);a=p.parse_args()
import torch,numpy as np
torch.set_num_threads(1)
if a.baseline:
 archive=json.loads((ROOT/'baseline/archive.json').read_text());namespace={};exec(archive['loader'],namespace);namespace['NotebookBundleLoader'](archive['sources'],archive['packages']).install()
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.rl.planar_grasp.env import PlanarGraspEnv
from single_pickplace.state import reference_state,relocate
c=TwistConfig(**json.loads((ROOT/'configs/default_config.json').read_text()));sample=json.loads((ROOT/'configs/reference_samples.json').read_text())[0]
s=reference_state(sample,c);env=PlanarGraspEnv(c);rows=[]
try:
 for seed,distance in [(81,.3),(82,.7),(83,1.5)]:
  t=time.perf_counter();kwargs={} if a.baseline else {'validator':env}
  state=relocate(s,c,distance,np.random.default_rng(seed),**kwargs)
  rows.append({'seed':seed,'distance':distance,'seconds':time.perf_counter()-t,'base_pose':state['drive']['base_pose'],
               'object_xy':state['object_xy'],'time':state['drive']['time']})
finally:env.close()
Path(a.output).write_text(json.dumps({'version':'v1' if a.baseline else 'v2','rows':rows},indent=2));print(rows)
