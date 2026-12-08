from dataclasses import replace
import sys,json
from check import ROOT,activate
a=activate()
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.diagnostic_trajectories import collect
from single_pickplace.sensors import Sensors
from single_pickplace.state import dump

config=replace(TwistConfig(**a['config']),gamma=.995)
seed=int(sys.argv.pop(1)) if len(sys.argv)>1 and sys.argv[1].isdigit() else 20006
target=ROOT/'branch_world_paths.json'
case={}
for b in sys.argv[1:] or ('branch_continue','branch_stop','branch_short','branch_leave','branch_avoid','branch_bounds'):
    _,trace=collect(config,a['region'],Sensors(),'cpu',b,[seed],210)[0]
    case[b]=[r['exploration_state'][:3] for r in trace]
    dump(ROOT/'branch_world_paths.json',case)
