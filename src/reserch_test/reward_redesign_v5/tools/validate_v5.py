"""CPU probes with matched seeds and unchanged actions within each condition."""
import sys
from check import activate,ROOT

a=activate()
from single_pickplace.exploration import compare,high_speed_controller
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.state import dump

mode=sys.argv[1]
horizon=float(sys.argv[2]) if len(sys.argv)>2 else .5
command=len(sys.argv)>3 and sys.argv[3]=='command'
sample=('stop','reach','object','ee_only','low_tangent','high_tangent','fast','spin_collision',
        'avoid','low_ee','high_ee','away','random') if len(sys.argv)<3 else ('fast','spin_collision','low_tangent','high_tangent','reach')
coefficient={'R4a':5.,'R5a':2.5,'R5b':0.,'R5c':0.}
r=dict(linear_base=coefficient[mode],prediction_horizon=horizon,prediction_command=command)
out=compare(TwistConfig(**a['config']),a['region'],modes=(mode,),behaviors=sample,
            reward_overrides={mode:r},driver=high_speed_controller)
name=f'validation_{mode}' if len(sys.argv)<3 else f'forecast_{horizon:g}_{"command" if command else "velocity"}'
dump(ROOT/f'{name}.json',out)
