import sys
from check import activate,ROOT
a=activate()
from single_pickplace.exploration import compare,high_speed_controller
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.state import dump
mode,group=sys.argv[1:]
variants={
 'main':({},('stop','reach','ee_only','fast','fast_brake','low_tangent','high_tangent','turn','spin_collision','high_ee','away','random')),
 'risk_low':({'risk_weight':.15},('reach','fast','high_tangent','high_ee')),
 'risk_high':({'risk_weight':.7},('reach','fast','high_tangent','high_ee')),
 'base_half':({'linear_base':2.5},('reach','fast','high_ee')),
 'base_zero':({'linear_base':0.},('reach','fast','high_ee')),
 'dynamic_off':({'dynamic_weight':0.},('reach','high_tangent','high_ee')),
}
settings,behaviors=variants[group]
data=compare(TwistConfig(**a['config']),a['region'],modes=(mode,),behaviors=behaviors,
             reward_overrides={mode:settings},driver=high_speed_controller)
dump(ROOT/f'validation_{mode}_{group}.json',data)
