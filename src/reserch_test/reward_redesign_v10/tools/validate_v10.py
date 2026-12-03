import sys
from check import activate,ROOT
a=activate()
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.state import dump
from single_pickplace.validation_v10 import validate,BEHAVIORS
index,groups=map(int,sys.argv[1:])
validate(TwistConfig(**a['config']),a['region'],Sensors(),a['witnesses'] if index==0 else [],
         behaviors=BEHAVIORS[index::groups],progress=lambda rows:dump(ROOT/f'validation_part_{index}.json',rows))
