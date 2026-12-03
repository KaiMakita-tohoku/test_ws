import sys
from check import ROOT,activate
a=activate()
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.state import dump
from single_pickplace.validation_v11 import validate
b=sys.argv[1]
validate(TwistConfig(**a['config']),a['region'],Sensors(),[],behaviors=(b,),
         progress=lambda rows:dump(ROOT/f'{b}.json',rows))
