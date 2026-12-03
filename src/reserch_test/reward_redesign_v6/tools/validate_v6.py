from check import activate,ROOT

archive=activate()
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.state import dump
from single_pickplace.validation_v6 import validate

validate(TwistConfig(**archive['config']),archive['region'],Sensors(),archive['witnesses'],
         progress=lambda rows:dump(ROOT/'reward_validation.json',rows))
