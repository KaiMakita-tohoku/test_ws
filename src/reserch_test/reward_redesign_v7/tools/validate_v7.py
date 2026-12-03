from pathlib import Path
import sys
from check import activate,ROOT
a=activate()
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.state import dump
from single_pickplace.validation_v7 import validate,BEHAVIORS

group=int(sys.argv[1])
workers=int(sys.argv[2])
dump(ROOT/f'validation_part_{group}.json',
     validate(TwistConfig(**a['config']),a['region'],Sensors(),
              a['witnesses'] if group==0 else [],behaviors=BEHAVIORS[group::workers]))
