from check import activate,ROOT
a=activate()
from single_pickplace.exploration import compare
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.state import dump
import sys
mode=sys.argv[1]
dump(ROOT/f'exploration_{mode}.json',compare(TwistConfig(**a['config']),a['region'],modes=(mode,)))
