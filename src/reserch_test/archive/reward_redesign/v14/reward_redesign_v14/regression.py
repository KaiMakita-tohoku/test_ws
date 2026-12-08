import json
from pathlib import Path
import unittest

import torch

here=Path(__file__).resolve().parent
root=here.parent
tests=root/'archive/reward_redesign/v12/reward_redesign_v12/tests'
nb=json.loads((root/'planar_grasp_colab_single_ppo_reward_redesign_v14.ipynb').read_text())
exec(''.join(nb['cells'][1]['source']),{})
torch.set_num_threads(1)
result=unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(tests)))
raise SystemExit(not result.wasSuccessful())
