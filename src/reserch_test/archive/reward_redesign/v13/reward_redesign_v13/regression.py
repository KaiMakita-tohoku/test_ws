"""Run archived baseline regression tests against the v13 embedded runtime."""
import json
from pathlib import Path
import unittest
import torch

here=Path(__file__).resolve().parent
root=here.parent
source=root/'reward_redesign_v12'
if not source.is_dir():
    source=root/'archive/reward_redesign/v12/reward_redesign_v12'
nb=json.loads((root/'planar_grasp_colab_single_ppo_reward_redesign_v13.ipynb').read_text())
exec(''.join(nb['cells'][1]['source']),{})
torch.set_num_threads(1)
suite=unittest.defaultTestLoader.discover(str(source/'tests'))
result=unittest.TextTestRunner(verbosity=1).run(suite)
raise SystemExit(not result.wasSuccessful())
