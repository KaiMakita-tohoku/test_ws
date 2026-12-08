"""Replay the archived V15-B model using the unchanged angle adapter."""
from io import BytesIO
from pathlib import Path
import sys
import zipfile

import torch

here=Path(__file__).resolve().parent
sys.argv=[sys.argv[0],'replay']
import run_cpu as env
from single_pickplace.archive_analysis import NAME
from single_pickplace.constrained import LagrangianPPO
from single_pickplace.exploration_v16 import simulate,SEEDS
from single_pickplace.state import dump

source=here.parent/NAME
if not source.is_file():
    source=here.parent/'archive/experiment_results'/NAME
with zipfile.ZipFile(source) as archive:
    model=LagrangianPPO.load(BytesIO(archive.read('comparison/V15-B/1_transport_single_ppo.zip')),device='cpu')
torch.set_num_threads(1)
for deterministic in (True,False):
    result=simulate(env.cfg,env.reg,env.sensors,'angle',True,SEEDS,0,model=model,deterministic=deterministic)
    dump(here/f'v15_b_replay_{deterministic}.json',result)
