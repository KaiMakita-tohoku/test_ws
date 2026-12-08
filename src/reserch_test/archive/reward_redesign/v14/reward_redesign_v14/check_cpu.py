import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

HERE=Path(__file__).resolve().parent
nb=json.loads((HERE.parent/'planar_grasp_colab_single_ppo_reward_redesign_v14.ipynb').read_text())
torch.set_num_threads(1)
with TemporaryDirectory() as tmp:
    os.chdir(tmp)
    scope={}
    for cell in nb['cells']:
        source=''.join(cell['source']).replace('RUN_REWARD_SMOKE = False','RUN_REWARD_SMOKE = True')
        exec(source,scope)
    folder=next(p for p in Path(tmp).glob('reward_redesign_v14_*') if p.is_dir())
    result=json.loads((folder/'smoke/comparison_receipts.json').read_text())
    assert len(result)==4 and all(r['transitions']==128 and r['optimizer_epochs']==3 for r in result.values())
    (HERE/'comparison_receipts.json').write_text(json.dumps(result,indent=2))
    import zipfile
    with zipfile.ZipFile(next(Path(tmp).glob('*_results.zip'))) as z:
        assert z.testzip() is None
