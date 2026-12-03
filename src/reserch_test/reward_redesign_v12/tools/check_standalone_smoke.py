"""Run the embedded v11 training cell after copying only its notebook."""
import json,os
from pathlib import Path
from tempfile import TemporaryDirectory
from build_notebook import DEST,ROOT

with TemporaryDirectory() as tmp:
    folder=Path(tmp)
    copy=folder/DEST.name
    copy.write_bytes(DEST.read_bytes())
    os.chdir(folder)
    cells=json.loads(copy.read_text())['cells']
    ns={}
    # Dependencies are already installed in the test interpreter.
    exec(''.join(cells[2]['source']),ns)
    exec(''.join(cells[3]['source']).replace('RUN_REWARD_SMOKE = False','RUN_REWARD_SMOKE = True'),ns)
    report=next(folder.glob('reward_redesign_v11_*/smoke/training_report.json'))
    output=json.loads(report.read_text())
    assert output['training_timesteps']==128
    target=ROOT/'validation'/'standalone_cpu_smoke.json'
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(report.read_bytes())
print('Standalone CPU PPO passed')
