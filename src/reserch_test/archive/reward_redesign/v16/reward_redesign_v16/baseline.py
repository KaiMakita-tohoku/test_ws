"""Compare the archived conditions against the v16 runtime configuration."""
from dataclasses import asdict,replace
import json
from pathlib import Path
import sys
import zipfile

here=Path(__file__).resolve().parent
sys.argv=[sys.argv[0],'baseline']
import run_cpu as runtime
from single_pickplace.archive_analysis import NAME
from single_pickplace.integration_v15 import settings
from single_pickplace.workflow import validation_fingerprint
from single_pickplace.state import dump

path=here.parent/NAME
if not path.is_file():
    path=here.parent/'archive/experiment_results'/NAME
new=json.loads((here/'cpu_smoke.json').read_text())
old_dir=here.parent/'reward_redesign_v15'
if not old_dir.is_dir():
    old_dir=here.parent/'archive/reward_redesign/v15/reward_redesign_v15'
old=json.loads((old_dir/'cpu_smoke.json').read_text())
gamma,reward,frequency,_,_=settings('V15-B')
config=replace(runtime.cfg,gamma=gamma,seed=42,learning_rate=1e-4,n_epochs=3,release_at_delivery=False)
to_json=lambda x:json.loads(json.dumps(x))
results={}
with zipfile.ZipFile(path) as z:
    for a,b,workspace in (('V16-A','V15-B',False),('V16-C','V15-D',True)):
        task=json.loads(z.read(f'comparison/{b}_task.json'))
        proof=json.loads(z.read(f'comparison/{b}/protocol.json'))
        check={
            'reward':task['reward']==to_json(asdict(reward)),
            'settlement':task['settle_failure_time'] is True,
            'workspace':task['workspace'] is workspace,
            'distance':task['distance_mode']=='D0',
            'sensors':task['sensors']==to_json(asdict(runtime.sensors)),
            'dynamics':task['environment_sha256']==validation_fingerprint(config,runtime.reg),
            'optimizer_config':proof['config']==to_json(asdict(config)),
            'dose':task['transitions']==65536 and proof['rollout_steps_per_robot']==64==proof['robots'],
            'evaluation':proof['selection_seeds']==list(range(20000,20020)),
            'exploration':proof['initial_exploration']['use_sde'] and proof['initial_exploration']['sde_sample_freq']==frequency,
            'cost_limit':task['cost_options']=={'cost_limit':.30},
            'cpu_updated_weights':new[a]['final']==old[b]['final'],
        }
        assert all(check.values()),check
        results[a]=dict(reference=b,checks=check,archived_initial_hash=proof['initial_weight_hash'])
dump(here/'baseline_verification.json',results)
