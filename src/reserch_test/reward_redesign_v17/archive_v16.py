"""Read the v16 archive without extraction or modification."""
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

from .state import dump


def analyze(path, output):
    rows = {}
    event = {}
    with ZipFile(path) as archive:
        members=set(archive.namelist())
        for name in ('V16-B','V16-D'):
            prefix=f'comparison/{name}/'
            rows[name]={}
            for filename in ('training_report.json','learning_curve.json','constraint_updates.jsonl',
                             'workspace_updates.jsonl','ppo_updates.jsonl','velocity_updates.jsonl',
                             'approach_events.jsonl','grasp_events.jsonl'):
                member=prefix+filename
                if member in members:
                    raw=archive.read(member)
                    rows[name][filename]=(json.loads(raw) if filename.endswith('.json') else
                                          [json.loads(line) for line in raw.splitlines()])
        prefix='comparison/V16-D/'
        grasps=rows['V16-D'].get('grasp_events.jsonl',[])
        if grasps:
            record=grasps[0]
            transition=record['steps']-64+record['lane']+1
            with archive.open(prefix+'event_windows.jsonl.gz') as compressed:
                with gzip.open(compressed,'rt') as handle:
                    for line in handle:
                        window=json.loads(line)
                        centers=[r for r in window['rows'] if r['step']==window['center']]
                        if centers and centers[0]['transition']==transition and 'moving_grasp' in window['events']:
                            event=dict(record=record,center=centers[0],window=window)
                            break
    dump(Path(output)/'v16_gpu_analysis.json',rows)
    dump(Path(output)/'v16_grasp_event.json',event)
    return rows,event


def replay_checkpoint(config, region, sensors, archive_path, checkpoint, deterministic, output):
    """Run a diagnostic replay from the trusted ZIP without replacing event evidence."""
    from io import BytesIO
    from .constrained import LagrangianPPO
    from .exploration_v16 import simulate, SEEDS

    with ZipFile(archive_path) as archive:
        model=LagrangianPPO.load(BytesIO(archive.read(f'comparison/V16-D/{checkpoint}.zip')),
                                 device='cpu')
    result=simulate(config,region,sensors,'qp',True,SEEDS,0,model=model,deterministic=deterministic)
    result['checkpoint_steps']=model.num_timesteps
    mode='deterministic' if deterministic else 'stochastic'
    dump(Path(output)/f'replay_{checkpoint}_{mode}.json',result)
    return result
