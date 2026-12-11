"""Read immutable v17 experiment evidence."""
from collections import Counter
import gzip
from pathlib import Path
import json
from zipfile import ZipFile

import numpy as np

from .state import dump


def analyze(path, out):
    out=Path(out)
    result={}
    event={}
    with ZipFile(path) as z:
        for name in ('V17-B','V17-C','V17-D'):
            def read(file):
                return json.loads(z.read(f'{name}/{file}.json'))
            def lines(file):
                key=f'{name}/{file}.jsonl'
                return [json.loads(line) for line in z.read(key).splitlines()] if key in z.namelist() else []
            result[name]=r={'training':read('training_report'),'evaluation':{},
                'sac':lines('sac_updates'),'constraint':lines('constraint_updates'),
                'control':lines('control_updates'),'replay':{}}
            for step in (32768,65536):
                rows=[ep['full'] for ep in read(f'evaluation_{step}')['episodes']]
                metrics={key:float(np.mean([row[key] for row in rows])) for key in
                    ('ee_min','grasp_min','speed','ee_speed','stop','base_motion_m','ee_motion_m',
                     'orbit_turns','departure','projection','fallback','entry','ir','grasp','success')}
                metrics['termination']=dict(Counter(row['reason'] for row in rows))
                r['evaluation'][step]=metrics
                replay=read(f'replay_{step}')
                for record in replay['events'].values():
                    p=record['uniform_probability']
                    record['sampling_ratio']=record['probability']/p if p else None
                r['replay'][step]=replay
            if name=='V17-C':
                transition=r['training']['first_events']['grasp']
                with z.open(f'{name}/event_windows.jsonl.gz') as raw,gzip.open(raw,'rt') as handle:
                    for line in handle:
                        window=json.loads(line)
                        center=next(row for row in window['rows'] if row['step']==window['center'])
                        if 'grasp' in window['events'] and center['transition']==transition:
                            event=dict(transition=transition,window=window,center=center,rare_replay=[
                                row for row in lines('rare_replay') if row['transition']==transition])
                            break
    dump(out/'v17_gpu_analysis.json',result)
    dump(out/'v17_grasp_event.json',event)
    return result,event
