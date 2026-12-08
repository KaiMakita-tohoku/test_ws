"""Read the v15 archive without changing models or logged events."""
from collections import Counter
import gzip
import json
from pathlib import Path
import zipfile

import numpy as np

NAME='reward_redesign_v15_20261206_181438_03ce92c9_results.zip'
EVENTS={'V15-B':(), 'V15-C':(33600,58752), 'V15-D':(9536,13824)}


def analyze(path,output):
    output=Path(output)
    runs={}
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        for mode,expected in EVENTS.items():
            def load(name):
                content=z.read(f'comparison/{mode}/'+name)
                if name.endswith('.gz'):
                    content=gzip.decompress(content)
                return list(map(json.loads,content.splitlines())) if 'jsonl' in name else json.loads(content)
            def optional(name):
                return load(name) if f'comparison/{mode}/{name}' in z.namelist() else []
            windows=optional('event_windows.jsonl.gz')
            events=[]
            for event in optional('grasp_events.jsonl'):
                step,lane=event['steps'],event['lane']
                rows={}
                for win in windows:
                    if not win['rows'] or win['rows'][0]['lane']!=lane:
                        continue
                    center=next((r for r in win['rows'] if r['step']==win['center']),None)
                    if center is None:
                        continue
                    if any(r['info']['sensor_grasp_this_step'] and (r['transition']-1)//64*64+64==step
                           for r in win['rows']):
                        rows.update({r['transition']:r for r in win['rows']})
                ordered=[rows[k] for k in sorted(rows)]
                for i,row in enumerate(ordered):
                    planned=row['info']['action_adapter'].get('planned')
                    # DLS writes (target - start_reference) / 1.8. The start
                    # reference is observable only with the previous saved row.
                    row['derived_pre_cert_goal_rad']=None
                    if i and planned is not None and row['step']==ordered[i-1]['step']+1:
                        prev=ordered[i-1]['info']['arm_reference_rad']
                        row['derived_pre_cert_goal_rad']=(np.asarray(prev)+1.8*np.asarray(planned)).tolist()
                terminal=next((r for r in ordered if r['done']),None)
                center=next((r for r in ordered if r['info']['sensor_grasp_this_step'] and
                             (r['transition']-1)//64*64+64==step),None)
                held=[] if center is None else [r for r in ordered if r['step']>=center['step']
                                               and r['episode']==center['episode'] and r['info']['sensor_grasp']]
                events.append(dict(grasp_log=event,center=center,rows=ordered,
                      final_observed=terminal['info']['reason'] if terminal else None,
                      held_observed_seconds=max(0.,held[-1]['info']['duration_s']-center['info']['duration_s']) if held else None,
                      held_observed_distance_m=max(0.,held[-1]['info']['path_length_m']-center['info']['path_length_m']) if held else None))
            assert tuple(x['grasp_log']['steps'] for x in events)==expected
            curve={r['training_timesteps']:r['independent_evaluation']['original_start'] for r in load('learning_curve.json')}
            ends=Counter()
            for r in load('rollout_mixture.jsonl'):
                ends.update(r['mixture_accounting']['by_initial_state']['A']['termination_counts'])
            action=load('workspace_updates.jsonl')
            report=load('training_report.json')
            runs[mode]=dict(transitions=report['training_timesteps'],initial=report['initial_weight_hash'],
                termination_counts=ends,evaluation=curve,events=events,action=action,
                ppo=load('ppo_updates.jsonl'),constraint=optional('constraint_updates.jsonl'),
                approach=optional('approach_events.jsonl'))
    from .state import dump
    dump(output/'v15_gpu_analysis.json',runs)
    return runs
