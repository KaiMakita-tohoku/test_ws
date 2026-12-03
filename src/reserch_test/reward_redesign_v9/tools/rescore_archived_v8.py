"""Refresh v9 scores from saved v8 replay geometry without stepping again."""
import gzip
import json
from check import ROOT,activate
activate()
from single_pickplace.validation_v9 import summarize

for mode in ('R8a','R8b','R8c'):
    path=ROOT/f'v8_collision_{mode}_summary.json'
    summary=json.loads(path.read_text())
    with gzip.open(ROOT/f'v8_collision_{mode}.json.gz','rt') as stream:
        archive=json.load(stream)
    for row,seed,trace in zip(summary,archive['seeds'],archive['traces']):
        assert row['seed']==seed
        normalized=[]
        for sample in trace:
            parts=dict(sample['reward_components'])
            parts.update(base=0.,clearance_static=0.,clearance_linear=0.,clearance_angular=0.,
                         obstacle_entry=-2.*sample['entry_increment'][0])
            normalized.append(dict(sample,reward_components=parts))
        result=summarize(mode,seed,normalized,.1)
        row.update(returns=result['returns'],baseline_components=result['baseline_components'])
    path.write_text(json.dumps(summary,indent=2))
