"""Create paired summary and figure from measured CPU traces."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def collect():
    data={}
    for mode in ('R0','R1','R2'):
        raw=json.loads((ROOT/f'paired_{mode}.json').read_text())
        data[mode]={}
        for case,row in raw.items():
            trace=row['trace']
            grasp=next((r for r in trace if r['reward_components']['grasp']>0),None)
            entry=next((r for r in trace if r['ir_break_detected']),None)
            data[mode][case]=dict(discounted=row['discounted'],end=row['end'],
                sensor_grasp=trace[-1]['sensor_grasp_ever'],truth_grasp=any(r['truth_held'] for r in trace),
                normal_entry=any(r['ever_normal_entry'] for r in trace),
                first_ir_rtg=None if entry is None else entry['discounted_return_to_go'],
                first_grasp_rtg=None if grasp is None else grasp['discounted_return_to_go'],
                min_ee_distance_m=min(r['ee_distance_m'] for r in trace),
                grasp_events=sum(r['reward_components']['grasp']>0 for r in trace),
                ir_events=sum(r['reward_components']['ir_first']>0 for r in trace))
    return data


def main():
    results=collect()
    (ROOT/'paired_summary.json').write_text(json.dumps(results,indent=2))
    keys=list(results['R2'])
    indices=np.arange(len(keys))
    fig,ax=plt.subplots(figsize=(9,5))
    for i,(name,data) in enumerate(results.items()):
        ax.barh(indices+(i-1)*.24,[data[k]['discounted'] for k in keys],height=.22,label=name)
    ax.set_yticks(indices,keys)
    ax.set_xlabel('Discounted return, same initial state')
    ax.axvline(0,color='black',lw=.6)
    ax.legend()
    fig.tight_layout();fig.savefig(ROOT/'paired_returns.png',dpi=160)


if __name__=='__main__':
    main()
