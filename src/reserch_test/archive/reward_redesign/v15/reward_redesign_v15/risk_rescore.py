"""Illustrate the constrained objective on v14's fixed CPU trajectories."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
root=HERE.parent
v14=root/'reward_redesign_v14'
if not v14.is_dir():
    v14=root/'archive/reward_redesign/v14/reward_redesign_v14'
data=json.loads((v14/'reward_validation.json').read_text())
gamma=.995
rows=[]
for t in data['cpu_full']:
    score=t['score']
    safety=t['reason'] in ('body_collision','finger_penetration','out_of_bounds')
    # V14-C retains -5 safety terminal and includes time settlement.
    # Add back exactly the discounted -5 for the V15 task revenue.
    task=score['V14-C']['discounted']+(5*gamma**(t['steps']-1) if safety else 0.)
    rows.append(dict(seed=t['seed'],intent=t['behavior_intent'],reason=t['reason'],
                     duration=t['duration'],task=task,cost=int(safety),
                     baseline=score['V14-A']['discounted']))
buckets=defaultdict(list)
for r in rows:
    for case,match in {
        'early_collision':r['reason']=='body_collision' and r['duration']<=5.,
        'late_collision':r['reason']=='body_collision' and r['duration']>5.,
        'initial_stop':r['intent']=='stop',
        'approach_then_stop':r['intent']=='branch_stop',
        'safe_approach':r['intent']=='reach' and r['reason']=='timeout',
        'out_of_bounds':r['reason']=='out_of_bounds',
    }.items():
        if match:
            buckets[case].append(r)
out={}
for key,rs in buckets.items():
    out[key]=dict(n=len(rs),reward_mean=mean(r['task'] for r in rs),cost_probability=mean(r['cost'] for r in rs),
                  penalized_mean={lam:mean(r['task']-float(lam)*r['cost'] for r in rs) for lam in ('0','5','10','20')})
(HERE/'fixed_risk_rescore.json').write_text(json.dumps(out,indent=2))
