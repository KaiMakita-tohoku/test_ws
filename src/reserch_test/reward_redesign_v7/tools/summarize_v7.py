"""Aggregate paired normal-A diagnostics and nominate conditions."""
import json
from collections import Counter
from statistics import mean

from check import ROOT

parts=sorted(ROOT.glob('validation_part_*.json'))
rows=[row for path in (parts or [ROOT/'reward_validation.json'])
      for row in json.loads(path.read_text())]
data={(r['behavior'],r['seed']):r for r in rows}
if len(data)!=len(rows):
    raise ValueError('Duplicate behavior/seed records in validation shards')
modes=list(rows[0]['returns'])
anchors=('stop','direct_fast','direct_slow','direct_late')
pairs=[('reach', behavior) for behavior in anchors]
pairs+= [('fast','stop'),('random','stop'),('direct_fast','direct_late'),('goal','slow_goal'),('goal','hold_stop'),
         ('away','stop'),('cycle','stop'),('spin','stop'),('high_tangent','low_tangent')]
result={}
for mode in modes:
    def score(row):
        return row['returns'][mode]['discounted']
    comparisons={}
    for first,second in pairs:
        seeds=sorted({s for b,s in data if b==first}&{s for b,s in data if b==second})
        diffs=[score(data[first,s])-score(data[second,s]) for s in seeds]
        comparisons[f'{first}_vs_{second}']=dict(n=len(seeds),
            wins=sum(d>1e-6 for d in diffs),mean_delta=mean(diffs) if diffs else None)
    result[mode]=comparisons
# Prioritize fixed time-cost conditions to isolate the clearance change.
candidates=[mode for mode in ('R7b','R7c','R7a','R7d') if
    all(result[mode][f'reach_vs_{b}']['n']==20 and
        result[mode][f'reach_vs_{b}']['wins']>=18 for b in anchors)
    and result[mode]['direct_fast_vs_direct_late']['wins']==0
    and result[mode]['fast_vs_stop']['wins']==0
    and all(result[mode][f'{b}_vs_stop']['n']==20 and
            result[mode][f'{b}_vs_stop']['mean_delta']<=0
            for b in ('away','cycle','spin','fast','random'))
    and all(result[mode][k]['wins']==1 for k in ('goal_vs_slow_goal','goal_vs_hold_stop'))][:2]
old_path=ROOT.parent/'reward_redesign_v6'/'reward_validation.json'
old={(r['behavior'],r['seed']):r['returns']['0.995']['base']['discounted']
     for r in json.loads(old_path.read_text())} if old_path.exists() else {}
shared=data.keys() & old.keys()
summary=dict(v6_matched_n=len(shared),
    v6_max_return_difference=max((abs(data[k]['returns']['R6a']['discounted']-old[k]) for k in shared),default=None),
    n=len(rows),paired=result,shortlist=candidates,
    max_r7c_audit_error=max(r['replay_r7c_error'] for r in rows),
    by_behavior={b:dict(n=len(group),reasons=dict(Counter(r['reason'] for r in group)),
        mean_returns={m:mean(r['returns'][m]['discounted'] for r in group) for m in modes},
        mean_discounted_audit=[mean(r['discounted_audit'][i] for r in group) for i in range(5)],
        mean_stationary_discounted_audit=[mean(r['stationary_discounted_costs'][i] for r in group) for i in range(5)])
        for b in sorted({r['behavior'] for r in rows})
        for group in [[r for r in rows if r['behavior']==b]]})
(ROOT/'reward_validation.json').write_text(json.dumps(rows,separators=(',',':')))
(ROOT/'cpu_comparison_summary.json').write_text(json.dumps(summary,indent=2))
print('CPU shortlist',candidates)
