"""Qualification using paired safety and short stochastic exploration."""
import json
from statistics import mean
import numpy as np
from check import ROOT

files=sorted(ROOT.glob('validation_part_*.json')) or [ROOT/'reward_validation.json']
rows=[r for f in files for r in json.loads(f.read_text())]
by={(r['behavior'],r['seed']):r for r in rows}
assert len(by)==len(rows)
def describe(data):
    a=np.asarray(data)
    if not len(a):
        return None
    return dict(mean=float(a.mean()),median=float(np.median(a)),std=float(a.std()),
                quantiles=dict(zip(('p05','p25','p75','p95'),np.quantile(a,[.05,.25,.75,.95]).tolist())))
modes=rows[0]['returns']
summary={}
for mode in modes:
    pairs={}
    def values(b,s):
        return by[b,s]['returns'][mode]
    for b in ('stop','direct_fast','direct_slow','direct_late'):
        diffs=[values('reach',s)['full']-values(b,s)['full'] for s in range(20000,20020)
               if ('reach',s) in by and (b,s) in by]
        pairs[b]=dict(n=len(diffs),wins=sum(x>1e-6 for x in diffs),mean_delta=mean(diffs) if diffs else None)
    early=[values('direct_fast',s)['full']-values('direct_late',s)['full']
           for s in range(20000,20020) if ('direct_fast',s) in by and ('direct_late',s) in by]
    random=[r['returns'][mode] for r in rows if r['behavior']=='random']
    random_stats=dict(n=len(random),full=describe([r['full'] for r in random]),
        prefix5=describe([r['prefix']['5.0'] for r in random]),
        full_positive_step_fraction=mean(r['positive_step_fraction'] for r in random) if random else None,
        episodes_with_positive_progress_fraction=mean(r['approach_positive']>1e-8 for r in random) if random else None,
        approach_net=describe([r['approach_positive']+r['approach_negative'] for r in random]))
    prefix={}
    for t in ('0.5','1.0','2.0','5.0'):
        ds=[values('reach',s)['prefix'][t]-values('stop',s)['prefix'][t] for s in range(20000,20020)
            if ('reach',s) in by and ('stop',s) in by]
        prefix[t]=mean(ds) if ds else None
    witness=[values(b,90016)['full'] for b in ('goal','slow_goal','hold_stop') if (b,90016) in by]
    reapproach={}
    for other in ('retreat_reapproach','avoid','yaw_reapproach','high_tangent','low_tangent','near_stop','away','cycle','approach_leave'):
        d=[values(other,s)['full']-values('reach',s)['full'] for s in range(20000,20020)
           if (other,s) in by and ('reach',s) in by]
        reapproach[other]=dict(n=len(d),above_reach=sum(x>1e-6 for x in d),mean_delta=mean(d) if d else None)
    summary[mode]=dict(reapproach=reapproach,pairs=pairs,early_wins=sum(d>1e-6 for d in early),early_trials=len(early),
                        safe_prefix_gap=prefix,witness=witness,random=random_stats)
shortlist=[]
stress=json.loads((ROOT/'closed_cycle.json').read_text())['signed_long_dwell_stress']
signed_state_reward=stress['signed_discounted']+stress['time_discounted']
qualifying_by_rule={}
for rule in ('signed','record_positive','record_signed'):
    qualified=[]
    for metric in ('ee','grasp'):
        name=f'R10_{metric}_{rule}'
        m=summary[name]
        ref=summary[f'R10_{metric}_record_signed']['random']
        rand=m['random']
        if (all(p['n']==20 and p['wins']>=18 for p in m['pairs'].values())
                and m['early_trials']==20 and m['early_wins']==0
                and m['safe_prefix_gap']['5.0']>0 and len(m['witness'])==3
                and m['witness'][0]>m['witness'][1]>m['witness'][2]
                and rand['n']==20 and rand['full_positive_step_fraction']>0
                and rand['prefix5']['median']>=ref['prefix5']['median']-1e-7):
            qualified.append(name)
    qualifying_by_rule[rule]=qualified
    # A repeating closed distance sequence with positive net return even
    # before the one-time motion bonus is a reason to defer signed PPO.
    if rule=='signed' and signed_state_reward>0:
        continue
    if qualified:
        ranked=sorted(qualified,key=lambda k:(
            summary[k]['random']['prefix5']['median'],
            summary[k]['safe_prefix_gap']['5.0']),reverse=True)
        shortlist.extend(ranked if rule=='record_positive' else ranked[:1])
(ROOT/'reward_validation.json').write_text(json.dumps(rows,separators=(',',':')))
(ROOT/'cpu_comparison_summary.json').write_text(json.dumps(dict(n=len(rows),shortlist=shortlist,qualifying_by_rule=qualifying_by_rule,signed_stress_before_bonus=signed_state_reward,summary=summary),indent=2))
print('CPU shortlist',shortlist)
