"""Compact paired per-seed comparisons for CPU selection."""
from collections import Counter, defaultdict
from statistics import mean
import json

from check import ROOT

rows=json.loads((ROOT/'reward_validation.json').read_text())
data={(r['behavior'],r['seed']):r for r in rows}
groups=defaultdict(list)
for row in data.values():
    groups[row['behavior']].append(row)
methods=dict(R4a=('0.99','base'),R6a=('0.995','base'),
             R6b=('0.995','discounted_0.5'),R6c=('0.995','time_20'))
def score(row,label):
    g,k=methods[label]
    return row['returns'][g][k]['discounted']
def prefix(row,label,seconds):
    if row['seconds']<=seconds+1e-9:
        return score(row,label)
    gamma,_=methods[label]
    value=row['returns'][gamma]['prefix'][str(seconds)]
    if label=='R6c':
        g=float(gamma)
        value+=.02*(1-g**round(seconds/.1))/(1-g)
    return value

summaries={}
for behavior, rows in groups.items():
    summaries[behavior]=dict(
        n=len(rows), reasons=dict(Counter(r['reason'] for r in rows)),
        mean_speed_m_s=mean(r['mean_speed'] for r in rows),
        mean_seconds=mean(r['seconds'] for r in rows),
        mean_discounted={k:mean(score(row,k) for row in rows) for k in methods},
        mean_prefix={label:{str(t):mean(prefix(r,label,t) for r in rows) for t in (.5,1.,2.,5.)}
                     for label in methods},
        mean_discounted_components_r6a={k:mean(r['discounted_parts'][k] for r in rows)
                                         for k in rows[0]['discounted_parts']})
pairs={}
for candidate,baseline in [('reach','stop'),('high_ee','stop'),('high_ee','low_ee'),
                           ('avoid','stop'),('avoid','direct_fast'),('avoid','direct_slow'),
                           ('reach','direct_fast'),('reach','direct_slow'),('direct_fast','direct_late'),
                           ('away','stop'),('cycle','stop'),('goal','slow_goal'),('goal','hold_stop')]:
    seeds=sorted({s for b,s in data if b==candidate}&{s for b,s in data if b==baseline})
    if not seeds:
        continue
    pairs[f'{candidate}_vs_{baseline}']={}
    for label in methods:
        diffs=[score(data[candidate,s],label)-score(data[baseline,s],label) for s in seeds]
        pairs[f'{candidate}_vs_{baseline}'][label]=dict(n=len(seeds),higher=sum(x>1e-6 for x in diffs),
                                                       mean_difference=mean(diffs))
(ROOT/'cpu_comparison_summary.json').write_text(json.dumps(dict(behaviors=summaries,pairs=pairs),indent=2))
