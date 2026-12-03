import json
from statistics import mean
from check import ROOT

files=sorted(ROOT.glob('validation_part_*.json')) or [ROOT/'reward_validation.json']
rows=[r for path in files for r in json.loads(path.read_text())]
by={(r['behavior'],r['seed']):r for r in rows}
assert len(by)==len(rows)
seeds=range(20000,20020)
anchors=('stop','direct_fast','direct_slow','direct_late')
modes=rows[0]['returns']
summary={}
for name in modes:
    def get(b,s):
        return by[b,s]['returns'][name]['full']
    stats={}
    for second in anchors:
        diffs=[get('reach',s)-get(second,s) for s in seeds
               if ('reach',s) in by and (second,s) in by]
        stats[second]=dict(n=len(diffs),wins=sum(d>1e-6 for d in diffs),
                           delta=mean(diffs) if diffs else None)
    early=[get('direct_fast',s)-get('direct_late',s) for s in seeds
           if ('direct_fast',s) in by and ('direct_late',s) in by]
    witness_ready=all((b,90016) in by for b in ('goal','slow_goal','hold_stop'))
    qualifies=(all(v['n']==20 and v['wins']>=18 for v in stats.values())
               and len(early)==20 and not any(x>1e-6 for x in early)
               and witness_ready and get('goal',90016)>get('slow_goal',90016)>get('hold_stop',90016))
    summary[name]=dict(pairs=stats,early_wins=sum(x>1e-6 for x in early),qualified=qualifies)
# Prefer the lowest-cost replacement at the smallest clearance where both
# single-factor and combined ablations meet the same gates.
selected=None
for distance in (.07,.12,.20):
    for weight in (2.,5.,10.):
        if all(summary[f'{mode}:{distance}:{weight:g}']['qualified'] for mode in ('R8b','R8c')):
            selected=[distance,weight]
            break
    if selected is not None:
        break
shortlist=['R8a'] if summary['R8a']['qualified'] else []
if selected is not None:
    shortlist.extend(('R8b','R8c'))
(ROOT/'reward_validation.json').write_text(json.dumps(rows,separators=(',',':')))
(ROOT/'cpu_comparison_summary.json').write_text(json.dumps(dict(n=len(rows),summary=summary,
    selected=selected,shortlist=shortlist),indent=2))
print('CPU selection:',selected,shortlist)
