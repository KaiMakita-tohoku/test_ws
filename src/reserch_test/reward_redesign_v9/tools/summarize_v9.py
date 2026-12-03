"""Rank matched CPU trajectories and restrict the GPU shortlist."""
import json
from statistics import mean
from check import ROOT

files=sorted(ROOT.glob('validation_part_*.json')) or [ROOT/'reward_validation.json']
rows=[r for path in files for r in json.loads(path.read_text())]
by={(r['behavior'],r['seed']):r for r in rows}
assert len(by)==len(rows)
summary={}
for name in rows[0]['returns']:
    pairs={}
    for b in ('stop','direct_fast','direct_slow','direct_late','ee_only'):
        diffs=[by['reach',s]['returns'][name]['full']-by[b,s]['returns'][name]['full']
               for s in range(20000,20020) if ('reach',s) in by and (b,s) in by]
        pairs[b]=dict(n=len(diffs),wins=sum(x>1e-6 for x in diffs),mean_delta=mean(diffs) if diffs else None)
    prefix={}
    for t in ('0.5','1.0','2.0','5.0'):
        ds=[by['reach',s]['returns'][name]['prefix'][t]-by['stop',s]['returns'][name]['prefix'][t]
            for s in range(20000,20020) if ('reach',s) in by and ('stop',s) in by]
        prefix[t]=mean(ds) if ds else None
    early=[by['direct_fast',s]['returns'][name]['full']-by['direct_late',s]['returns'][name]['full']
           for s in range(20000,20020) if ('direct_fast',s) in by and ('direct_late',s) in by]
    seq=('goal','slow_goal','hold_stop')
    success=[by[b,90016]['returns'][name]['full'] for b in seq if (b,90016) in by]
    qualifies=(all(v['n']==20 and v['wins']>=18 for v in pairs.values())
        and len(early)==20 and not any(x>1e-6 for x in early)
        and prefix['5.0'] is not None and prefix['5.0']>0 and len(success)==3
        and success[0]>success[1]>success[2])
    summary[name]=dict(pairs=pairs,prefix_safe_minus_stop=prefix,
                       early_wins=sum(x>1e-6 for x in early),success_returns=success,
                       qualified=qualifies)
shortlist=['R9a'] if summary['R9a']['qualified'] else []
for variant in ('R9b','R9c'):
    matching=[n for n,v in summary.items() if n.startswith(variant+'_') and v['qualified']]
    if matching:
        def rank(n):
            # Preserve parallel approach first, then prefer the smaller zone.
            return ('_entry_' not in n, not n.endswith('_07'),
                    -summary[n]['pairs']['stop']['mean_delta'])
        shortlist.append(min(matching,key=rank))
(ROOT/'reward_validation.json').write_text(json.dumps(rows,separators=(',',':')))
(ROOT/'cpu_comparison_summary.json').write_text(json.dumps(dict(n=len(rows),shortlist=shortlist,summary=summary),indent=2))
print('CPU shortlist',shortlist)
