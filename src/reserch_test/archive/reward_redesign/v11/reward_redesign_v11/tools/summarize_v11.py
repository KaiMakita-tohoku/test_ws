"""CPU-only paired scoreboards and exploration diagnostics."""
from pathlib import Path
from statistics import mean,median
import json
import numpy as np
from check import ROOT,activate
activate()
from single_pickplace.validation_v11 import add_record_signed_controls

files=sorted(ROOT.glob('validation_part_*.json')) or [ROOT/'reward_validation.json']
rows=[r for f in files for r in json.loads(f.read_text())]
bounds=ROOT/'bounds_revision.json'
if bounds.exists():
    rows=[r for r in rows if r['behavior']!='branch_bounds']+json.loads(bounds.read_text())
rows=[add_record_signed_controls(r) for r in rows]
data={(r['behavior'],r['seed']):r for r in rows}
assert len(rows)==len(data)
groups=('branch_continue','branch_stop','branch_short','branch_leave','branch_avoid','branch_bounds')
branch_seeds=[s for s in range(20000,20020) if all((b,s) in data for b in groups)]
assert all(len({data[b,s]['prefix_hash'] for b in groups})==1 for s in branch_seeds)
summary={}
for label in rows[0]['returns']:
    def get(b,s):
        return data[b,s]['returns'][label]
    section={}
    for baseline,others in [('reach',('stop','direct_fast','direct_slow','direct_late')),
                            ('branch_continue',groups[1:])]:
        for b in others:
            deltas=[get(baseline,s)['full']-get(b,s)['full'] for s in range(20000,20020)
                    if (baseline,s) in data and (b,s) in data]
            section[b]=dict(n=len(deltas),wins=sum(x>1e-6 for x in deltas),mean_delta=mean(deltas) if deltas else None)
    rr=[r['returns'][label] for r in rows if r['behavior']=='random']
    if rr:
        values=np.array([r['full'] for r in rr])
        random=dict(n=len(rr),prefix5_median=median(r['prefix']['5.0'] for r in rr),
                    mean=float(values.mean()),std=float(values.std()),
                    quantiles=np.quantile(values,[.05,.25,.5,.75,.95]).tolist(),
                    positive_step_fraction=mean(r['positive_step_fraction'] for r in rr))
    else:
        random={}
    summary[label]=dict(pairs=section,random=random,
        witness={b:get(b,90016)['full'] for b in ('goal','hold_stop','slow_goal','stop_before_pickup') if (b,90016) in data},
        by_behavior={b:mean(r['returns'][label]['full'] for r in rows if r['behavior']==b)
                     for b in sorted({r['behavior'] for r in rows})})
qualified=[]
for name,m in summary.items():
    if '_record_signed_' in name:continue
    _,metric,rule,a,b=name.split('_')
    if rule in ('control','record') or (rule=='c' and float(b)>.2):continue
    control=summary[f'R11_{metric}_control_0_0']
    base=m['pairs']
    wins=('stop','direct_fast','direct_slow','direct_late','branch_leave','branch_bounds')
    if (all(base[x]['n']==20 and base[x]['wins']>=18 for x in wins)
        and base['branch_short']['n']==20
        and base['branch_short']['mean_delta']<=control['pairs']['branch_short']['mean_delta']+.75
        and base['branch_avoid']['n']==20
        and base['branch_avoid']['mean_delta']<=control['pairs']['branch_avoid']['mean_delta']+.75
        and m['random'].get('n')==20
        and m['random']['prefix5_median']>=control['random']['prefix5_median']-1
        and len(m['witness'])==4
        and m['witness']['goal']>m['witness']['slow_goal']>m['witness']['hold_stop']
        and m['witness']['goal']>m['witness']['stop_before_pickup']):
        qualified.append(name)
shortlist=[]
for rule in ('a','b','c'):
    options=[name for name in qualified if name.split('_')[2]==rule]
    if options:
        shortlist.append(max(options,key=lambda name:(
            summary[name]['pairs']['branch_leave']['wins'],
            summary[name]['pairs']['branch_leave']['mean_delta'],
            summary[name]['random']['prefix5_median'])))
shortlist=shortlist[:2]
exploration={}
for freq in (0,4,8,16):
    path=ROOT/'validation'/f'exploration_{freq}'
    if not (path/'protocol.json').exists():continue
    proto=json.loads((path/'protocol.json').read_text())
    metrics=json.loads((path/'value_advantage.jsonl').read_text().splitlines()[-1])
    exploration[str(freq)]=dict(initial=proto['initial_exploration'],metrics=metrics)
exploration_freq=8
if all(str(f) in exploration for f in (0,4,8,16)):
    def rank(freq):
        m=exploration[str(freq)]['metrics']
        lag=mean(x or 0. for x in m['action_lag1_within_episode'])
        saturation=mean(m['action_saturation_fraction'])
        return (lag,saturation,freq)
    exploration_freq=min((4,8,16),key=rank)
out=dict(n=len(rows),branches_matched=len(branch_seeds),shortlist=shortlist,
         qualified=qualified,exploration_freq=exploration_freq,exploration=exploration,summary=summary)
(ROOT/'cpu_comparison_summary.json').write_text(json.dumps(out,indent=2))
(ROOT/'reward_validation.json').write_text(json.dumps(rows,separators=(',',':')))
print('CPU',len(rows),len(branch_seeds),shortlist,'gSDE',exploration_freq,len(exploration))
