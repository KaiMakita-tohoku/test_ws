"""Re-score v6 trajectories; legacy aggregate has no directional decomposition."""
import json
from statistics import mean
from check import ROOT

old=json.loads((ROOT.parent/'reward_redesign_v6'/'reward_validation.json').read_text())
comparisons=('stop','direct_fast','direct_slow','direct_late')
result={}
for label,scale,stall_scale in [('R6a',1.,1.),('R7a',0.,0.),('R7b',.25,0.)]:
    scores={}
    for row in old:
        parts=row['discounted_parts']
        value=sum(parts.values())-(1-scale)*parts['clearance']-(1-stall_scale)*parts['stall']
        scores[row['behavior'],row['seed']]=value
    seeds=sorted(s for b,s in scores if b=='reach')
    result[label]=dict(
        means={b:mean(scores[b,s] for s in seeds) for b in ('reach',*comparisons)},
        safe_wins={b:sum(scores['reach',s]>scores[b,s] for s in seeds) for b in comparisons})
(ROOT/'reward_ablation.json').write_text(json.dumps(dict(n=len(old),conditions=result),indent=2))
