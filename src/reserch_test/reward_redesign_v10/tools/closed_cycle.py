"""Prescribed closed distance cycles and constant-geometry opening probe."""
import json
import torch
from check import ROOT,activate
activate()
from single_pickplace.grasp_progress import progress_parts,grasp_distance

gamma=.995
result={}
for amplitude in (.05,.2,.5):
    distance=[1.]
    # Each repeat closes after 2 s; movements fit within a conservative 1 m/s bound.
    for _ in range(6):
        distance.extend([1-amplitude*i/10 for i in range(1,11)])
        distance.extend([1-amplitude+amplitude*i/10 for i in range(1,11)])
    values={k:[] for k in ('record_signed','signed','record_positive','bonus','time')}
    best=previous=torch.tensor(1.,dtype=torch.float64)
    for d in distance[1:]:
        current=torch.tensor(d,dtype=torch.float64)
        new,loss,recovery=progress_parts(previous,best,current)
        values['record_signed'].append(6*float(new+loss))
        values['signed'].append(6*float(new+loss+recovery))
        values['record_positive'].append(6*float(new))
        values['bonus'].append(2.*.5*float(new))
        values['time'].append(-.02)
        previous=current
        best=torch.minimum(best,current)
    result[str(amplitude)]={k:{'raw':sum(v),'discounted':sum(gamma**i*r for i,r in enumerate(v)),
                               'cycles_raw':[sum(v[i:i+20]) for i in range(0,len(v),20)]} for k,v in values.items()}
# Two long cycles, bounded by 0.5 m/s, with a 15 s dwell at the turning point.
stress=([.05]*20+[0.]*150+[-.05]*20)*2
discount=[gamma**i for i in range(len(stress))]
result['signed_long_dwell_stress']={
    'path_m':1.,'cycles':2,'seconds':len(stress)*.1,
    'signed_raw':sum(6*x for x in stress),
    'signed_discounted':sum(d*6*x for d,x in zip(discount,stress)),
    'time_discounted':sum(-.02*d for d in discount),
    'record_bonus_discounted':sum(d*.05 for d in discount[:20]),
    'complete_environment_trajectory':False}
# The robot has automatic sensor closure, no direct PPO opening coordinate.
xy=torch.tensor([[.03,.02]]*10)
d=grasp_distance(xy,(-.0067,.0067,.0167))
result['alternating_opening_at_fixed_pose']={'opening_m':[.09,.04]*5,
                                             'distance_m':d.tolist(),'net_distance_change_m':float(d[0]-d[-1])}
(ROOT/'closed_cycle.json').write_text(json.dumps(result,indent=2))
