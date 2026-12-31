"""Do the labels of the search (ee_grasp_field/explore, main1) hold the same misjudgement as the short check? Stored trials only: python -m ee_field_rl.search_labels -> results/search_labels.json"""
import json
import math

import torch

from . import config as F
from ee_grasp_field.explore.run import folder,shards
from ee_grasp_field.explore.space import load
r=folder('main1'); c=load(r/'config.json'); i={k:j for j,k in enumerate(c['variables'])}
W,RUN,X=[],[],[]
for s in shards(r):
  if s['stage']!='adapt' or s['name'][:4] not in('0002','0005','0008'): continue
  for f in sorted((r/f'data/{s["name"]}').glob('*.pt')):
    b=torch.load(f,weights_only=False); W.append(b['result']['why']); RUN.append(b['result']['run'].float()); X.append(b['X'])
N=len(W[0]); C=math.ceil(math.sqrt(N)); k=torch.arange(N); d=torch.maximum((k//C-(math.ceil(N/C)-1)/2).abs(),(k%C-(C-1)/2).abs())*4
W,RUN,X=torch.stack(W),torch.stack(RUN),torch.stack(X); d=d[None].expand_as(W)
z=X[...,i['pitch']]; g=(z>=0)&(z<=30)&(X[...,i['al']].abs()<=50)&(X[...,i['d']]>=.018)&(X[...,i['d']]<=.05)&(X[...,i['v']]<=1.5)&(X[...,i['vz']].abs()<.15)
out={}
for lab,m in(('all',W>=0),('range of V1',g)):
  h=m&((W==0)|(W==5))
  q=[(f'{a}..{a+64} m',int((h&(d>=a)&(d<a+64)).sum()),round(100*float((W[h&(d>=a)&(d<a+64)]==5).float().mean()),2)) for a in(0,64,128,192)]
  print(lab,q, 'of the why 5: hold running at the end',round(float((RUN[h&(W==5)]>.03).float().mean()),3)); out[lab]=dict(lost_after_a_hold_percent_by_distance=q,of_them_held_again_at_the_end=round(float((RUN[h&(W==5)]>.03).float().mean()),3), share_of_all_failures=round(float(((W==5)&m).sum()/((W>0)&m).sum()),3))
json.dump(dict(note='stored trials of the main search (shards 2, 5, 8): held once and then judged as lost, by the distance of the lane from the origin; 0.5 s of unbroken hold at the end was asked for',**out),open(F.RESULTS / 'search_labels.json', 'w'),indent=1); print(out)
