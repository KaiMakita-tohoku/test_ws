"""Integrate the same synthetic excursion at multiple physics ticks."""
import json
from check import ROOT,activate
import torch

activate()
from single_pickplace.progress_v11 import adjustments
records={}
for h in (.01,.02,.05):
    for duration in (.5,3.,10.):
        before=torch.tensor(.15,dtype=torch.float64)
        best=before
        values=[]
        for d in [.35]*round(duration/h)+[.15]*round(.5/h):
            now=torch.tensor(d,dtype=before.dtype)
            def evaluate(mode,a,b):
                return float(adjustments(now,before,best,torch.tensor(h,dtype=now.dtype),
                             torch.tensor(mode),torch.tensor(a,dtype=now.dtype),torch.tensor(b,dtype=now.dtype)))
            values.append([evaluate(1,1.5,0),evaluate(2,.10,1),evaluate(3,.25,.10)])
            before=now
        records[f'{h}:{duration}']=[sum(x) for x in zip(*values)]
(ROOT/'deviation_probe.json').write_text(json.dumps(records,indent=2))
