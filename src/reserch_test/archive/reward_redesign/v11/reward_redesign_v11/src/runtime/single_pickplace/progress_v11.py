"""Distance reward sweep. Units are metres and physics seconds."""
from itertools import product
import torch

CANDIDATES=tuple((metric,rule,a,b)
    for metric in ('ee','grasp') for rule,grid in (
        ('control',[(0.,0.)]),('a',[(w,0.) for w in (.6,1.5,3.)]),
        ('b',product((0.,.05,.1,.2),(.5,1.,2.,4.))),
        ('c',product((.1,.25,.5),(.1,.3,.6))))
    for a,b in grid)

def label(spec):
    metric,rule,a,b=spec
    return f'R11_{metric}_{rule}_{a:g}_{b:g}'

LABELS=tuple(map(label,CANDIDATES))

def adjustments(distance,previous,best,h,rule,a,b):
    loss=(previous-distance).clamp_max(0)
    deviation=(distance-torch.minimum(best,distance)-a).clamp_min(0)
    near=torch.exp(-distance.square()/(2*a.clamp_min(1e-9).square()))
    return torch.where(rule==1,a*loss,torch.where(rule==2,-b*deviation*h,
                       torch.where(rule==3,b*near*h,0.)))
