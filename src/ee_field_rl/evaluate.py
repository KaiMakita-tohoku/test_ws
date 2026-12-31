"""The 128 development starts for a trained model, written as the sets that the whole-body test reads (ee_whole_body/standard.py: search, follow, report, B-F).

  python -m ee_field_rl.evaluate cands RUN U   most likely motion of each start -> src/ee_motion/cache/cand_G_<RUN>_<U>.pt
  python -m ee_field_rl.evaluate phys RUN U    the gripper alone, with the NEW gripper -> phys_G_<RUN>_<U>.pt"""
import sys

import torch

from ee_geometry_rl import config as K
from ee_geometry_rl import geometry as G

from . import config as F
from . import policy as PO
from . import trajectory as T

import train5 as T5

OUT = K.OLD_CACHE


def cands(run, u):
    s = T5.ready(torch.load(K.OLD_CACHE / 'starts_T.pt', weights_only=False))
    a, form = PO.load(torch.load(F.CACHE / f'{run}_u{u}.pt', map_location=F.DEV, weights_only=False))
    with torch.no_grad():
        k, _, x = a.most_likely(T.observe(s))
        P = T.plans(s, k, x, form)
        c = G.costs(P, s)
    f = OUT / f'cand_G_{run}_{u}.pt'
    assert not f.exists(), f
    torch.save(dict(name=f'G_{run}_{u}', motion={h: v.cpu() for h, v in zip(('pref', 'vref', 'aref', 'jref'), P['R'])}, ticks=P['ticks'].cpu(), t_grasp=P['tg'].cpu(), scene={h: v.cpu() for h, v in s.items() if torch.is_tensor(v) and v.dim() and len(v) == 128}, action=x.cpu(), kind=k.cpu(), some=P['fine'].cpu(), starts=128, form=form, alpha=P['alpha'].cpu(), geo={h: v.cpu() for h, v in c.items()}), f)
    print('CANDS', run, u, 'within the limits', round(float(P['fine'].float().mean()), 3), flush=True)


def phys(run, u):
    from ee_grasp_field import sim as S
    from .train import World
    c = torch.load(OUT / f'cand_G_{run}_{u}.pt', weights_only=False)
    f = OUT / f'phys_G_{run}_{u}.pt'
    assert not f.exists(), f
    s = T5.ready(c['scene'])
    w = World(s)
    w.series = torch.arange(len(s['top']), device=F.DEV)
    j = w.run(s, [c['motion'][q].to(F.DEV) for q in ('pref', 'vref', 'aref', 'jref')], c['ticks'].to(F.DEV))
    torch.save(dict(judged={k: v.cpu() for k, v in j.items()}, grip=F.GRIP, series=w.kept), f)
    print('PHYS', run, u, 'grasp', round(float((c['some'] & j['held_after'].bool().cpu()).float().mean()), 3), flush=True)
    S.leave()


if __name__ == '__main__':
    dict(cands=cands, phys=phys)[sys.argv[1]](sys.argv[2], int(sys.argv[3]))
