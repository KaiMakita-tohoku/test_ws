"""Before the training: is the judgement right, does the place of a lane matter, is 400 Hz enough? Rules: knowledge/tasks/ee_field_rl.md, 7.

  python -m ee_field_rl.verify run A|B|C|D     4,096 motions (V0 and V1 in turn), everything recorded -> cache/verify_<X>.pt (0.6 GB)
  python -m ee_field_rl.verify report          -> results/verify.json"""
import json
import math
import sys
import time

import torch

from ee_grasp_field import sim as S

from . import config as F
from . import physics as PH
from . import policy as PO
from . import trajectory as T
from .check import note, pool, r3

import train5 as T5

DEV, D = F.DEV, T.D
WIDE = 2 ** .5                                                               # 4,096 lanes as far apart as 8,192
CASES = dict(A=('v040', 4 * WIDE), B=('v040', 1 * WIDE), C=('v040_400hz', 4 * WIDE), D=('v040_400hz', 1 * WIDE))
N = 4096


def motions():
    """The same for all cases. -> scene of the N lanes, plan, V1 [N]"""
    s0 = pool(2, 256)
    s1 = T5.ready(s0)
    row = torch.arange(256, device=DEV).repeat_interleave(8)
    s = {k: v[row] if torch.is_tensor(v) and v.dim() and len(v) == 256 else v for k, v in s1.items()}
    P, o = [], T.observe(s)
    with torch.no_grad():
        for v in ('V0', 'V1'):
            f = F.VARIANTS[v]['form']
            k, _, x = PO.actor(f, o.shape[1]).draw(o, torch.Generator(device=DEV).manual_seed(77))
            P.append(T.plans(s, k, x, f))
    L = max(p['R'][0].shape[1] for p in P)
    mix = torch.randperm(2048, generator=torch.Generator().manual_seed(3)).to(DEV)
    turn = lambda a, b: torch.stack((a[mix], b[mix]), 1).flatten(0, 1)
    pad = lambda z: torch.nn.functional.pad(z, (0, 0, 0, L - z.shape[1]))
    plan = {h: turn(P[0][h], P[1][h]) for h in P[0] if h != 'R'} | dict(R=[turn(pad(a), pad(b)) for a, b in zip(P[0]['R'], P[1]['R'])])
    two = {k: turn(v, v) if torch.is_tensor(v) and v.dim() and len(v) == 2048 else v for k, v in s.items()}
    return two, plan, torch.arange(N) % 2 == 1


def run(case):
    from .train import World
    t0 = time.time()
    s, plan, _ = motions()
    grip, space = CASES[case]
    t1 = time.time()
    w = World(s, grip, space)
    w.record, t2 = True, time.time()
    with PH.Watch() as look:
        j = w.run(s, plan['R'], plan['ticks'])
    t3 = time.time()
    torch.save(dict(series=w.kept, judged={k: v.cpu() for k, v in j.items()}, seconds=dict(start=t2 - t1, physics=t3 - t2), watch=look.says()), F.CACHE / f'verify_{case}.pt')
    print('CASE', case, 'start', round(t2 - t1), 'physics', round(t3 - t2), 's', look.says(), 'judged held', r3((plan['fine'].cpu() & j['held_after'].bool().cpu()).float().mean()), flush=True)
    note(f'verify {case}', N, t0)
    S.leave()


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(sys.argv[2])
    else:
        from .verify_report import main
        main()
