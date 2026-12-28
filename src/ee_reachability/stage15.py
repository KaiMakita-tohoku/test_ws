"""Stage 15, evaluation. Starts 258 - 769 of the common 2,048 (not used for the reward), R3, S0, S1: whole-body motion for every episode.

  python record.py S0 S1                       # motions, physics (R3 exists)
  python stage15.py solve R3 S0 S1             # continuous whole-body motion (C2), kinematic and geometric, 128 episodes at a time -> cache/paths15_<name>.pt
  python stage15.py roll R3 S0 S1              # second search near the first solution for one in which the base keeps rolling
  python stage15.py report                     # -> results/stage15.json"""
import json
import math
import sys
import time

import torch

import path as P_
import tables
from compare import Some
from model import HERE
from nine import cpu

FROM, N, PART = 258, 512, 128
NAMES = ('R3', 'S0', 'S1')


def merge(parts):
    """Episodes one below the other; later moments of shorter batches are filled as 'over'."""
    out = {}
    for k in parts[0]:
        v = [p[k] for p in parts]
        if isinstance(v[0], dict):
            out[k] = merge(v)
        elif torch.is_tensor(v[0]):
            if v[0].dim() > 1:
                n = max(x.shape[1] for x in v)
                fill = 9. if k == 'dist' else 0
                v = [torch.cat((x, torch.full((len(x), n - x.shape[1], *x.shape[2:]), fill, dtype=x.dtype)), 1) if x.shape[1] < n else x for x in v]
            out[k] = torch.cat(v)
        else:
            out[k] = v[0]
    return out


def solve(names):
    P = P_.Path(tables.Reach())
    for name in names:
        t0, parts = time.time(), []
        for a in range(FROM, FROM + N, PART):
            torch.manual_seed(0)
            M = Some(name, list(range(a, a + PART)))
            A = P_.solve(P, M, 'C2')
            parts.append(cpu(dict(name=name, lanes=M.lanes, stats=M.stats, C2=A, hold=M.kh, live=M.live, goal=M.goal, table=M.tab)))
            torch.cuda.empty_cache()
        D = merge(parts)
        torch.save(D, HERE / f'cache/paths15_{name}.pt')
        print('SOLVED', name, 'found', round(float(D['C2']['ok'].float().mean()), 4), 'EE', round(float((D['stats']['true_success'] > 0).float().mean()), 4), round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    {'solve': solve}[sys.argv[1]](sys.argv[2:] or list(NAMES))
