"""python nine.py Q G2 R2 R4 [n=96]    the policies that compare.py left out: one continuous motion with the slides (C2) for the first n of the common starts -> cache/nine_<name>.pt (same fields as cache/paths_*.pt, C2 only)"""
import sys
import time

import torch

import path as P_
import tables
from compare import Some
from model import HERE


def cpu(v):
    return {k: cpu(x) for k, x in v.items()} if isinstance(v, dict) else v.cpu() if torch.is_tensor(v) else v


def main(names, n):
    P = P_.Path(tables.Reach())
    for name in names:
        t0 = time.time()
        torch.manual_seed(0)
        M = Some(name, list(range(n)))
        A = P_.solve(P, M, 'C2')
        torch.save(cpu(dict(name=name, lanes=M.lanes, stats=M.stats, C2=A, hold=M.kh, live=M.live, goal=M.goal, table=M.tab)), HERE / f'cache/nine_{name}.pt')
        print('NINE', name, 'found', round(float(A['ok'].float().mean()), 3), 'EE', round(float((M.stats['true_success'] > 0).float().mean()), 3), round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    n = [int(a[2:]) for a in sys.argv[1:] if a.startswith('n=')]
    main([a for a in sys.argv[1:] if '=' not in a], n[0] if n else 96)
