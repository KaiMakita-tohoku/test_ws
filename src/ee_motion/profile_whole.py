"""python profile_whole.py [n=32]     where the time of the whole-body search goes (waits for the GPU at every call, therefore slower as a whole) -> results/profile_whole.json"""
import json
import sys
import time

import torch

import whole as B
from pose import HERE
from whole import P_


def main(n):
    T, C, depth = {}, {}, []

    def timed(obj, name, key):
        f = getattr(obj, name)

        def g(*a, **k):
            torch.cuda.synchronize()
            t = time.time()
            depth.append(0.)
            r = f(*a, **k)
            torch.cuda.synchronize()
            d = time.time() - t
            inner = depth.pop()
            T[key], C[key] = T.get(key, 0.) + d - inner, C.get(key, 0) + 1      # without the parts measured inside
            if depth:
                depth[-1] += d
            return r
        setattr(obj, name, g)
    P = P_.Path(B.tables.Reach())
    timed(P, 'knot', 'residuals and their derivatives (20 evaluations per knot)'), timed(P, 'nearest', 'nearest points of the robot to the table and to itself'), timed(P, 'link', 'speeds, slip, accelerations'), timed(P, '_band', 'band matrix'), timed(P, 'check', 'check at 0.02 s with all points'), timed(P, 'optimise', 'rest of the optimiser')
    begin = P_.begin
    P_.begin = lambda *a, **k: begin(*a, **k)
    timed(P_, 'begin', 'beginnings (library of poses, coarse distances)')
    torch.manual_seed(0)
    M = B.Goal('V_S1b', list(range(n)), 0., 0., 0.)
    M.goal, M.fine = M.goal[..., :4], M.fine[..., :4]
    t = time.time()
    A = P_.solve(P, M, 'C2')
    total = time.time() - t
    out = dict(motions=n, seconds=round(total, 1), found=round(float(A['ok'].float().mean()), 3), other_processes_on_the_gpu='yes, see the time stamp; shares, not absolute times', share={k: round(v / total, 3) for k, v in sorted(T.items(), key=lambda x: -x[1])}, calls=C)
    json.dump(out, open(HERE / 'results/profile_whole.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(next((int(a[2:]) for a in sys.argv if a.startswith('n=')), 32))
