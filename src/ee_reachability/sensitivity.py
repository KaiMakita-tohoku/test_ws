"""python sensitivity.py    how much the unknown values matter: the 258 motions of R3 again (C2) with other assumptions -> results/sensitivity.json"""
import json
import time

import torch

import compare
import path as P_
import tables
from model import HERE


def main(n=96):
    f = HERE / 'results/sensitivity.json'
    out = json.load(open(f)) if f.exists() else {}
    base = tables.Reach()
    cases = dict(as_assumed={}, joints_turn_without_limit=dict(turn=6.3), joints_only_150_deg=dict(turn=2.618), arm_acceleration_third=dict(aq=20.), base_acceleration_half=dict(ab=1.5, aw=3.), base_2_m_s=dict(vb=2.), without_legs=dict(legs=False), nothing_fits_under_the_table=dict(legs='solid'), nothing_fits_under_the_table_B3=dict(legs='solid', motions='B3'), as_assumed_B3=dict(motions='B3'))
    for name, c in cases.items():
        if name in out:
            continue
        t0 = time.time()
        torch.manual_seed(0)
        R = tables.Reach() if 'turn' in c else base
        r = R.r
        if 'turn' in c:
            for i in (0, 3, 4):
                r.lo[i], r.hi[i] = -c['turn'], c['turn']
            if c['turn'] > 3.2:
                r.motor = (-c['turn'] - 1.6, c['turn'] + 1.6)
        P = P_.Path(R)
        for k in ('aq', 'ab', 'aw', 'vb'):
            if k in c:
                setattr(P, k, c[k])
        o = P_.solve(P, compare.Some(c.get('motions', 'R3'), range(n)), 'C2', legs=c.get('legs', True))
        out[name] = dict(change=c, episodes=n, found=round(float(o['ok'].float().mean()), 3), seconds=round(time.time() - t0))
        print('SENSITIVITY', name, out[name], flush=True)
        json.dump(out, open(f, 'w'), indent=1)


if __name__ == '__main__':
    main()
