"""python speed15.py [NAMES]    why is the hold slower? Saved motions, starts 258 - 769, against R3 (same starts) -> results/speed15.json"""
import json
import math
import sys

import torch

from model import HERE

FROM, N = 258, 512


def get(name):
    d = torch.load(HERE / f'cache/motion_{name}.pt', weights_only=False, map_location='cpu')
    i = torch.arange(FROM, FROM + N)
    m, k, s = {q: v[i] for q, v in d['motion'].items() if q in ('p', 'v', 'vref', 'pref', 'aref', 'live')}, {q: v[i].float() for q, v in d['stats'].items() if v.dim() == 1}, {q: v[i] for q, v in d['scene'].items()}
    n = d['ticks'][i]
    sp, a = m['v'][..., :2].norm(dim=-1), torch.arange(N)
    ir, hold = (k['t_ir'] * 100).round().long() - 1, (k['t_hold'] * 100).round().long() - 1
    ok = (k['true_success'] > 0) & (ir > 0) & (hold > 0)
    at = lambda c, t: torch.where((c + t >= 0) & (c + t < n), sp[a, (c + t).clamp(0, sp.shape[1] - 1)], torch.nan)
    pi = torch.stack([at(hold, t) for t in range(-200, 201, 10)], 1)        # speed 2 s before .. 2 s after the hold
    p, wrap = m['p'], lambda x: torch.atan2(torch.sin(x), torch.cos(x))
    inward = torch.atan2(-s['edge_n'][:, 1], -s['edge_n'][:, 0])
    deg = lambda x: torch.rad2deg(wrap(x)).abs()
    P = lambda c: p[a, c.clamp(0, p.shape[1] - 1)]
    d0, d1 = P(ir)[:, :2] - P((ir - 30).clamp_min(0))[:, :2], P(torch.minimum(hold + 50, n - 1))[:, :2] - P(hold)[:, :2]
    ang = lambda v: torch.atan2(v[:, 1], v[:, 0])
    T = torch.arange(sp.shape[1])[None]
    before = lambda sec: (T >= (ir - round(100 * sec))[:, None]) & (T <= ir[:, None])
    # way that keeps to an edge: heading within 20 deg of the nearest edge while less than 40 cm from the outline, last 1.5 s before the beam and 1.5 s after the hold
    c, q = torch.cos(s['tyaw'])[:, None], torch.sin(s['tyaw'])[:, None]
    e = p[..., :2] - s['centre'][:, None]
    l = torch.stack((c * e[..., 0] + q * e[..., 1], -q * e[..., 0] + c * e[..., 1]), -1)
    out = (l.abs() - s['half'][:, None])
    dist = out.clamp_min(0).norm(dim=-1) + out.amax(-1).clamp_max(0)
    vl = torch.stack((c * m['v'][..., 0] + q * m['v'][..., 1], -q * m['v'][..., 0] + c * m['v'][..., 1]), -1)
    along = torch.where(out[..., 0] > out[..., 1], vl[..., 1].abs(), vl[..., 0].abs()) / sp.clamp_min(.05)
    w = (T >= (ir - 150)[:, None]) & (T <= (hold + 150)[:, None]) & m['live'] & (dist.abs() < .4)
    rel = p[a, ir.clamp_min(0), :2] - s['obj'][:, :2]
    r = dict(success=k['true_success'], v_hold=k['v_at_hold'], v_ir=k['v_at_ir'], v_1s_before=at(ir, -100), v_half_s_before=at(ir, -50), v_half_s_after=at(hold, 50), v_1s_after=at(hold, 100), v_largest=k['v_max'], close_time=k['close_time'], time_to_the_beam=k['t_ir'],
             object_depth=k['i_obj_depth'], grasp_yaw_to_inward=deg(p[a, ir.clamp_min(0), 3] - inward), move_to_inward_before=deg(ang(d0) - inward), move_to_inward_after=deg(ang(d1) - inward), turn=k['turn_grasp'], forward_share_at_beam=k['v_fwd_ir'] / k['v_at_ir'].clamp_min(.05), side_speed_at_beam=k['v_side_ir'], yaw_rate_at_beam=k['w_ir'], ready_within_10_deg_from_m=k['prep_dist'], depth=k['depth_max'],
             bend_deg=k['grasp_bend'], along_the_edge=(along * w).sum(1) / w.sum(1).clamp_min(1), stops=(k['v_min_grasp'] < .05).float(), turns_back=(k['turn_grasp'] > 90).float(), reaccelerates_after_s=k['reaccel'], v_flow=k.get('v_flow', k['v_at_hold'] * torch.nan))
    r = {q: torch.where(ok | (q == 'success'), x.float(), torch.nan) for q, x in r.items()}
    return r, torch.where(ok[:, None], pi, torch.nan), k['i_side'].abs() * 180 / math.pi, k['i_key']


def main(names, to='speed15.json'):
    B, pb, side, key = get('R3')
    ways = dict(all=side > -1, front=side < 45, side=(side >= 45) & (side < 135), behind=side >= 135)
    f = lambda x: round(float(x.nanmean()), 3)
    out = dict(R3={w: {q: f(x[m]) for q, x in B.items()} | dict(speed_every_0_1_s=[round(float(v), 3) for v in pb[m].nanmean(0)]) for w, m in ways.items()}, change_from_R3={})
    for n in names:
        A, pa, _, k = get(n)
        assert torch.equal(k, key)
        r = {}
        for w, m in ways.items():
            z = {}
            for q in A:
                d = (A[q] - B[q])[m]
                d = d[~d.isnan()]
                z[q] = [round(float(d.mean()), 3), round(float(1.96 * d.std() / len(d) ** .5), 3)]
            r[w] = z | dict(speed_every_0_1_s=[round(float(v), 3) for v in (pa - pb)[m].nanmean(0)])
        # how much of the change goes with another grasp: starts where yaw and place of the motion hardly changed against the others
        same = ((A['grasp_yaw_to_inward'] - B['grasp_yaw_to_inward']).abs() < 15) & ((A['move_to_inward_before'] - B['move_to_inward_before']).abs() < 20)
        d = A['v_hold'] - B['v_hold']
        r['v_hold_where_the_grasp_is_the_same'] = dict(share=f(same.float()), same=f(d[same]), other=f(d[~same]))
        out['change_from_R3'][n] = r
    json.dump(out, open(HERE / 'results' / to, 'w'), indent=1)
    for q in out['R3']['all']:
        if q != 'speed_every_0_1_s':
            print(f'{q:28s}', out['R3']['all'][q], *[(n, *[out['change_from_R3'][n][w][q] for w in ways]) for n in names])
    print('R3 speed -2..2 s', out['R3']['all']['speed_every_0_1_s'][::2])
    for n in names:
        print(n, 'change', out['change_from_R3'][n]['all']['speed_every_0_1_s'][::2], out['change_from_R3'][n]['v_hold_where_the_grasp_is_the_same'])


if __name__ == '__main__':
    main(sys.argv[1:] or ['S0', 'S1'])
