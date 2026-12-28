"""python analyse.py    what decides whether a motion of the EE has a whole-body motion behind it; from cache/paths_*.pt -> results/analysis.json (episodes 0 - 255 of every policy: the same starts)"""
import itertools
import json
import math

import torch

from collision import PARTS
from model import HERE

NAMES = ('D3G', 'D4', 'E3', 'R3', 'B3')


def features(n):
    D = torch.load(HERE / f'cache/paths_{n}.pt', weights_only=False, map_location='cpu')
    k = (D['lanes'] < 256).nonzero()[:, 0]
    s, h, G = D['stats'], D['table'], D['goal']
    c, sn, hs = torch.cos(h['tyaw']), torch.sin(h['tyaw']), h['size'] / 2
    d = G[..., :2] - h['centre'][:, None]
    l = torch.stack((c[:, None] * d[..., 0] + sn[:, None] * d[..., 1], -sn[:, None] * d[..., 0] + c[:, None] * d[..., 1]), -1)
    i = torch.arange(len(G))
    g = l[i, D['hold']]
    e = torch.stack((hs[:, 0] - g[:, 0], hs[:, 1] - g[:, 1], hs[:, 0] + g[:, 0], hs[:, 1] + g[:, 1]), 1)
    inward = torch.tensor([math.pi, -math.pi / 2, 0., math.pi / 2])[e.argmin(1)] + h['tyaw']
    y = G[i, D['hold'], 3] - inward
    m = l.abs() - hs[:, None]
    sd = -(m.clamp_min(0).norm(dim=-1) + m.amax(-1).clamp_max(0))
    t, H = torch.arange(G.shape[1])[None], D['hold'][:, None]
    deep = lambda q: sd.masked_fill(~(q & D['live']), -9.).amax(1).clamp_min(0)
    T = D['C2']['dist'] < 0
    ft = torch.arange(T.shape[1])[None] * .02 - .1 * H
    any_ = T.any(-1)
    out = dict(found=D['C2']['ok'], found_level=D['C0']['ok'], ee=s['true_success'] > 0, depth=s['depth_max'], yaw=torch.rad2deg(torch.atan2(torch.sin(y), torch.cos(y))).abs(), tcp_in=deep(t < H - 3), tcp_hold=deep((t >= H - 3) & (t <= H + 5)), tcp_out=deep(t > H + 5), top=h['top'], jerk=s['jerk_int'], v_hold=s['v_at_hold'],
               start=s['i_side'].abs() * 180 / math.pi, parts=D['C2']['table'], when=torch.stack((((ft < -.3) & any_).float().mean(1), ((ft >= -.3) & (ft <= .5) & any_).float().mean(1), ((ft > .5) & any_).float().mean(1)), 1), base_distance=D['C2']['distance'], base_turning=D['C2']['turning'], base_speed=D['C2']['base_speed'], limit=D['C2']['limit'])
    out = {q: v[k] for q, v in out.items()}
    miss = {int(q): j for j, q in enumerate(D['missing'].tolist())}
    cls = []
    for j in k.tolist():
        if D['C2']['ok'][j]:
            cls.append('found, level body too' if D['C0']['ok'][j] else 'found only with the slides')
        else:
            a = miss[j]
            cls.append('found at half speed' if D['slow']['ok'][a] else 'found with 15 deg tilt' if D['tilt15']['ok'][a] else 'every moment by itself, no continuous motion' if D['static_all'][a] else 'some moment not reached at all')
    return out, cls


def table(ok, x, bins):
    return {f'{a:g} - {b:g}': [round(float(ok[(x >= a) & (x < b)].mean()), 3), int(((x >= a) & (x < b)).sum())] for a, b in zip(bins, bins[1:]) if ((x >= a) & (x < b)).any()}


def auc(p, y):
    return float((p[y > 0][:, None] > p[y == 0][None]).float().mean())


def main():
    X, C = {}, {}
    for n in NAMES:
        X[n], C[n] = features(n)
    out = dict(policies={}, note='found: one continuous whole-body motion (C2, first speed). yaw: gripper at the hold against the inward normal of the edge nearest to the TCP')
    for n in NAMES:
        x, f = X[n], X[n]['found'].float()
        b = f == 0
        out['policies'][n] = dict(found=round(float(f.mean()), 3), found_level_body=round(float(x['found_level'].float().mean()), 3), ee_success_and_found=round(float((x['ee'] & x['found']).float().mean()), 3), standard_error=round(float(f.std() / len(f) ** .5), 3), classes={c: round(C[n].count(c) / len(C[n]), 3) for c in sorted(set(C[n]))},
                                  by_start=table(f, x['start'], (0, 45, 135, 181)), median_yaw=round(float(x['yaw'].median()), 1), mean_depth_cm=round(100 * float(x['depth'].mean()), 1),
                                  parts_touching_in_misses={p: round(float((x['parts'][b][:, i] < 0).float().mean()), 2) for i, p in enumerate(PARTS)}, contact_before_around_after_the_hold=[round(float(v), 2) for v in x['when'][b].mean(0) / x['when'][b].mean(0).sum()],
                                  base=dict(distance_m=round(float(x['base_distance'][f > 0].median()), 2), turning_rad=round(float(x['base_turning'][f > 0].median()), 2), top_speed_m_s=round(float(x['base_speed'][f > 0].median()), 2)))
    cat = lambda q: torch.cat([X[n][q].float() for n in NAMES])
    ok = cat('found')
    out['by_yaw'], out['by_depth_m'] = table(ok, cat('yaw'), (0, 15, 30, 45, 60, 75, 90, 105, 120, 150, 181)), table(ok, cat('depth'), (0, .1, .15, .2, .25, .3, .35, .6))
    out['by_depth_and_yaw'] = {f'yaw {a} - {b}': table(ok[(cat('yaw') >= a) & (cat('yaw') < b)], cat('depth')[(cat('yaw') >= a) & (cat('yaw') < b)], (0, .15, .2, .25, .3, .6)) for a, b in ((0, 45), (45, 90), (90, 181))}
    dd, dy = [], []
    for a, b in itertools.combinations(NAMES, 2):
        m = X[a]['found'] != X[b]['found']
        s = torch.where(X[a]['found'], 1., -1.)[m]
        dd.append((X[a]['depth'] - X[b]['depth'])[m] * s), dy.append((X[a]['yaw'] - X[b]['yaw'])[m] * s)
    dd, dy = torch.cat(dd), torch.cat(dy)
    out['same_start_one_found_other_not'] = dict(pairs=len(dd), found_one_is_shallower=round(float((dd < 0).float().mean()), 3), mean_depth_difference_cm=round(100 * float(dd.mean()), 1), found_one_has_smaller_yaw=round(float((dy < 0).float().mean()), 3), mean_yaw_difference_deg=round(float(dy.mean()), 1))
    st, P = torch.arange(256).repeat(len(NAMES)), {}
    for name, cols in dict(depth=['depth'], yaw=['yaw'], depth_and_yaw=['depth', 'yaw'], eight=['depth', 'yaw', 'tcp_in', 'tcp_hold', 'tcp_out', 'top', 'jerk', 'v_hold']).items():
        Z = torch.stack([(cat(c) - cat(c).mean()) / cat(c).std() for c in cols], 1)
        Z = torch.cat([Z] + [Z[:, i:i + 1] * Z[:, j:j + 1] for i in range(len(cols)) for j in range(i, len(cols))] + [torch.ones(len(Z), 1)], 1)
        p = torch.zeros(len(Z))
        for k in range(8):                                                  # starts left out
            tr, w = (st % 8) != k, torch.zeros(Z.shape[1], requires_grad=True)
            o = torch.optim.LBFGS([w], max_iter=300)

            def f():
                o.zero_grad()
                v = torch.nn.functional.binary_cross_entropy_with_logits(Z[tr] @ w, ok[tr]) + 3e-3 * w.square().sum()
                v.backward()
                return v
            o.step(f)
            p[~tr] = (Z[~tr] @ w).detach()
        P[name] = dict(area_under_curve=round(auc(p, ok), 3), learned_policies_only=round(auc(p[:1024], ok[:1024]), 3))
    out['prediction_on_starts_left_out'] = P
    json.dump(out, open(HERE / 'results/analysis.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
