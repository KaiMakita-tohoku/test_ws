"""Stage 15, evaluation. Starts 258 - 769 of the common 2,048 (not used for the reward), R3, S0, S1: whole-body motion for every episode.

  python record.py S0 S1                       # motions, physics (R3 exists)
  python stage15.py solve R3 S0 S1             # continuous whole-body motion (C2), kinematic and geometric, 128 episodes at a time -> cache/paths15_<name>.pt
  python stage15.py roll R3 S0 S1              # second search near the first solution for one in which the base keeps rolling
  python stage15.py report                     # -> results/stage15.json (seed 0)
  python stage15.py seeds                      # all seeds (S0, S0_1, S0_2 ..) -> results/stage15_seeds.json; every seed begins with the same R3"""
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


def load15(name):
    return torch.load(HERE / f'cache/paths15_{name}.pt', weights_only=False, map_location='cpu')


def roll(names):
    """flowing.solve for these starts."""
    import flowing
    flowing.load, keep = load15, HERE / 'cache/rolling.pt'
    old = keep.read_bytes()                                                 # flowing.solve writes there; the file of the other starts stays as it is
    try:
        flowing.solve(names)
        new = torch.load(keep, weights_only=False)
        f = HERE / 'cache/rolling15.pt'
        torch.save((torch.load(f, weights_only=False) if f.exists() else {}) | {n: new[n] for n in names}, f)
    finally:
        keep.write_bytes(old)


def episodes(names):
    """Per policy the figures of every episode."""
    from flowing import base_speed, fluent, window
    from reward_check import costs, series
    from reward_fit import F1
    f1, R, E = F1(), torch.load(HERE / 'cache/rolling15.pt', weights_only=False), {}
    for name in names:
        D = load15(name)
        s, ok = D['stats'], D['C2']['ok']
        w, v = window(name, D), base_speed(D['C2']['x'])
        first = ~((torch.where(w, v, 9.).amin(1) < .05) & (torch.where(w, v, -9.).amax(1) > -.05))
        lane = D['lanes'].tolist()
        slow = torch.where(w, v.abs(), 9.).amin(1) * first                  # slowest speed of the axle in the window, 0: stops or turns
        for q, x in R[name]['x'].items():
            j = lane.index(q)
            u = base_speed(x[None])[0]
            slow[j] = u.abs()[w[j][:len(u)]].min()
        ser = series(name, f1, lane)
        c = costs(ser, .10, 'share')
        t, x = ser['t'], ((.10 - ser['f']) / .10).clamp_min(0).square() * ser['live'] * .05
        after = (x * (t > ser['stats']['t_hold'][:, None])).sum(1).cpu()
        dist, F = D['C2']['dist'], D['C2']['dist'].shape[1]
        late = torch.arange(F)[None] > D['hold'][:, None] * 5
        hit = ((dist < 0).any(-1) & late).float().sum(1) * .02
        o = dict(ee=s['true_success'] > 0, whole=ok, cost=c['time'].cpu() * 10, cost_after_hold=after * 10, contact_after_hold=((dist < 0).any(-1) & late).any(1), contact_seconds_after_hold=hit, v_hold=s['v_at_hold'], jerk=s['jerk_int'], jerk_yaw=s['jerk_yaw_int'], time=s['time'], depth=s['depth_max'], turn=s['turn_grasp'], v_flow=ser['stats']['v_flow'].cpu(),
                 stops_after_hold=s['stop_after_grasp'], clearance=D['C2']['table'].amin(1), side=s['i_side'].abs() * 180 / math.pi)
        for q in (.05, .1, .2, .3):
            o[f'ee_flows_{q}'] = fluent(s, q)
            o[f'whole_flows_{q}'] = ok & fluent(s, q)
        for q in (.05, .1):
            o[f'whole_flows_base_rolls_{q}'] = ok & fluent(s, .05) & (slow >= q)
        E[name] = {k: z.float() for k, z in o.items()}
        E[name]['key'] = s['i_key']
    return E


def report(_):
    E, out = episodes(NAMES), dict(starts=[FROM, FROM + N - 1], note='whole body: a continuous motion was found by a kinematic and geometric search; no dynamics of the whole body', policies={}, differences={})
    assert all(torch.equal(E['R3']['key'], E[n]['key']) for n in NAMES), 'other starts'
    ways = dict(all=E['R3']['side'] > -1, front=E['R3']['side'] < 45, side=(E['R3']['side'] >= 45) & (E['R3']['side'] < 135), behind=E['R3']['side'] >= 135)
    for name in NAMES:
        e = E[name]
        out['policies'][name] = {w: {k: round(float(z[m].nanmean()), 4) for k, z in e.items() if k != 'key'} | dict(n=int(m.sum()), v_hold_median=round(float(e['v_hold'][m].median()), 3), turn_median=round(float(e['turn'][m].nanmedian()), 1), clearance_median_whole=round(float(e['clearance'][m & (e['whole'] > 0)].median()), 4)) for w, m in ways.items()}
    for a, b in (('S1', 'S0'), ('S1', 'R3'), ('S0', 'R3')):
        out['differences'][f'{a} - {b}'] = {w: {k: [round(float(d.nanmean()), 4), round(float(1.96 * d[~d.isnan()].std() / (~d.isnan()).sum() ** .5), 4)] for k in E[a] if k not in ('key', 'side') for d in [(E[a][k] - E[b][k])[m]]} for w, m in ways.items()}
    d, x, y = out['differences']['S1 - S0']['all'], out['policies']['S1']['all'], out['policies']['S0']['all']
    main_ = d['whole_flows_0.1']
    out['rule'] = {'main (0.1 m/s, whole body) S1 - S0 above 0 with 95 %': main_[0] - main_[1] > 0, 'EE success at least 95 %': x['ee'] >= .95, 'speed at the hold at least S0 - 0.03': x['v_hold'] >= y['v_hold'] - .03, 'jerk at most 1.1 x S0': x['jerk'] <= 1.1 * y['jerk'], 'cost of F1 lower': d['cost'][0] < 0, 'whole-body share higher': d['whole'][0] > 0}
    out['passed'] = all(out['rule'].values())
    json.dump(out, open(HERE / 'results/stage15.json', 'w'), indent=1)
    torch.save(E, HERE / 'cache/stage15_episodes.pt')
    for w in ways:
        print(w)
        for k in out['policies']['R3']['all']:
            if k != 'side':
                print(f'  {k:32s}', [out['policies'][n][w][k] for n in NAMES], *([out['differences'][q][w][k] for q in out['differences']] if k in d else []))
    print(json.dumps(out['rule'], indent=1), out['passed'])


def seeds(_):
    """S0 and S1 over the seeds against each other and against R3. Units of the errors: seeds (standard deviation) and, for the mean of the seeds, starts (95 %, every start one value: mean over the seeds)."""
    runs = {m: [n for n in (m, f'{m}_1', f'{m}_2') if (HERE / f'cache/paths15_{n}.pt').exists()] for m in ('S0', 'S1')}
    E = episodes(['R3', *runs['S0'], *runs['S1']])
    assert all(torch.equal(E['R3']['key'], e['key']) for e in E.values()), 'other starts'
    a = E['R3']['side']
    ways = dict(all=a > -1, front=a < 45, side=(a >= 45) & (a < 135), behind=a >= 135)
    keys = [k for k in E['R3'] if k not in ('key', 'side')]
    f = lambda z: round(float(z.nanmean()), 4)
    out = dict(starts=[FROM, FROM + N - 1], runs=runs, note='all seeds begin with the same R3: repeatability of the continued training, not of a training from the beginning. whole body: kinematic and geometric search, no dynamics', R3={w: {k: f(E['R3'][k][m]) for k in keys} for w, m in ways.items()})
    for q in ('S0', 'S1'):
        out[q] = {w: {k: (lambda v: dict(seeds=v, mean=round(sum(v) / len(v), 4), sd=round(float(torch.tensor(v).std()), 4)))([f(E[n][k][m]) for n in runs[q]]) for k in keys} for w, m in ways.items()}
    M = {q: {k: torch.stack([E[n][k] for n in runs[q]]).nanmean(0) for k in keys} for q in runs} | {'R3': E['R3']}

    def diff(x, y, m):
        d = (x - y)[m]
        d = d[~d.isnan()]
        return [round(float(d.mean()), 4), round(float(1.96 * d.std() / len(d) ** .5), 4)]
    out['differences'] = {f'{p} - {q}': {w: {k: diff(M[p][k], M[q][k], m) for k in keys} for w, m in ways.items()} for p, q in (('S1', 'S0'), ('S1', 'R3'), ('S0', 'R3'))}
    out['per_seed'] = {f'{p} - {q}, seed {i}': {w: {k: diff(E[runs[p][i]][k], (E[runs[q][i]] if q != 'R3' else E['R3'])[k], m) for k in keys} for w, m in ways.items()} for p, q in (('S1', 'S0'), ('S1', 'R3'), ('S0', 'R3')) for i in range(len(runs['S1']))}
    json.dump(out, open(HERE / 'results/stage15_seeds.json', 'w'), indent=1)
    torch.save(E, HERE / 'cache/stage15_episodes_all.pt')
    for w in ways:
        print(w)
        for k in keys:
            print(f'  {k:28s} R3 {out["R3"][w][k]:8.3f}  S0 {out["S0"][w][k]["seeds"]} {out["S0"][w][k]["mean"]}  S1 {out["S1"][w][k]["seeds"]} {out["S1"][w][k]["mean"]} ', *[(q, *v[w][k]) for q, v in out['differences'].items()])


def films(names):
    """For film.py: the first solution (C2) and, where there is one, the solution in which the base keeps rolling (ROLL), checked again -> cache/paths15_film_<name>.pt"""
    P, R = P_.Path(tables.Reach()), torch.load(HERE / 'cache/rolling15.pt', weights_only=False)
    for name in names:
        D, x = load15(name), R[name]['x']
        lane = D['lanes'].tolist()
        E = {k: v.clone() for k, v in D['C2'].items()}
        for q in x:
            j = lane.index(q)
            M = Some(name, [q])
            K = M.live.shape[1]
            a, y, e = P.check(x[q][None, :K].to(P_.DEV), M.live, M.fine, M.boxes(), torch.full((1,), .1, device=P_.DEV))
            F = y.shape[1]
            E['fine'][j, :F], E['dist'][j, :F], E['ok'][j] = y[0].cpu(), e['dist'][0].cpu(), bool(a['ok'][0])
            for k in ('table', 'distance', 'turning'):
                E[k][j] = a[k][0].cpu()
        torch.save(dict(D, ROLL=E, rolls=list(x)), HERE / f'cache/paths15_film_{name}.pt')


if __name__ == '__main__':
    {'solve': solve, 'roll': roll, 'report': report, 'films': films, 'seeds': seeds}[sys.argv[1]](sys.argv[2:] or list(NAMES))
