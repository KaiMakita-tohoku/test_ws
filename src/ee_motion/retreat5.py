"""How often does the gripper go backwards, and what would be lost if it were forbidden? Stored motions of the 128 development starts only (cache/signal_truth.pt of reward5.py); no training, no simulator, no search. Rules, fixed before: knowledge/tasks/ee_learning_design.md, 30.

  v_f = x' cos(yaw) + y' sin(yaw) of the reference, every 0.01 s; back: v_f < -0.001 m/s.   sideways, vertical and turning stay free

  CUDA_VISIBLE_DEVICES= python retreat5.py    -> results/actor/signal/retreat.json, cache/retreat.pt"""
import json

import torch

from pose import HERE

EPS, SIDES, PARTS = 1e-3, ('front', 'side', 'behind'), ('approach', 'grasp', 'leaving')


def measure(v, yaw, ticks, a, b):
    """v [N, T, 2], yaw [N, T]; a, b: ticks at which the grasp section begins and ends."""
    T = torch.arange(v.shape[1])[None]
    on = T < ticks[:, None]
    f = torch.where(on, v[..., 0] * torch.cos(yaw) + v[..., 1] * torch.sin(yaw), torch.zeros(()))
    back, sec = f < -EPS, dict(approach=T < a[:, None], grasp=(T >= a[:, None]) & (T <= b[:, None]), leaving=T > b[:, None])
    o = dict(peak=(-f).clamp_min(0).amax(1), seconds=back.sum(1) * .01, metres=(-f).clamp_min(0).sum(1) * .01, at_start=f[:, 0] < -EPS)
    first = torch.where((f >= -EPS).any(1), (f >= -EPS).float().argmax(1), ticks)                         # those that begin going backwards: until when
    after = torch.where(T >= first[:, None], f, torch.zeros(()))
    o |= dict(start_speed=f[:, 0], start_until=first * .01, peak_after_the_start=(-after).clamp_min(0).amax(1), metres_after_the_start=(-after).clamp_min(0).sum(1) * .01)
    for k, m in sec.items():
        w = torch.where(m, f, torch.zeros(()))
        o |= {f'peak_{k}': (-w).clamp_min(0).amax(1), f'metres_{k}': (-w).clamp_min(0).sum(1) * .01, f'seconds_{k}': (back & m).sum(1) * .01}
    path = (v.norm(dim=-1) * on).sum(1) * .01
    return o | dict(path=path, forward_at_grasp=f[torch.arange(len(f)), ((a + 30).clamp(0, f.shape[1] - 1))])


def collect():
    D = torch.load(HERE / 'cache/signal_truth.pt', map_location='cpu', weights_only=False)
    key = lambda s, k, x: (int(s), int(k), x.numpy().round(4).tobytes())
    want, out = {(D['set'][i], *key(D['start'][i], D['kind'][i], D['action'][i])): i for i in range(len(D['start']))}, None
    for q in sorted(set(D['set'])):
        c, j = (torch.load(HERE / f'cache/{f}_{q}.pt', map_location='cpu', weights_only=False) for f in ('cand', 'phys'))
        kind, j = c['kind'] if 'kind' in c else c['quick']['kind'], j['judged']
        rows = [(n, want.pop((q, *key(n % 128, kind[n], c['action'][n])), None)) for n in range(len(kind))]
        i, at = (torch.tensor(v) for v in zip(*[r for r in rows if r[1] is not None]))
        plan = (c['t_grasp'][i] * 100).round().long()
        beam, hold = j['beam'][i].long(), j['hold'][i].long()
        ok = (beam >= 0) & (hold >= 0)
        a, b = torch.where(ok, beam, plan) - 30, torch.where(ok, hold, plan) + 30
        o = measure(c['motion']['vref'][i][..., :2], c['motion']['pref'][i][..., 3], c['ticks'][i].long(), a, b)
        if out is None:
            out = {k: torch.zeros(len(D['start']), dtype=v.dtype) for k, v in o.items()}
        for k, v in o.items():
            out[k][at] = v
    assert not want, len(want)
    torch.save(out, HERE / 'cache/retreat.pt')
    return D, out


def main():
    D, B = collect()
    good, start, g3 = D['good'], D['start'], D['start'] * 3 + D['kind']
    r = lambda v: round(float(v.float().mean()), 4) if len(v) else None
    q = lambda v: [round(float(x), 4) for x in v.quantile(torch.tensor([.5, .9, 1.]))] if len(v) else None
    # rules: which motions stay
    keep = {'never': B['peak'] <= EPS, 'never, a start that goes backwards forgiven': B['peak_after_the_start'] <= EPS, 'never in approach and grasp': torch.maximum(B['peak_approach'], B['peak_grasp']) <= EPS, 'never in the grasp': B['peak_grasp'] <= EPS, 'never in leaving': B['peak_leaving'] <= EPS}
    keep |= {f'peak up to {x} m/s': B['peak'] <= x for x in (.02, .05, .1, .2)} | {f'in all up to {x} m': B['metres'] <= x for x in (.01, .02, .05, .1)}
    random_ = torch.tensor([a == 'T_N1' for a in D['set']])
    masks = dict(all=torch.ones_like(good), **{s: D['side'] == i for i, s in enumerate(SIDES)}, **{f'kind {k}': D['kind'] == k for k in range(3)}, random_only=random_, random_only_behind=random_ & (D['side'] == 2), late=D['stage'] == 2, late_behind=(D['stage'] == 2) & (D['side'] == 2))
    out = dict(note=__doc__.split('\n')[0], motions=len(good), back={}, rules={}, inside_a_start={}, sets={})
    for a, m in masks.items():
        for h, w in (('every motion', m), ('good', m & good)):
            b = B['peak'][w] > EPS
            out['back'][f'{a}, {h}'] = dict(motions=int(w.sum()), share=r(b), at_the_start=r(B['at_start'][w]), only_at_the_start=r(b & (B['peak_after_the_start'][w] <= EPS)), of_those_that_go_back_median_90_most=dict(peak=q(B['peak'][w][b]), seconds=q(B['seconds'][w][b]), metres=q(B['metres'][w][b])),
                                               share_by_section={s: r(B[f'peak_{s}'][w] > EPS) for s in PARTS}, metres_by_section={s: r(B[f'metres_{s}'][w]) for s in PARTS}, forward_speed_when_the_beam_breaks=r(B['forward_at_grasp'][w]))
        out['rules'][a] = {}
        for k, z in keep.items():
            has = torch.zeros(128).index_add_(0, start[m & good], torch.ones(int((m & good).sum()))) > 0
            left = torch.zeros(128).index_add_(0, start[m & good & z], torch.ones(int((m & good & z).sum()))) > 0
            out['rules'][a][k] = dict(motions_kept=r(z[m]), good_lost=r(~z[m & good]), good_among_kept=r(good[m & z]), good_among_all=r(good[m]), starts_with_a_good_one=int(has.sum()), of_these_still=int(left.sum()), share=round(float(left.sum() / has.sum()), 4), lost_starts=(has & ~left).nonzero()[:, 0].tolist())
        # same start and kind: is the one that goes backwards the worse one?
        z = keep['never'].float()
        n = lambda w: torch.zeros(384).index_add_(0, g3[w], torch.ones(int(w.sum())))
        o = {}
        for name, y in dict(good=good, whole=D['whole'], grasp=D['got']).items():
            A, C, E, F = n(m & (z > 0) & y), n(m & (z > 0) & ~y), n(m & (z == 0) & y), n(m & (z == 0) & ~y)
            x = torch.stack((A * F, C * E), 1).view(128, 3, 2).sum(1)                                        # pairs: forward good and back bad | forward bad and back good
            i = torch.randint(128, (4000, 128), generator=torch.Generator().manual_seed(0))
            f = x[i].sum(1)
            o[name] = dict(pairs=int(x.sum()), forward_is_the_better=round(float(x[:, 0].sum() / x.sum()), 3), interval_95=[round(float(v), 3) for v in (f[:, 0] / f.sum(1)).nanquantile(torch.tensor([.025, .975]))])
        out['inside_a_start'][a] = o
    # after the verdict: the same comparison inside a start for the sections, and how far the gripper points away from where it goes
    out['inside_a_start_by_section'] = {}
    for a in ('all', 'behind', 'random_only'):
        m = masks[a]
        for k in ('never in approach and grasp', 'never in the grasp', 'never in leaving'):
            for name, y in dict(good=good, whole=D['whole']).items():
                n, z = (lambda w: torch.zeros(384).index_add_(0, g3[w], torch.ones(int(w.sum())))), keep[k]
                x = torch.stack((n(m & z & y) * n(m & ~z & ~y), n(m & z & ~y) * n(m & ~z & y)), 1).view(128, 3, 2).sum(1)
                f = x[torch.randint(128, (4000, 128), generator=torch.Generator().manual_seed(0))].sum(1)
                out['inside_a_start_by_section'][f'{a}, {k}, {name}'] = v = dict(pairs=int(x.sum()), forward_is_the_better=round(float(x[:, 0].sum() / x.sum()), 3), interval_95=[round(float(q_), 3) for q_ in (f[:, 0] / f.sum(1)).nanquantile(torch.tensor([.025, .975]))])
                print(a, k, name, v)
    for s in ('F25_E1', 'F49_E1', 'F49_mode', 'M49_E1', 'M49_mode', 'K49_E1', 'T_E1', 'T_N1'):
        w = torch.tensor([a == s for a in D['set']])
        out['sets'][s] = dict(motions=int(w.sum()), back=r(B['peak'][w] > EPS), good=int((w & good).sum()), good_that_go_back=r(B['peak'][w & good] > EPS))
    v, d = keep['never'], out['rules']
    out['fits'] = dict(all=d['all']['never']['share'] >= .95, behind=d['behind']['never']['share'] >= .90)
    json.dump(out, open(HERE / 'results/actor/signal/retreat.json', 'w'), indent=1)
    for a in ('all', *SIDES, 'random_only', 'random_only_behind', 'late_behind'):
        print('==', a), print(json.dumps(out['back'][f'{a}, every motion'])), print(json.dumps(out['back'][f'{a}, good'])), print(json.dumps(out['inside_a_start'][a]))
        for k, x in d[a].items():
            print('  ', k, x)
    print(out['sets'], out['fits'])


if __name__ == '__main__':
    main()
