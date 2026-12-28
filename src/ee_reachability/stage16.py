"""Stage 16, evaluation of S1b against R3 and S1 on the 512 starts of stage 15 (258 - 769; their results were already known when S1b was designed) -> results/stage16.json, figures/stage16.png

  python record.py S1b; python stage15.py solve S1b; python stage15.py roll S1b; python stage16.py
Targets fixed before the training: knowledge/tasks/ee_stage16_plan.md. S1: seed 0 for the pairs, three seeds for the spread."""
import json

import matplotlib
import torch

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import speed15  # noqa: E402
from model import HERE  # noqa: E402
from stage15 import FROM, N, episodes  # noqa: E402

NAMES = ('R3', 'S1', 'S1_1', 'S1_2', 'S1b')
BEFORE, CLOSE, AFTER = 50, 11, 100                                          # ticks before the beam; points from beam to hold; ticks after the hold


def course(name):
    """Horizontal speed of the TCP: 0.5 s before the beam (every 0.05 s) | beam to hold in 11 equal parts | 1 s after the hold."""
    d = torch.load(HERE / f'cache/motion_{name}.pt', weights_only=False, map_location='cpu')
    i, a = torch.arange(FROM, FROM + N), torch.arange(N)
    sp, n, k = d['motion']['v'][i][..., :2].norm(dim=-1), d['ticks'][i], {q: d['stats'][q][i] for q in ('t_ir', 't_hold', 'true_success')}
    ir, hold = (k['t_ir'] * 100).round().long() - 1, (k['t_hold'] * 100).round().long() - 1
    ok = (k['true_success'] > 0) & (ir > 0) & (hold > ir)
    at = lambda t: torch.where(ok & (t >= 0) & (t < n), sp[a, t.clamp(0, sp.shape[1] - 1)], torch.nan)
    x = [at(ir - t) for t in range(BEFORE, 0, -5)] + [at((ir + (hold - ir) * j / (CLOSE - 1)).round().long()) for j in range(CLOSE)] + [at(hold + t) for t in range(5, AFTER + 1, 5)]
    m = torch.where((torch.arange(sp.shape[1])[None] >= ir[:, None]) & (torch.arange(sp.shape[1])[None] <= hold[:, None] + 30), sp, 9.).amin(1)
    return torch.stack(x, 1), torch.where(ok, (hold - ir) * .01, torch.nan), torch.where(ok, m, torch.nan)


def main():
    E = episodes(list(NAMES))
    assert all(torch.equal(E['R3']['key'], e['key']) for e in E.values()), 'other starts'
    a = E['R3']['side']
    ways = dict(all=a > -1, front=a < 45, side=(a >= 45) & (a < 135), behind=a >= 135)
    C = {}
    for q in NAMES:
        C[q], E[q]['closing_time'], E[q]['slowest_from_beam_to_0.3_s_after'] = course(q)
    keys = [k for k in E['R3'] if k not in ('key', 'side')]
    f = lambda z: round(float(z.nanmean()), 4)

    def diff(x, y, m):
        d = (x - y)[m]
        d = d[~d.isnan()]
        return [round(float(d.mean()), 4), round(float(1.96 * d.std() / len(d) ** .5), 4)]
    out = dict(starts=[FROM, FROM + N - 1], note='whole body: kinematic and geometric search, no dynamics; S1b one seed; the starts were seen before', policies={q: {w: {k: f(E[q][k][m]) for k in keys} for w, m in ways.items()} for q in NAMES}, differences={f'S1b - {q}': {w: {k: diff(E['S1b'][k], E[q][k], m) for k in keys} for w, m in ways.items()} for q in NAMES[:-1]})
    x, s, r = (out['policies'][q]['all'] for q in ('S1b', 'S1', 'R3'))
    d, dr = out['differences']['S1b - S1']['all'], out['differences']['S1b - R3']['all']
    out['targets'] = {'EE success >= 95 %': x['ee'] >= .95, 'whole body as S1 (upper end of S1b - S1 >= 0, at least 77 %)': sum(d['whole']) >= 0 and x['whole'] >= .77, 'speed at the hold >= 0.27 m/s': x['v_hold'] >= .27, 'whole body and non-stop 0.1 m/s above R3': x['whole_flows_0.1'] > r['whole_flows_0.1'], 'the same at 0.2 m/s': x['whole_flows_0.2'] > r['whole_flows_0.2'],
                      'contact after the hold as S1 (lower end <= 0, at most 20 %)': d['contact_after_hold'][0] - d['contact_after_hold'][1] <= 0 and x['contact_after_hold'] <= .20, 'jerk at most 1.1 x S1': x['jerk'] <= 1.1 * s['jerk'] and x['jerk_yaw'] <= 1.1 * s['jerk_yaw']}
    out['above_R3_with_95_percent'] = {k: dr[k][0] - dr[k][1] > 0 for k in ('whole', 'whole_flows_0.1', 'whole_flows_0.2', 'v_hold')}
    out['course'] = dict(points='0.5 .. 0.05 s before the beam | beam .. hold in 11 parts | 0.05 .. 1 s after the hold', **{q: {w: [round(float(v), 3) for v in C[q][m].nanmean(0)] for w, m in ways.items()} for q in NAMES})
    json.dump(out, open(HERE / 'results/stage16.json', 'w'), indent=1)
    torch.save(E, HERE / 'cache/stage16_episodes.pt')
    for w in ways:
        print(w)
        for k in keys:
            print(f'  {k:34s}', *[f"{out['policies'][q][w][k]:8.3f}" for q in NAMES], out['differences']['S1b - S1'][w][k], out['differences']['S1b - R3'][w][k])
    print(json.dumps(out['targets'], indent=1), out['above_R3_with_95_percent'])
    speed15.main(['S1b'], 'speed16.json')
    figure(out)


def figure(out):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    col = dict(R3='#6b7280', S1='#eb6834', S1b='#2a78d6')
    x = [-.5 + .05 * i for i in range(10)] + [.24 * j / 10 for j in range(11)] + [.24 + .05 * j for j in range(1, 21)]
    for z, w in zip(ax[:2], ('all', 'behind')):
        for q, c in col.items():
            z.plot(x, out['course'][q][w], color=c, lw=2, label=q)
        z.axvspan(0, .24, color='#e5e7eb', zorder=0)
        z.set(title=f'horizontal speed of the TCP, {w}', xlabel='time from the beam [s] (closing drawn as 0.24 s)', ylabel='m/s', ylim=(0, None))
        z.legend(frameon=False)
    k = dict(whole='whole body', contact_after_hold='contact\nafter hold', **{'whole_flows_0.1': 'whole +\nnon-stop 0.1', 'whole_flows_0.2': 'whole +\nnon-stop 0.2', 'whole_flows_base_rolls_0.05': 'base\nrolls too'})
    for i, (q, c) in enumerate(col.items()):
        v = [100 * out['policies'][q]['all'][n] for n in k]
        b = ax[2].bar([j + .27 * (i - 1) for j in range(len(k))], v, .25, color=c, label=q)
        ax[2].bar_label(b, fmt='%.0f', fontsize=8)
    ax[2].set_xticks(range(len(k)), k.values(), fontsize=8)
    ax[2].set(title='share of 512 starts [%] (S1, S1b: seed 0)', ylim=(0, 100))
    ax[2].legend(frameon=False)
    for z in ax:
        z.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(), fig.savefig(HERE / 'figures/stage16.png', dpi=130)


if __name__ == '__main__':
    main()
