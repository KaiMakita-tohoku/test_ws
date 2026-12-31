"""python -m ee_field_rl.verify_figure -> results/figures/verify.png from results/verify.json"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from . import config as F

BLUE, ORANGE, INK = '#2a78d6', '#eb6834', '#374151'
d = json.load(open(F.RESULTS / 'verify.json'))
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), layout='constrained')
z = ax[0]
n = ['A\n1000 Hz\nwide', 'B\n1000 Hz\nnear', 'C\n400 Hz\nwide', 'D\n400 Hz\nnear']
for k, (rule, c, lab) in enumerate((('last, 0 ms', ORANGE, 'judgement of g1 .. g3'), ('half_of_the_time, 0 ms', BLUE, 'both fingers press half of each 10 ms'))):
    y = [d['judgement'][q]['rules'][rule]['percent'] for q in 'ABCD']
    b = z.bar([i + (k - .5) * .38 for i in range(4)], y, .36, color=c, label=lab)
    z.bar_label(b, [f'{v:.1f}' for v in y], fontsize=9)
z.set_xticks(range(4), n), z.set_ylabel('held to the end, but judged as lost [%]'), z.legend(frameon=False), z.set_title('Misjudged holds')
z = ax[1]
p = d['place']['A']
for k, (q, c, lab) in enumerate((('wide', ORANGE, 'wide: at this distance'), ('near', BLUE, 'near: the same motions within 45 m'))):
    y = [v['kept_but_failed_percent'][q] for v in p.values()]
    b = z.bar([i + (k - .5) * .38 for i in range(3)], y, .36, color=c, label=lab)
    z.bar_label(b, [f'{v:.1f}' for v in y], fontsize=9)
z.set_xticks(range(3), list(p)), z.set_xlabel('distance from the origin in the wide layout, 1000 Hz'), z.set_ylabel('held to the end, but judged as lost [%]'), z.legend(frameon=False), z.set_title('The place of a lane matters')
z = ax[2]
c = d['compared']['D minus B']
G = dict(all='all', V0='V0', V1='V1', thin_below_35_mm='below 35 mm', fast_from_1_m_s='from 1.0 m/s', V1_alpha_from_30='angle from 30 deg', V1_lowest_point_below_6_mm='lowest point below 6 mm')
for k, (q, col, lab) in enumerate((('held_once', INK, 'held once'), ('kept_true', BLUE, 'really held to the end'), ('kept_chosen_and_no_stop', ORANGE, 'judged held, no stop'))):
    v = [c[q][g] for g in G]
    y = [len(G) - i - (k - 1) * .22 for i in range(len(G))]
    z.errorbar([a['difference'] for a in v], y, xerr=[[a['difference'] - a['low'] for a in v], [a['high'] - a['difference'] for a in v]], fmt='o', color=col, ms=5, capsize=2, label=lab)
z.axvline(0, color=INK, lw=1), z.axvline(-2, color='#b91c1c', lw=1, ls=':'), z.set_yticks(range(len(G), 0, -1), list(G.values())), z.set_xlabel('400 Hz minus 1000 Hz, same motions [points, 95 %]'), z.legend(frameon=False, fontsize=8, loc='upper right'), z.set_title('400 Hz loses nothing (dotted: allowed loss)')
[(q.grid(alpha=.25), q.spines[['top', 'right']].set_visible(False)) for q in ax]
fig.savefig(F.RESULTS / 'figures/verify.png', dpi=105)
