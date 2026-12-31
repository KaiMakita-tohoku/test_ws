"""Films of a trained variant in Isaac Sim: python -m ee_field_rl.film_after NAME ..  (sets of evaluate.py). For each set the motion in the middle of the successes, the one with the largest angle between travel and yaw, the fastest, and a failure, drawn from the states that evaluate.py recorded. No trial is run again."""
import json
import sys

import torch

from . import config as F
from .evaluate import OUT


def main(*names):
    from .film3d import draw
    items = []
    for n in names:
        c, p = (torch.load(OUT / f'{k}_{n}.pt', map_location='cpu', weights_only=False) for k in ('cand', 'phys'))
        j, f = p['judged'], c['some']
        good, al, v = f & j['held_after'].bool(), c['alpha'].abs(), j['v_hold']
        x = torch.stack((v / .3, al / .35, c['ticks'] / 300.), 1)
        i = good.nonzero()[:, 0]
        pick = {}
        if len(i):
            pick = dict(usual=int(i[(x[i] - x[i].median(0).values).square().sum(1).argmin()]), fastest=int(torch.where(good, v, -1.).argmax()))
            if float(al[good].max()) > .1:
                pick['most_beside_the_yaw'] = int(torch.where(good, al, -1.).argmax())
        bad = (f & ~j['held_after'].bool() & (j['beam'] >= 0)).nonzero()[:, 0]
        if len(bad):
            pick['failure'] = int(bad[0])
        items += [(f'{n}_{k}', p['series'], j, c['scene'], c['ticks'], c['alpha'], c['motion']['pref'], i) for k, i in pick.items()]
    draw(items, F.RESULTS / f'videos/{names[0]}.json')


if __name__ == '__main__':
    from ee_grasp_field import sim as S
    main(*sys.argv[1:]), S.leave()
