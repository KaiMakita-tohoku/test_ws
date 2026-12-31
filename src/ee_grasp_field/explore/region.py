"""Is the region of the figure true? The best aim and height were chosen by the function itself, which flatters it. New trials: python -m ee_grasp_field.explore.region plan|report RUN (between them: explore.worker RUN <shard>)
245 points (diameter, pitch, direction, speed), 64 trials each around the chosen aim: aim +-3 mm, height +-3 mm, object 7 .. 11 cm, 50 .. 200 g, frictions 0.5 .. 0.9, any place and edge."""
import json
import sys

import torch

from .model import Model
from .report import best
from .run import Plan, folder, read
from .space import load

POINTS, SAME = 245, 64


def plan(run):
    run = folder(run)
    conf, m, g = load(run / 'config.json'), Model.read(run / 'function.pt'), torch.Generator().manual_seed(4242)
    P = Plan(run, conf)
    sp, n = P.sp, 6000
    r = torch.rand(n, 4, generator=g)
    k = dict(pitch=-30 + 120 * r[:, 0], al=-180 + 360 * r[:, 1], d=.018 + .047 * r[:, 2], v=.2 + 1.6 * r[:, 3])
    p, side, clear = best(m, sp, **k)
    a, b = (p >= .9).nonzero()[:165, 0], ((p > .4) & (p < .9)).nonzero()[:POINTS - 165, 0]
    i = torch.cat((a, b))
    X = sp.scale(torch.rand(len(i) * SAME, len(sp.names), generator=g))
    e = i.repeat_interleave(SAME)
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(len(e), generator=g)
    for name, v in dict({q: t[e] for q, t in k.items()}, vz=torch.zeros(len(e)), side=side[e] + u(-.003, .003), clear=(clear[e] + u(-.003, .003)).clamp_min(.002), h=u(.07, .11), m=u(.05, .2), mu_f=sp.step('mu_f', u(.5, .9)), mu_t=sp.step('mu_t', u(.5, .9)), close=torch.full((len(e),), .4), delay=torch.full((len(e),), .01), torque=torch.full((len(e),), 1.3)).items():
        X[:, sp.i[name]] = v
    name = P.write('region', X[None])
    torch.save(dict(points={q: t[i] for q, t in k.items()}, said=p[i], side=side[i], clear=clear[i], expected=m(X).cpu().view(-1, SAME).mean(1)), run / 'region.pt')
    print(name)


def report(run):
    run = folder(run)
    z = torch.load(run / 'region.pt', weights_only=False)
    y = read(run, ('region',))[1].view(-1, SAME).mean(1)
    hi, x = z['said'] >= .9, z['points']
    noise = (y * (1 - y) / (SAME - 1)).mean()
    out = dict(note=__doc__, points=len(y), says_90=dict(points=int(hi.sum()), mean_said=round(float(z['said'][hi].mean()), 3), measured=round(float(y[hi].mean()), 3), measured_at_least_90=round(float((y[hi] >= .9).float().mean()), 3), measured_at_least_80=round(float((y[hi] >= .8).float().mean()), 3), worst=round(float(y[hi].min()), 3)), says_40_to_90=dict(points=int((~hi).sum()), mean_said=round(float(z['said'][~hi].mean()), 3), measured=round(float(y[~hi].mean()), 3)),
               function_averaged_over_the_same_errors=dict(error_without_the_noise=round(float(((y - z['expected']).square().mean() - noise).clamp_min(0).sqrt()), 3), mean_said=round(float(z['expected'].mean()), 3), measured=round(float(y.mean()), 3)), by_group={})
    for lab, m in dict(pitch_below_0=x['pitch'] < 0, pitch_0_30=(x['pitch'] >= 0) & (x['pitch'] < 30), pitch_30_60=(x['pitch'] >= 30) & (x['pitch'] < 60), pitch_60_90=x['pitch'] >= 60, al_below_30=x['al'].abs() < 30, al_30_60=(x['al'].abs() >= 30) & (x['al'].abs() < 60), al_over_90=x['al'].abs() > 90, slow_below_1=x['v'] < 1, fast_over_1=x['v'] >= 1, thin_below_30=x['d'] < .03, wide_over_50=x['d'] > .05).items():
        q = m & hi
        out['by_group'][lab] = dict(points=int(q.sum()), measured=round(float(y[q].mean()), 3), at_least_90=round(float((y[q] >= .9).float().mean()), 3)) if bool(q.any()) else None
    json.dump(out, open(run / 'region.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'note'}, indent=0))


if __name__ == '__main__':
    dict(plan=plan, report=report)[sys.argv[1]](sys.argv[2])
