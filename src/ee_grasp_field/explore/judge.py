"""How good is the function? `monitor` during the main run (check and region trials of the pilot, never learned from) and the final judgement (judge RUN -> <RUN>/final.json) on trials that nothing has seen."""
import json
import sys
import time

import torch

from .model import Model, scores
from .run import LEARN, folder, read
from .space import load


def verdicts(said, y, n, at=.9, need=.9):
    """Single conditions: `said` rate, `y` measured rate of n trials. A condition is good if at least `need` was measured."""
    good, yes = y >= need, said >= at
    noise = (y * (1 - y) / (n - 1)).mean()
    r = lambda a, b: round(float(a.sum() / b.sum()), 3) if bool(b.any()) else None
    return dict(points=len(y), good=int(good.sum()), called_good=int(yes.sum()), right=round(float((good == yes).float().mean()), 3), false_positive_rate=r(yes & ~good, ~good), false_negative_rate=r(good & ~yes, good), of_those_called_good_really_good=r(yes & good, yes), of_those_called_good_at_least_80=r(yes & (y >= .8), yes), measured_where_called_good=round(float(y[yes].mean()), 3) if bool(yes.any()) else None, error_without_the_noise=round(float(((y - said).square().mean() - noise).clamp_min(0).sqrt()), 3))


def at_points(m, X, y, n):
    """Mean of the function over the n trials of each condition (their errors of aim and angle included) against what was measured."""
    said, got = m(X).cpu().view(-1, n).mean(1), y.view(-1, n).mean(1)
    edge = (said > .3) & (said < .97)
    return {'90 %': verdicts(said, got, n), 'asked for 95 %': verdicts(said, got, n, at=.95), 'near the border': verdicts(said[edge], got[edge], n) if int(edge.sum()) > 5 else None}


def seconds(m):
    x = m.sp.sobol(4096, 5)
    c = Model(m.conf, 'cpu')
    c.k1, c.k2, c.c, c.pairs = m.k1.cpu(), m.k2.cpu(), m.c.cpu(), m.pairs
    [c(x[:1]) for _ in range(3)]
    t = time.time()
    [c(x[:1]) for _ in range(50)]
    a = (time.time() - t) / 50
    x = x.to(m.dev)
    m(x), torch.cuda.synchronize()
    t = time.time()
    [m(x) for _ in range(10)], torch.cuda.synchronize()
    return dict(one_on_the_cpu_ms=round(1000 * a, 2), batch_4096_on_the_gpu_ms=round(100 * (time.time() - t), 2))


def monitor(run, conf, P, have, now, say):
    """A line in monitor.json for every `every_trials` more (and one at the beginning)."""
    f = run / 'monitor.json'
    H = json.load(open(f)) if f.exists() else []
    if H and have - H[-1]['trials'] < conf['monitor']['every_trials'] * .9:
        return H
    X, y, _, _ = read(run, LEARN)
    m = Model(conf).fit(X, y)
    (run / 'functions').mkdir(exist_ok=True)
    m.save(run / f'functions/{len(X):08d}.pt')
    old = folder(conf['reuse'][0])
    C = read(old, ('check',))
    n = load(old / 'config.json')['lanes']
    even = (torch.arange(len(C[1])) // n) % 4 < 2
    p = m(C[0]).cpu()
    R = read(old, ('region',))
    q = m(X[:: max(1, len(X) // 200_000)]).cpu()
    few = lambda s: {k: s[k] for k in ('log_loss', 'auc', 'brier', 'calibration_error', 'where_it_says_90', 'share_of_the_grasps_found_there')}
    small, fast = C[0][:, P.sp.i['d']] <= .03, C[0][:, P.sp.i['v']] >= 1.25
    h = dict(trials=have, learned_from=len(X), seconds=round(now), border=few(scores(p[~even], C[1][~even])), even=few(scores(p[even], C[1][even])), border_small_objects=few(scores(p[~even & small], C[1][~even & small])), border_fast=few(scores(p[~even & fast], C[1][~even & fast])), conditions=at_points(m, R[0], R[1], 64), learning_set_log_loss=scores(q, y[:: max(1, len(X) // 200_000)])['log_loss'], time=seconds(m))
    H.append(h)
    json.dump(H, open(f, 'w'), indent=1)
    c = h['conditions']['90 %']
    say('MONITOR', have, 'border log loss', h['border']['log_loss'], 'auc', h['border']['auc'], 'calibration', h['border']['calibration_error'], '| conditions: error', c['error_without_the_noise'], 'right', c['right'], 'false +', c['false_positive_rate'], 'false -', c['false_negative_rate'], '| small', h['border_small_objects']['log_loss'], 'fast', h['border_fast']['log_loss'])
    return H


def final(run):
    """The last fit on the final set, once."""
    run = folder(run)
    f = run / 'final.json'
    assert not f.exists(), 'the final set has been used already'
    conf, z = load(run / 'config.json'), torch.load(run / 'final_points.pt', weights_only=False)
    fs = sorted((run / 'functions').glob('*.pt'))
    X, y, _, _ = read(run, LEARN)
    m = Model.read(fs[-1]) if int(fs[-1].stem) == len(X) else Model(conf).fit(X, y)
    m.save(run / 'function.pt')
    from .run import shards
    F = lambda names: [torch.load(p, weights_only=False) for s in names for p in sorted((run / f'data/{s}').glob('*.pt'))]
    first = next(s['name'] for s in shards(run) if s['stage'] == 'final')
    a = F([first])
    XX, yy = torch.stack([b['X'] for b in a]), torch.stack([b['result']['success'].float() for b in a])
    out = dict(note=__doc__, learned_from=len(X), numbers=len(m.c), even_over_all_ranges=scores(m(XX[:2].flatten(0, 1)).cpu(), yy[:2].flatten()), near_the_border=scores(m(XX[2:].flatten(0, 1)).cpu(), yy[2:].flatten()), conditions={}, time=seconds(m))
    b = F(z['shards'])
    XX, yy, n = torch.cat([q['X'] for q in b]), torch.cat([q['result']['success'].float() for q in b]), z['same']
    each = lambda w: (XX.view(-1, n, XX.shape[1])[w].flatten(0, 1), yy.view(-1, n)[w].flatten())
    free = z['free']
    i = {k: j for j, k in enumerate(conf['variables'])}
    out['conditions'] = {'drawn without asking the function': at_points(m, *each(free), n), 'called 90 % by the function': at_points(m, *each(~free), n)}
    for lab, w in dict(small_below_30_mm=z['X'][:, i['d']] < .03, mm_30_50=(z['X'][:, i['d']] >= .03) & (z['X'][:, i['d']] < .05), wide_over_50_mm=z['X'][:, i['d']] >= .05, slow_below_1=z['X'][:, i['v']] < 1, fast_over_1=z['X'][:, i['v']] >= 1, pitch_below_0=z['X'][:, i['pitch']] < 0, pitch_0_30=(z['X'][:, i['pitch']] >= 0) & (z['X'][:, i['pitch']] < 30), pitch_over_30=z['X'][:, i['pitch']] >= 30, al_below_30=z['X'][:, i['al']].abs() < 30, al_over_30=z['X'][:, i['al']].abs() >= 30).items():
        out['conditions'][lab] = at_points(m, *each(w), n)
    json.dump(out, open(f, 'w'), indent=1)
    torch.save(dict(X=z['X'], free=free, measured=yy.view(-1, n).mean(1), said=m(XX).cpu().view(-1, n).mean(1), said_at_the_middle=m(z['X']).cpu()), run / 'final_measured.pt')
    print(json.dumps({k: v for k, v in out.items() if k != 'note'}, indent=0))


if __name__ == '__main__':
    final(sys.argv[1])
