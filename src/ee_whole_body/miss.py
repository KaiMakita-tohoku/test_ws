"""Why does the hand miss its place at the grasp although the whole body was found? Stored runs only (cache/forward_followed_ball.pt, B-F, track.Hand); nothing is changed or tuned. python -m ee_whole_body.miss -> results/miss.json

Window: 0.3 s before to 0.3 s after the planned beam, as in report.measure. Error = measured hand - planned hand, split along the planned travel, sideways (left +) and up."""
import json
import math

import torch

from . import HERE
from . import forward_report as FR
from . import robot as R
from .report import measure, wrap

DEV, D = 'cuda:0', math.pi / 180


def recount():
    """Successes and good places of all stored runs, compared as before (sample n) and as it should be (n + 1)."""
    from . import report as RP
    from . import resolve as Q
    d0 = torch.load(HERE / 'cache/chosen.pt', weights_only=False)
    out, was = {}, RP.ALIGN
    sets = [('ee_whole_body.md: track, A wheels only / B', 'track', d0, ['A', 'B'], None), ('ee_whole_body.md: track, C gentle wheels', 'track_soft', d0, ['C'], None)]
    dr, nr, _ = Q.together()
    sets += [(f'ee_parallel.md: {s}', f'followed_{s}', dr, nr, None) for s in ('ball', 'cylinder', 'ball_hand')]
    df, PF = FR.together()
    sets += [(f'ee_forward.md: {s}', f'forward_followed_{s}', df, list(FR.NAMES), PF) for s in ('ball', 'cylinder')]
    for label, f, d, names, plans in sets:
        X = torch.load(HERE / f'cache/{f}.pt', weights_only=False)
        o = out[label] = {n: {} for n in names}
        roll = FR.rolling(X, d)['rolls_on'] if plans else None
        for a, w in ((0, 'as before'), (1, 'corrected')):
            RP.ALIGN = a
            m, _ = measure(X, d, X['item'])
            for c, n in enumerate(names):
                z = slice(64 * c, 64 * (c + 1))
                o[n][w] = dict(success=int(m['success'][z].sum()), good_place=int(m['good_tcp'][z].sum()))
                if plans:
                    k = plans[n]['ok']
                    o[n][w] |= dict(success_and_rolls_on=int((m['success'] & roll)[z].sum()), of_the_found=dict(found=int(k.sum()), success=int(m['success'][z][k].sum()), good_place=int(m['good_tcp'][z][k].sum())))
        print(label, json.dumps(o), flush=True)
    RP.ALIGN = was
    return out


def main():
    from model import Robot
    from pose import angles, from_g
    d, P = FR.together()
    X = torch.load(HERE / 'cache/forward_followed_ball.pt', weights_only=False)
    m, c = measure(X, d, X['item'])
    i = 128 + P['BF']['ok'].nonzero()[:, 0]                                 # places in the corrected time
    r = Robot(DEV)
    bad = ~m['good_tcp'][i]
    N, L = len(i), X['base'].shape[1]
    b = d['beam'][i]
    W = b[:, None] + torch.arange(-30, 31)[None]
    k = lambda z: z[i].gather(1, W.clamp(0, L - 1).view(N, 61, *[1] * (z.dim() - 2)).expand(-1, -1, *z.shape[2:]))
    p, tcp, base, ref, arm, sl = k(c['p']), k(X['tcp']), k(X['base']), k(X['ref']), k(X['arm']), k(X['slides'])
    v = torch.nn.functional.normalize(k(torch.cat((c['p'][:, 1:, :2] - c['p'][:, :-1, :2], c['p'][:, -1:, :2] * 0), 1)), dim=-1)
    e = tcp - p[..., :3]
    al, side, up = (e[..., :2] * v).sum(-1), e[..., 1] * v[..., 0] - e[..., 0] * v[..., 1], e[..., 2]

    def attitude(y):
        y = y.reshape(-1, 10).to(DEV)
        return torch.stack(angles(from_g((r.stand(y[:, :3], y[:, 3:5].clamp(0, .252)) @ r.arm(y[:, 5:]))[:, :3, :3])), 1)[:, 1:].view(N, 61, 2).cpu() / D
    real = attitude(torch.cat((base, sl, arm), 2))                          # pitch, roll of the hand if the body stands on wheels and caster as the model says
    yaw = wrap(k(X['tcp_yaw'][..., None])[..., 0] - p[..., 3]) / D

    # lag: the hand (base) that was measured d ticks later fits the plan best
    def lag(z, q):
        full_z, full_q, out = z[i], q[i], []
        for s in range(-10, 21):
            g = lambda x, o: x.gather(1, (W + o).clamp(0, L - 1)[..., None].expand(-1, -1, x.shape[2]))
            out.append((g(full_z, s) - g(full_q, 0)).norm(dim=-1).mean(1))
        o = torch.stack(out, 1)
        return (o.argmin(1) - 10) * 10., o.amin(1) * 1000, o[:, 10] * 1000
    lh, lb = lag(X['tcp'], c['p'][..., :3]), lag(X['base'][..., :2], X['ref'][..., :2])
    lim = torch.tensor([R.SPEC['wheel']['limit']] * 2 + [R.SPEC['slide']['limit']] * 2 + [R.SPEC['shoulder']['limit']] * 2 + [2 * R.SPEC['elbow_motor']['limit']] * 2 + [R.SPEC['wrist']['limit']])
    ask = k(X['ask']) / lim
    da = (arm[:, 2:] - arm[:, :-2]).abs() / .02
    dl = torch.stack((da[..., 0] / 25, da[..., 1] / 25, da[..., 2] / 27.2, da[..., 3] / 27.2, da[..., 4] / 12.5), -1)
    h = ref[..., 2]
    eb = base - ref[..., :3]
    be_al, be_side = torch.cos(h) * eb[..., 0] + torch.sin(h) * eb[..., 1], -torch.sin(h) * eb[..., 0] + torch.cos(h) * eb[..., 1]
    before, after = slice(0, 30), slice(30, 61)
    hold = (d['hold'][i] - b).clamp(1, 30)
    mm = lambda z: 1000 * z
    worst = e.norm(dim=-1).argmax(1)
    at = lambda z: z[torch.arange(N), worst]
    S = {'largest error of the hand mm': mm(e.norm(dim=-1).amax(1)), 'moment of the largest error, s from the beam': (worst - 30) * .01, 'at that moment: along the travel mm': mm(at(al)), 'sideways mm': mm(at(side)), 'up mm': mm(at(up)),
         'share of the squared error along': at(al) ** 2 / at(e.norm(dim=-1)) ** 2, 'share sideways': at(side) ** 2 / at(e.norm(dim=-1)) ** 2, 'share up': at(up) ** 2 / at(e.norm(dim=-1)) ** 2,
         'mean error before the beam mm': mm(e[:, before].norm(dim=-1).mean(1)), 'mean error from the beam on mm': mm(e[:, after].norm(dim=-1).mean(1)), 'constant part (mean vector) mm': mm(e.mean(1).norm(dim=-1)), 'yaw deg': yaw.abs().amax(1), 'pitch deg': real[..., 0].abs().amax(1), 'roll deg': real[..., 1].abs().amax(1),
         'lag of the hand ms': lh[0], 'mean error of the hand mm': lh[2], '.. without the lag mm': lh[1], 'lag of the base ms': lb[0], 'mean error of the base mm': lb[2], '.. base without the lag mm': lb[1], 'base along mm': mm(be_al.abs().amax(1)), 'base sideways mm': mm(be_side.abs().amax(1)), 'base heading deg': (wrap(eb[..., 2]) / D).abs().amax(1), 'slides mm': mm((sl - ref[..., 3:5]).abs().amax((1, 2))),
         'joint speed, share of the limit': dl.amax((1, 2)), 'joints away from the plan (correction) rad': (arm - ref[..., 5:]).abs().amax((1, 2)), 'torque of the arm, share of the limit': ask[..., 4:].amax((1, 2)), 'torque of the slides, share': ask[..., 2:4].amax((1, 2)), 'torque of the wheels, share': ask[..., :2].amax((1, 2)), 'time at a limit of arm or slides, share': (ask[..., 2:] >= 1).any(-1).float().mean(1), 'time at a limit of the wheels, share': (ask[..., :2] >= 1).any(-1).float().mean(1),
         'speed of the hand m/s': k(X['tcp_v'])[..., :2].norm(dim=-1).mean(1), 'speed of the base m/s': k(X['v']).abs().mean(1), 'largest sideways acceleration of the base m/s2': (k(X['v']) * k(X['w'])).abs().amax(1), 'correction at its bound (0.8 rad)': ((arm - ref[..., 5:]).abs().amax((1, 2)) > .75).float()}
    q = lambda z: [round(float(x), 2) for x in z.float().quantile(torch.tensor([.1, .5, .9]))]
    first = torch.where((e.norm(dim=-1) > .015).any(1), (e.norm(dim=-1) > .015).float().argmax(1) - 30, 99)
    out = dict(note=__doc__, found=N, missed=int(bad.sum()), figures={n: dict(missed=q(z[bad]), kept=q(z[~bad])) for n, z in S.items()}, only_the_yaw_missed=int((bad & (m['tcp_grasp'][i] <= .015)).sum()), missed_already_before_the_beam=int((bad & (first < 0)).sum()), only_after_the_beam=int((bad & (first >= 0) & (first < 99)).sum()),
               one_by_one=[dict(item=int(i[a]) - 128, **{n: round(float(S[n][a]), 2) for n in ('largest error of the hand mm', 'moment of the largest error, s from the beam', 'at that moment: along the travel mm', 'sideways mm', 'up mm', 'yaw deg', 'lag of the hand ms', '.. without the lag mm', 'base along mm', 'base sideways mm', 'base heading deg', 'slides mm', 'joints away from the plan (correction) rad', 'time at a limit of arm or slides, share', 'time at a limit of the wheels, share', 'speed of the hand m/s')}) for a in bad.nonzero()[:, 0].tolist()])
    out['recount'] = recount()
    json.dump(out, open(HERE / 'results/miss.json', 'w'), indent=1)
    for n, z in out['figures'].items():
        print(f'{n:55s}', z['missed'], z['kept'])
    print({a: b for a, b in out.items() if a not in ('figures', 'one_by_one', 'note')})
    for z in out['one_by_one']:
        print(list(z.values()))


if __name__ == '__main__':
    main()
