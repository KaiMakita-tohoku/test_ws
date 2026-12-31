"""The whole robot for a trained variant: the standard test B-F of ee_whole_body/standard.py (the same 128 starts, search and conditions as g2) and a report of its own.

  python -m ee_field_rl.whole search NAME [FEW]   -> ee_whole_body/cache/bf_<NAME>.pt
  python -m ee_field_rl.whole follow NAME         -> ee_whole_body/cache/bf_track_<NAME>.pt; its gripper closes with 0.40 m/s (as trained; a position drive there, not the crank)
  python -m ee_field_rl.whole report A B [C ..]   -> results/whole_<A>.json: every set, and B - A start by start. Sets of other gripers (g2) are for orientation only
NAME: G_<run>_<variant>_<u> as written by evaluate.py"""
import json
import sys

import torch

from . import config as F
from .check import r3
from .check_report import quant

from ee_whole_body import forward as W
from ee_whole_body import standard as ST

D, SIDES = W.D, ST.SIDES


def search(name, few=None):
    d, _, can = ST.motions(name)
    i = can.nonzero()[:, 0][:few and int(few)]
    torch.save(W.solve_set({k: v for k, v in ST.some(d, i).items() if k in ('pref', 'ticks', 'beam', 'hold', 'scene')}, False, old=None, pitch='cone', log=name) | dict(item=i), ST.HERE / f'cache/bf_{name}.pt')


def follow(name):
    import far_config
    far_config.LEVELS['L4'] = dict(far_config.LEVELS['L4'], close_speed=.40)
    ST.follow(name)


def rows(name):
    """Everything per start [128]; what could not be searched has failed."""
    import candidates as C
    import train5 as T5
    from ee_grasp_field.explore.space import lowest
    r = ST.rows(name)
    c = torch.load(ST.OLD / f'cache/cand_{name}.pt', map_location='cpu', weights_only=False)
    e, _, L = ST.tracked(name)
    item, sc, a = L['item'], c['scene'], c['action'].clamp(-1, 1)
    full = lambda v, fill=float('nan'): torch.full((128, *v.shape[1:]), fill).index_copy_(0, item, v.float())
    k = torch.arange(128)
    m = c['motion']['pref']
    five = lambda x: torch.nn.functional.pad(x, (0, 5 - x.shape[-1]))
    i = ((c['t_grasp'] * 100).round().long() - 1).clamp(0, m.shape[1] - 1)
    g, v = five(m)[k, i], c['motion']['vref'][k, i]
    al = torch.remainder(torch.atan2(v[:, 1], v[:, 0]) - g[:, 3] + torch.pi, 2 * torch.pi) - torch.pi
    way = torch.atan2(v[:, 1], v[:, 0])
    side = -(g[:, 0] - sc['obj'][:, 0]) * torch.sin(way) + (g[:, 1] - sc['obj'][:, 1]) * torch.cos(way)
    r |= dict(pitch_deg=g[:, 4] / D, alpha_deg=al.abs() / D, aim_mm=1000 * side, correction_mm=1000 * (side - .042 * torch.sin(al)), speed_planned=v[:, :2].norm(dim=-1), lowest_mm=1000 * (g[:, 2] - lowest(g[:, 4]) - sc['top']), diameter_mm=1000 * sc['d'], turn_deg=r['turn'] if 'turn' in r else torch.load(ST.OLD / f'cache/phys_{name}.pt', map_location='cpu', weights_only=False)['judged']['turn'].float())
    # base forwards: the search asked for 0.1 m/s. 0.05: also those that miss nothing but this; 0.2, 0.3: those found that happen to keep it (not searched for)
    for q in F.EVALUATION['forward']:
        w = (L['ok'] if q >= .1 else L['ok'] | (L['ok_but_forward'] & (L['slowest'] >= q))) & (L['slowest'] >= q)
        r[f'whole_{q}'] = torch.zeros(128, dtype=torch.bool).index_copy_(0, item, w)
        r[f'main_{q}'] = r['no_stop'] & r[f'whole_{q}']
    r |= dict(room_to_the_board_mm=1000 * full(L['table']), room_to_itself_mm=1000 * full(L['itself']), off_place_mm=1000 * full(L['position']), off_yaw_deg=full(L['yaw']) / (D if float(L['yaw'].max()) < 1.6 else 1.), off_tilt_deg=full(L['tilt']) / (D if float(L['tilt'].max()) < 1.6 else 1.))
    f = ST.HERE / f'cache/bf_track_{name}.pt'
    if f.exists():
        X = torch.load(f, weights_only=False)
        t = torch.arange(1, X['base'].shape[1] + 1)[None]
        near = (t >= e['beam'][:, None] - 10) & (t <= e['hold'][:, None] + 10)
        p, _ = ST.pitch_of_axis(X['axis'], X['tcp_yaw'])
        low = X['tcp'][..., 2] - lowest(p * D) - e['scene']['top'][:, None]
        r['lowest_real_mm'] = full(1000 * torch.where(near, low, 9.).amin(1))
        plan = five(e['pref'])
        plan = plan.gather(1, t.expand(len(item), -1).minimum(e['ticks'][:, None] - 1)[..., None].expand(-1, -1, 5))
        low0 = plan[..., 2] - lowest(plan[..., 4]) - e['scene']['top'][:, None]
        r['lowest_lost_mm'] = full(1000 * torch.where(near, low0 - low, -9.).amax(1))
        r['base_forwards_all_the_way'] = r['rolls_on']
        for q in F.EVALUATION['forward']:
            r[f'base_real_{q}'] = (r['sim_slowest'] >= q) & r['whole']
    return r


NUMBERS = ('pitch_deg', 'alpha_deg', 'aim_mm', 'correction_mm', 'speed_planned', 'lowest_mm', 'diameter_mm', 'v_hold', 'slowest', 'turn_deg', 'jerk', 'jerk_yaw', 'jerk_pitch', 'seconds', 'rear', 'deep')
WHOLE = ('base_mean', 'base_slowest', 'sim_slowest', 'room_to_the_board_mm', 'room_to_itself_mm', 'off_place_mm', 'off_yaw_deg', 'off_tilt_deg', 'tcp_grasp', 'lowest_real_mm', 'lowest_lost_mm', 'pitch_real_minus_plan_grasp', 'pitch_search_minus_plan_grasp')


def report(*names):
    import evaluator5 as V
    ci = lambda v: [round(100 * x, 1) for x in V.ci(v.float())]
    q3 = lambda v: quant(v[torch.isfinite(v)], (.1, .5, .9), 2) if bool(torch.isfinite(v).any()) else None
    R = {n: rows(n) for n in names}
    share = [k for k in ('fine', 'grasp', 'no_stop', 'whole', 'main', 'around_main', 'success', 'rolls_on', 'end') + tuple(f'main_{q}' for q in F.EVALUATION['forward']) + tuple(f'base_real_{q}' for q in F.EVALUATION['forward']) if all(k in r for r in R.values())]
    out = dict(note=__doc__, sets={}, minus={})
    for n, r in R.items():
        f, w = r['fine'].bool(), r['main'].bool()
        o = out['sets'][n] = dict(share={k: ci(r[k]) for k in share}, by_side={s: {k: ci(r[k][r['side'] == j]) for k in ('grasp', 'no_stop', 'main', 'around_main')} for j, s in enumerate(SIDES)}, numbers={k: q3(r[k][f]) for k in NUMBERS if k in r}, whole_of_the_found={k: q3(r[k][r['whole'].bool()]) for k in WHOLE if k in r}, conditions_kept={k: int(v) for k, v in zip(W.KINDS, r['conditions'].sum(0))},
                                  whole_body_found_against_not={k: dict(found=q3(r[k][f & w]), not_found=q3(r[k][f & r['no_stop'].bool() & ~w])) for k in NUMBERS[:9]})
        if 'lowest_real_mm' in r:                                            # does the small room under the gripper hurt with the whole robot?
            h, t = r['whole'].bool(), {}
            for a, b in ((0, 6), (6, 11), (11, 99)):
                m = h & (r['lowest_mm'] >= a) & (r['lowest_mm'] < b)
                t[f'{a} .. {b} mm planned'] = dict(motions=int(m.sum()), would_touch_the_board=int((r['lowest_real_mm'][m] < 0).sum()), real=q3(r['lowest_real_mm'][m]), followed=int(r['success'][m].sum()))
            o['room_under_the_gripper'] = t
    a = R[names[0]]
    for n in names[1:]:
        out['minus'][f'{n} - {names[0]}'] = {k: ci(R[n][k].float() - a[k].float()) for k in share}
    json.dump(out, open(F.RESULTS / f'whole_{names[0]}.json', 'w'), indent=1)
    from .check_report import show
    show({k: v for k, v in out.items() if k != 'note'})


if __name__ == '__main__':
    dict(search=search, follow=follow, report=report)[sys.argv[1]](*sys.argv[2:])
