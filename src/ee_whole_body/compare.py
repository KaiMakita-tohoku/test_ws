"""Two policies in the standard test (standard.py), start by start: which conditions, parts and sections made the difference; films and time series (rules: knowledge/tasks/ee_pitch.md, 7).

  python -m ee_whole_body.compare why NEW OLD       -> results/compare_<NEW>.json
  python -m ee_whole_body.compare pick NEW OLD      -> results/films_<NEW>.json: which motions are filmed (fixed rule, not the prettiest)
  python -m ee_whole_body.compare level RUN U       -> results/compare_G_<RUN>_<U>_level.json: diagnosis, the same motions without their pitch
  python -m ee_whole_body.compare film NEW ITEM ..  -> results/videos/bf_<NEW>_<ITEM>.mp4: the whole robot in the simulator (track.Hand, true pose of the body)
  python -m ee_whole_body.compare series NEW ITEM ..-> results/series/<NEW>_<ITEM>.csv, results/figures/series_<NEW>.png"""
import json
import math
import sys

import torch

from . import HERE
from . import forward as F
from . import plans as PL
from . import standard as S

DEV, D = 'cuda:0', math.pi / 180
ARM, BASE = ('shoulder', 'upper_arm', 'elbow', 'wrist', 'forearm'), ('base', 'lidar', 'slides')


def touching(name):
    """Best attempt of the search [128]: which part is in the board or its legs, by section of the motion."""
    import tables
    import whole as B
    from collision import PARTS
    d, _, can = S.motions(name)
    L, R = torch.load(HERE / f'cache/bf_{name}.pt', weights_only=False), tables.Reach()
    e = S.some(d, L['item'])
    M = B.Given('w', e['pref'], e['ticks'], e['hold'], e['beam'], e['scene'])
    T, h = M.boxes(True)
    out = {}
    for m, i in enumerate(L['item'].tolist()):
        k = int(M.live[m].sum())
        y = L['x'][m, :k].to(DEV)
        s = y[:, 3:5].clamp(0, .252)
        q, _ = R.S.box_distance(R.r.stand(y[:, :3], s), y[:, 5:], s, (T[m:m + 1].expand(k, -1, -1, -1), h[m:m + 1].expand(k, -1, -1)), each=True)
        t, b, g = torch.arange(k, device=DEV) * .1, float(e['beam'][m]) * .01, float(e['hold'][m]) * .01
        for w, o in (('approach', t < b - .3), ('grasp', (t >= b - .3) & (t <= g + .3)), ('leaving', t > g + .3)):
            for j, p in enumerate(PARTS):
                out.setdefault((w, p), torch.zeros(128, dtype=torch.bool))[i] = bool((q[o, j] < 0).any())
    any_ = lambda w, l: torch.stack([out[w, p] for p in l if (w, p) in out]).any(0)
    secs = ('approach', 'grasp', 'leaving')
    return {f'{w}: {n}': any_(w, l) for w in secs for n, l in (('upper arm, elbow, forearm', ARM), ('base, slides', BASE), ('gripper', ('gripper', 'camera')))} | {f'any section: {p}': torch.stack([out[w, p] for w in secs]).any(0) for p in PARTS}


def why(new, old):
    import evaluator5 as V
    ci = lambda v: [round(100 * x, 1) for x in V.ci(v.float())]
    R, T, L = {}, {}, {}
    for n in (new, old):
        R[n], T[n], L[n] = S.rows(n), touching(n), torch.load(HERE / f'cache/bf_{n}.pt', weights_only=False)
    a, b = R[new], R[old]
    full = lambda n: {k: torch.zeros(128, dtype=torch.bool).index_copy_(0, L[n]['item'], L[n]['kinds'][:, j]) for j, k in enumerate(F.KINDS[:14])}
    ka, kb = full(new), full(old)
    can = a['no_stop'] & b['no_stop']
    gain, lost = a['main'] & ~b['main'], b['main'] & ~a['main']
    med = lambda v, w: round(float(v[w & torch.isfinite(v)].median()), 3) if bool((w & torch.isfinite(v)).any()) else None
    num = ('v_hold', 'slowest', 'seconds', 'jerk', 'jerk_yaw', 'jerk_pitch', 'rear', 'deep', 'pitch_grasp', 'pitch_before', 'pitch_behind', 'base_mean')
    groups = dict(gained=gain, lost=lost, kept=a['main'] & b['main'], neither=~a['main'] & ~b['main'])
    out = dict(note=__doc__, pairs={k: int(v.sum()) for k, v in groups.items()}, gained_starts=gain.nonzero()[:, 0].tolist(), lost_starts=lost.nonzero()[:, 0].tolist(),
               gained_and_lost_by_the_grasp_alone=[int((gain & ~b['no_stop']).sum()), int((lost & ~a['no_stop']).sum())],
               conditions_kept_new_old_difference={k: [round(100 * float(ka[k].float().mean()), 1), round(100 * float(kb[k].float().mean()), 1), ci(ka[k].float() - kb[k].float())] for k in ka},
               touching_new_old_difference={k: [round(100 * float(T[new][k].float().mean()), 1), round(100 * float(T[old][k].float().mean()), 1), ci(T[new][k].float() - T[old][k].float())] for k in T[new]},
               broken_by_the_other_policy=dict(gained_what_the_old_one_broke={k: int((~kb[k] & gain).sum()) for k in kb}, lost_what_the_new_one_breaks={k: int((~ka[k] & lost).sum()) for k in ka}),
               touching_of_the_other_policy=dict(gained_where_the_old_one_touched={k: int((T[old][k] & gain).sum()) for k in T[old]}, lost_where_the_new_one_touches={k: int((T[new][k] & lost).sum()) for k in T[new]}),
               medians={g: {k: [med(a[k], w), med(b[k], w)] for k in num if k in a and k in b} for g, w in groups.items()},
               across_the_board=dict(new=int(a['across'].sum()), old=int(b['across'].sum()), gained_went_across_before_and_around_now=int((gain & b['across'] & ~a['across']).sum()), gained_around_before_and_across_now=int((gain & ~b['across'] & a['across']).sum()), lost_around_before_and_across_now=int((lost & ~b['across'] & a['across']).sum()), lost_across_before_and_around_now=int((lost & b['across'] & ~a['across']).sum())),
               by_the_pitch=[dict(largest_pitch=f'{lo} .. {hi} deg', motions=int(w.sum()), main=int((a['main'] & w).sum()), main_of_the_old_policy_there=int((b['main'] & w).sum())) for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 31)) for w in [(torch.maximum(a['pitch_before'], a['pitch_behind']) >= lo) & (torch.maximum(a['pitch_before'], a['pitch_behind']) < hi) & a['fine']]],
               state=dict(median_of_the_largest_pitch=med(torch.maximum(a['pitch_before'], a['pitch_behind']), a['fine']), main_difference=ci(a['main'].float() - b['main'].float())))
    s = out['state']
    s['reading'] = 'level' if s['median_of_the_largest_pitch'] < 5 else 'used' if s['main_difference'][0] > s['main_difference'][1] else 'changes without evidence of a gain'
    json.dump(out, open(HERE / f'results/compare_{new}.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'note'}, indent=0))


def pick(new, old):
    """Smallest number in each group; `typical`: of those that pass the main test the one whose time is nearest to the median. Pitch counts as used from 5 deg on."""
    a, b = S.rows(new), S.rows(old)
    big = torch.maximum(a['pitch_before'], a['pitch_behind'])
    first = lambda w: int(w.nonzero()[0, 0]) if bool(w.any()) else None
    m = a['main']
    t = torch.where(m, (a['seconds'] - a['seconds'][m].median()).abs(), 99.)
    can = a['grasp'] & a['fine']
    out = dict(note=pick.__doc__, improved=first(m & ~b['main'] & (big >= 5)), typical=int(t.argmin()) if bool(m.any()) else None, pitch_but_not_found=first(can & ~a['whole'] & (big >= 5)), behind_around=first(m & (a['side'] == 2) & ~a['across'] & a['success'].bool()) if 'success' in a else None)
    if out['behind_around'] is None:
        out['behind_around'] = first(m & (a['side'] == 2) & ~a['across'])
    out['what'] = {k: dict(side=S.SIDES[int(a['side'][v])], found=bool(a['whole'][v]), found_with_the_old=bool(b['whole'][v]), simulator_success=bool(a['success'][v]), pitch_before=round(float(a['pitch_before'][v]), 1), pitch_grasp=round(float(a['pitch_grasp'][v]), 1), pitch_behind=round(float(a['pitch_behind'][v]), 1)) for k, v in out.items() if isinstance(v, int)}
    json.dump(out, open(HERE / f'results/films_{new}.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


def film(new, *items):
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    from . import track
    items = [int(i) for i in items]
    d, own, L = S.tracked(new)
    at = [L['item'].tolist().index(i) for i in items]
    s, font = d['scene'], ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 20)

    def camera(W, st, l, n, end):
        eye, o = W.scene['eye'], s['obj'][at].to(DEV)[:, :2]
        if not hasattr(W, 'look'):
            mid = (d['x'][at].to(DEV)[:, 0, :2] + o) / 2
            v = torch.nn.functional.normalize(mid - o + 1e-3, dim=1)
            W.look = torch.stack((-v[:, 1], v[:, 0]), 1)
        b = st['base'][:, :2]
        c, dist = (b + o) / 2, (b - o).norm(dim=1, keepdim=True).clamp(1.5, 4.) * .9 + 2.2
        eye.set_world_poses_from_view(torch.cat((c + W.look * dist, .75 * dist), 1) + W.org, torch.cat((c, torch.full_like(c[:, :1], .5)), 1) + W.org)
        W.sim.render()
        eye.update(0., force_recompute=True)
        x = eye.data.output['rgb']
        x = x.torch if hasattr(x, 'torch') else x
        th = S.pitch_of_axis(l['axis'], l['tcp_yaw'])[0]
        plan = [float(d['pref'][a, min(n + 1, int(d['ticks'][a]) - 1), 4]) / D for a in at]
        return x[..., :3].cpu().numpy().copy(), [f"t {n * .01:5.2f} s   base {float(l['v'][i]):+5.2f} m/s   gripper {float(l['tcp_v'][i, :2].norm()):4.2f} m/s   pitch {float(th[i]):+5.1f} (planned {plan[i]:+5.1f}) deg" for i in range(len(at))], (n * .01 <= end + .3).tolist()
    _, shots = track.run(at, camera, data=d, hand=True)
    (HERE / 'results/videos').mkdir(parents=True, exist_ok=True)
    for i, a in enumerate(items):
        found = 'whole-body motion found' if bool(L['ok'][at[i]]) else 'NOT found, best attempt'
        with imageio.get_writer(HERE / f'results/videos/bf_{new}_{a}.mp4', fps=25, macro_block_size=4, quality=7) as w:
            for rgb, text, go in shots:
                if go[i]:
                    im = Image.fromarray(rgb[i].astype(np.uint8))
                    g = ImageDraw.Draw(im)
                    g.rectangle((0, 0, 960, 56), fill=(20, 20, 20))
                    g.text((8, 4), f'WHOLE ROBOT, PHYSICS (wheels, motors, contact) | {new} {a} | {found}', font=font, fill=(240, 240, 240)), g.text((8, 30), text[i], font=font, fill=(240, 240, 240))
                    w.append_data(np.asarray(im))
        print('FILMED', a, flush=True)
    track.finish()


def series(new, *items):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d, own, L = S.tracked(new)
    X = torch.load(HERE / f'cache/bf_track_{new}.pt', weights_only=False)
    A, _, on = S.attitudes(new)
    (HERE / 'results/series').mkdir(exist_ok=True)
    items = [int(i) for i in items]
    fig, ax = plt.subplots(5, len(items), figsize=(4.6 * len(items), 12), squeeze=False, sharex='col')
    for c, a in enumerate(items):
        i = L['item'].tolist().index(a)
        n = int(on[i].sum())
        k = (torch.arange(1, n + 1)).minimum(d['ticks'][i] - 1)
        p, top = d['pref'][i][k], float(d['scene']['top'][i])
        v = torch.nn.functional.pad((p[1:, :3] - p[:-1, :3]).norm(dim=1) / .01, (1, 0))
        v[0] = v[1]
        un = lambda y: y + 2 * math.pi * torch.round((p[:, 3] - y) / (2 * math.pi))
        col = dict(t=torch.arange(1, n + 1) * .01, height_planned=p[:, 2] - top, height_real=X['tcp'][i, :n, 2] - top, yaw_planned=p[:, 3] / D, yaw_real=un(X['tcp_yaw'][i, :n]) / D, pitch_planned=A['plan'][i, :n], pitch_search=A['search'][i, :n], pitch_real=A['real'][i, :n], roll_real=A['real_roll'][i, :n], speed_planned=v, speed_real=X['tcp_v'][i, :n].norm(dim=-1), base_speed=X['v'][i, :n])
        with open(HERE / f'results/series/{new}_{a}.csv', 'w') as f:
            f.write(','.join(col) + '\n')
            f.writelines(','.join(f'{float(z[j]):.4f}' for z in col.values()) + '\n' for j in range(0, n, 2))
        b, h, t = float(d['beam'][i]) * .01, float(d['hold'][i]) * .01, col['t']
        for r, (lab, l) in enumerate((('Height above the board [m]', ('height_planned', 'height_real')), ('Yaw [deg]', ('yaw_planned', 'yaw_real')), ('Pitch [deg]', ('pitch_planned', 'pitch_search', 'pitch_real')), ('Speed of the gripper [m/s]', ('speed_planned', 'speed_real')), ('Speed of the base [m/s]', ('base_speed',)))):
            z = ax[r, c]
            z.axvspan(b, h, color='#1baf7a', alpha=.15, lw=0)
            for q in l:
                kind = q.split('_')[-1]
                z.plot(t, col[q], lw=1.8, color=dict(planned='#2a78d6', search='#6b7280', real='#eb6834', speed='#eb6834')[kind], ls='--' if kind == 'search' else '-', label=dict(planned='planned', search='whole-body search', real='simulator', speed='simulator')[kind])
            z.spines[['top', 'right']].set_visible(False), z.grid(alpha=.25)
            z.set_ylabel(lab) if c == 0 else None
            z.set_title(f'{new.replace("G_", "")} start {a}') if r == 0 else None
            z.set_xlabel('time [s]') if r == 4 else None
            if r == 4:
                z.axhline(.1, color='#6b7280', lw=1, ls=':')
            if r == 2 and c == 0:
                z.legend(frameon=False, fontsize=9)
    fig.suptitle('Whole robot in the simulator; green: beam to hold', y=.995)
    fig.tight_layout(), fig.savefig(HERE / f'results/figures/series_{new}.png', dpi=110)
    print('SERIES', items)


def level(run, u):
    """Diagnosis after the result: the same numbers of the same motions read without the pitch (PITCH = 0), searched again: what does the pitch alone do to the whole body? -> cache/bf_G_<run>_<u>_level.pt, results/compare_G_<run>_<u>_level.json"""
    from . import OLD
    from ee_geometry_rl import config as K
    from ee_geometry_rl import trajectory as T
    import train5 as T5
    name = f'G_{run}_{u}'
    c = torch.load(OLD / f'cache/cand_{name}.pt', map_location=DEV, weights_only=False)
    K.restore(c, run)
    K.PITCH = 0
    s = T5.ready(torch.load(OLD / 'cache/starts_T.pt', weights_only=False))
    q = T.plans(s, c['kind'], c['action'])
    d, own, can = S.motions(name)
    L = torch.load(HERE / f'cache/bf_{name}.pt', weights_only=False)
    i = L['item']
    n = q['ticks'].cpu()[i].long()
    k = torch.arange(int(n.max()))[None].expand(len(i), -1).minimum(n[:, None] - 1)[..., None].expand(-1, -1, 5)
    e = S.some({k_: d[k_] for k_ in ('beam', 'hold', 'scene')}, i) | dict(pref=q['R'][0].cpu()[i].gather(1, k), ticks=n)
    f = HERE / f'cache/bf_{name}_level.pt'
    if not f.exists():
        torch.save(F.solve_set(e, False, old=None, pitch='cone', log=name + ' level') | dict(item=i), f)
    Z = torch.load(f, weights_only=False)
    import evaluator5 as V
    y, x, g = Z['ok'], L['ok'], own['no_stop'][i]
    p0 = d['pref'][i][..., :3]
    m = min(p0.shape[1], e['pref'].shape[1])
    out = dict(note=level.__doc__, searched=len(i), found_with_its_pitch=int(x.sum()), found_level=int(y.sum()), both=int((x & y).sum()), only_with_pitch=int((x & ~y).sum()), only_level=int((~x & y).sum()), main_with_pitch=int((x & g).sum()), main_level=int((y & g).sum()), difference_pitch_minus_level_per_cent=[round(100 * v, 1) for v in V.ci(x.float() - y.float())],
               largest_change_of_the_path_mm=round(1000 * float((p0[:, :m] - e['pref'][:, :m, :3]).norm(dim=-1).amax(1).median()), 1), conditions_kept={k_: [int(a), int(b)] for k_, a, b in zip(F.KINDS, L['kinds'].sum(0), Z['kinds'].sum(0))})
    json.dump(out, open(HERE / f'results/compare_{name}_level.json', 'w'), indent=1)
    print(json.dumps(out, indent=0))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
