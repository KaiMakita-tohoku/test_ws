"""What became of the 64 (rules: knowledge/tasks/ee_whole_body.md, 2)."""
import json
import math

import torch

from . import HERE
from . import plans as P
from . import robot as R

DEV, SIDES = R.DEV, P.SIDES
ALIGN = 1                                                                    # the search and the tracking read sample n of the path as the time n * 0.01 s; record n of the simulator is the state at (n + 1) * 0.01 s and belongs to sample n + 1. Until 2026-12-31 it was compared with sample n (ALIGN = 0): the hand seemed 10 ms (7 mm at 0.7 m/s) ahead. track.json, resolve.json and the first forward.json were made that way; counts with both: miss.json
wrap = lambda a: torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def distances(X, scene, end):
    """Smallest distance to the table by part and to itself, every 0.1 s, from the states of the simulator with the CAD points."""
    import tables
    from collision import PARTS, table
    S = tables.Reach().S
    T, h = table(scene['centre'], scene['tyaw'], 2 * scene['half'], scene['top'], legs=True)
    T[:, 0, 2, 3], h[:, 0, 2] = scene['top'] - scene['thick'] / 2, scene['thick'] / 2
    out, own = [], []
    for n in range(0, X['base'].shape[1], 10):
        q, s = X['arm'][:, n].to(DEV), X['slides'][:, n].to(DEV).clamp(0, .252)
        W = S.r.stand(X['base'][:, n].to(DEV), s)
        d, _ = S.box_distance(W, q, s, (T, h), each=True)
        live = (n * .01 <= end)[:, None]
        out.append(torch.where(live, d, 9.)), own.append(torch.where(live[:, 0], S.self_distance(q, s), 9.))
    return torch.stack(out).amin(0), torch.stack(own).amin(0), list(PARTS)


def measure(X, d, i):
    """Per run [N]."""
    N, L = X['base'].shape[:2]
    end, scene = (d['last'][i].float() * P.H), {k: v[i].to(DEV) for k, v in d['scene'].items()}
    t = torch.arange(1, L + 1)[None] * .01
    on = t <= end[:, None]
    pref = d['pref'][i]
    k = (torch.arange(L) + ALIGN)[None].expand(N, L).minimum((d['ticks'][i] - 1)[:, None])
    p = pref.gather(1, k[..., None].expand(-1, -1, 5))
    e = (X['tcp'] - p[..., :3]).norm(dim=-1)
    ey = torch.rad2deg(wrap(X['tcp_yaw'] - p[..., 3]).abs())
    eb = (X['base'][..., :2] - X['ref'][..., :2]).norm(dim=-1)
    eh = torch.rad2deg(wrap(X['base'][..., 2] - X['ref'][..., 2]).abs())
    ea = (X['arm'] - X['ref'][..., 5:]).abs().amax(-1)
    es = (X['slides'] - X['ref'][..., 3:5]).abs().amax(-1)
    g = d['beam'][i][:, None]
    near = (torch.arange(L)[None] >= g - 30) & (torch.arange(L)[None] <= g + 30)
    wide = (torch.arange(L)[None] >= g - 50) & (torch.arange(L)[None] <= g + 80) & on
    top = lambda z, m: torch.where(m, z, 0.).amax(1)
    low = lambda z, m: torch.where(m, z, 9.).amin(1)
    fell = low(X['up'], on) < .8
    first_fall = torch.where((X['up'] < .8).any(1), (X['up'] < .8).float().argmax(1) * .01, 99.)
    gap = (X['obj'] - X['tcp']).norm(dim=-1)
    held_t = torch.where((X['state'] == 2).any(1), (X['state'] == 2).float().argmax(1), L)
    last = (end * 100).long().clamp_max(L - 1)
    r = torch.arange(N)
    after = (torch.arange(L)[None] >= held_t[:, None] + 10) & on
    high = X['obj'][..., 2] - d['scene']['top'][i][:, None]
    grasped = (held_t < last) & (top(gap, after) < .06) & after.any(1) & (high[r, last] > .02)
    lim = torch.tensor([R.SPEC['wheel']['limit']] * 2 + [R.SPEC['slide']['limit']] * 2 + [R.SPEC['shoulder']['limit']] * 2 + [2 * R.SPEC['elbow_motor']['limit']] * 2 + [R.SPEC['wrist']['limit']])
    sat = ((X['ask'] >= lim) & on[..., None]).float().sum(1) / on.sum(1)[:, None]
    slip = (X['wheels'].mean(-1) - X['v']).abs()
    d_t, d_s, names = distances(X, scene, end.to(DEV))
    m = dict(upright=~fell, first_fall=first_fall, tcp_grasp=top(e, near), yaw_grasp=top(ey, near), tcp_mean=(e * on).sum(1) / on.sum(1), tcp_largest=top(e, on), yaw_largest=top(ey, on), base_largest=top(eb, on), base_grasp=top(eb, near), heading_largest=top(eh, on), arm_largest=top(ea, on), arm_grasp=top(ea, near), slide_largest=top(es, on), tilt=top(X['tilt'], near), grasped=grasped, base_slowest=low(X['v'].abs(), wide), ee_slowest=low(X['tcp_v'][..., :2].norm(dim=-1), wide), slip=top(slip, on), slip_share=((slip > .1) & on).float().sum(1) / on.sum(1), table=d_t.amin(1).cpu(), itself=d_s.cpu(),
             beam_seen=X['ir'].any(1), closed=(X['state'] == 2).any(1), sideways=top((X['v'] * X['w']).abs(), on), speed=top(X['v'].abs(), on))
    m['saturated'] = sat
    m['touches_part'] = d_t.cpu()
    m['good_tcp'] = (m['tcp_grasp'] <= .015) & (m['yaw_grasp'] <= 5)
    m['no_stop'] = (m['base_slowest'] >= .1) & (m['ee_slowest'] >= .2)
    m['success'] = m['upright'] & m['good_tcp'] & m['grasped'] & m['no_stop']
    return m, dict(e=e, ey=ey, eb=eb, on=on, names=names, p=p, near=near)


def report():
    X, d = torch.load(HERE / 'cache/track.pt', weights_only=False), torch.load(HERE / 'cache/chosen.pt', weights_only=False)
    C = torch.zeros(len(X['item']), dtype=torch.bool)
    if (HERE / 'cache/track_soft.pt').exists():
        Y = torch.load(HERE / 'cache/track_soft.pt', weights_only=False)
        X, C = {k: torch.cat((X[k], Y[k])) for k in X}, torch.cat((C, torch.ones(len(Y['item']), dtype=torch.bool)))
    dh = wrap(X['base'][:, 1:, 2] - X['base'][:, :-1, 2]) / .01                 # turning from the heading (`w` of the first run was overwritten)
    X['w'] = torch.nn.functional.avg_pool1d(torch.cat((dh[:, :1], dh), 1)[:, None], 5, 1, 2)[:, 0]
    i, B, side = X['item'], X['B'] & ~C, d['side'][X['item']]
    m, c = measure(X, d, i)
    dyn = json.load(open(HERE / 'results/load.json'))
    # planned: does the ground still carry it (0.1 s mean), for each of the 64
    from model import Robot
    T = d['last'].float().to(DEV) * P.H
    t = (torch.arange(5, 1600, 2, device=DEV) * .01)[None].expand(64, -1)
    on = t < T[:, None] - .05
    _, mg, _, _ = P.carried(Robot(DEV), d['x'].to(DEV), d['last'].to(DEV), torch.minimum(t, T[:, None] - .05))
    out_of = (torch.where(on, torch.nn.functional.avg_pool1d(mg[:, None], 5, 1, 2)[:, 0], 9.).amin(1) < 0).cpu()[i]
    g2 = torch.tensor([r[0] == 'G_g2_25' and r[3] == 2 for r in d['rows']])[i]
    q = lambda z: [round(float(v), 4) for v in z.float().quantile(torch.tensor([.5, .9, 1.]))] if len(z) else None
    names = ('left wheel', 'right wheel', 'left slide', 'right slide', *R.ARM)
    out = dict(note='64 motions the kinematic search had already solved: tracking of solved motions, NOT a success rate over all starts', way={})
    for w, k in (('A wheels only', ~B & ~C), ('B with correction of the base', B), ('C gentle wheels, torque known beforehand (diagnosis)', C)):
        if not k.any():
            continue
        o = out['way'][w] = {}
        for a, z in dict(all=k, **{s: k & (side == j) for j, s in enumerate(SIDES)}, **{'g2 from behind': k & g2, 'ground carries it in the plan': k & ~out_of, 'plan leaves the supports over 0.1 s': k & out_of}).items():
            o[a] = dict(motions=int(z.sum()), **{h: int(m[h][z].sum()) for h in ('success', 'upright', 'good_tcp', 'grasped', 'no_stop')}, beam_seen=int(m['beam_seen'][z].sum()), touches_table=int((m['table'][z] < 0).sum()), touches_itself=int((m['itself'][z] < 0).sum()))
        u = k & m['upright']
        o['upright ones, 50 / 90 / 100 %'] = {h: q(m[h][u]) for h in ('tcp_grasp', 'yaw_grasp', 'tcp_mean', 'tcp_largest', 'base_grasp', 'base_largest', 'heading_largest', 'arm_grasp', 'arm_largest', 'slide_largest', 'tilt', 'base_slowest', 'ee_slowest', 'slip', 'slip_share', 'speed', 'sideways')}
        o['share of the time at the torque limit, mean over all'] = {n: round(float(m['saturated'][k][:, j].mean()), 4) for j, n in enumerate(names)}
        o['motions that reach a torque limit'] = {n: int((m['saturated'][k][:, j] > 0).sum()) for j, n in enumerate(names)}
        why = {}
        for r in k.nonzero()[:, 0].tolist():
            if not m['success'][r]:
                why.setdefault('fell' if not m['upright'][r] else 'place at the grasp: base off by more than 1 cm' if not m['good_tcp'][r] and m['base_grasp'][r] > .01 else 'place at the grasp: arm or slides' if not m['good_tcp'][r] else 'not grasped or lost' if not m['grasped'][r] else 'stopped', []).append(int(i[r]))
        o['first reason of the failures'] = {a: dict(motions=len(v), items=v) for a, v in why.items()}
    out['passed'] = out['way']['B with correction of the base']['all']['success'] >= 45
    if C.any():
        out['C, one by one'] = [dict(item=int(i[r]), side=SIDES[int(side[r])], success=bool(m['success'][r]), upright=bool(m['upright'][r]), tcp_grasp_mm=round(1000 * float(m['tcp_grasp'][r]), 1), base_grasp_mm=round(1000 * float(m['base_grasp'][r]), 1), grasped=bool(m['grasped'][r]), plan_leaves_supports=bool(out_of[r])) for r in C.nonzero()[:, 0].tolist()]
    out['table'] = [dict(item=int(i[r]), set=d['rows'][int(i[r])][0], lane=d['rows'][int(i[r])][1], side=SIDES[int(side[r])], success=bool(m['success'][r]), upright=bool(m['upright'][r]), tcp_grasp_mm=round(1000 * float(m['tcp_grasp'][r]), 1), base_grasp_mm=round(1000 * float(m['base_grasp'][r]), 1), grasped=bool(m['grasped'][r]), plan_leaves_supports=bool(out_of[r])) for r in B.nonzero()[:, 0].tolist()]
    json.dump(out, open(HERE / 'results/track.json', 'w'), indent=1)
    for w, o in out['way'].items():
        print('==', w)
        for a, b in o.items():
            print('  ', a, json.dumps(b))
    print('PASSED', out['passed'])
    torch.save(m, HERE / 'cache/measured.pt')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    (HERE / 'results/figures').mkdir(exist_ok=True)
    fig, ax = plt.subplots(2, 3, figsize=(17, 8.6))
    rel = torch.arange(-400, 401)
    for col, lab, k in (('#6b7280', 'A wheels only', ~B & ~C), ('#2a78d6', 'B with correction', B), ('#1baf7a', 'C gentle wheels', C)):
        if not k.any():
            continue
        r = (k & m['upright']).nonzero()[:, 0]
        at = d['beam'][i[r]][:, None] + rel[None]
        ok = (at >= 0) & (at < c['e'].shape[1]) & c['on'][r].gather(1, at.clamp(0, c['e'].shape[1] - 1))
        for z, y, f in ((ax[0, 0], c['e'], 1000.), (ax[0, 1], c['eb'], 1000.), (ax[0, 2], c['ey'], 1.), (ax[1, 0], X['v'].abs(), 1.), (ax[1, 1], X['tcp_v'][..., :2].norm(dim=-1), 1.)):
            v = torch.where(ok, f * y[r].gather(1, at.clamp(0, y.shape[1] - 1)), torch.nan)
            s = ok.sum(0) >= .3 * len(r)
            a = [torch.where(s, v.nanquantile(p, 0), torch.nan) for p in (.25, .5, .75)]
            z.plot(rel * .01, a[1], color=col, lw=2, label=f'{lab} ({len(r)} upright)'), z.fill_between(rel * .01, a[0], a[2], color=col, alpha=.18, lw=0)
    r = (B & m['upright']).nonzero()[:, 0]
    dr = X['dref'][r]
    vr = (dr[..., 0] * torch.cos(X['ref'][r][..., 2]) + dr[..., 1] * torch.sin(X['ref'][r][..., 2])).abs()
    at = d['beam'][i[r]][:, None] + rel[None]
    ok = (at >= 0) & (at < vr.shape[1]) & c['on'][r].gather(1, at.clamp(0, vr.shape[1] - 1))
    v = torch.where(ok, vr.gather(1, at.clamp(0, vr.shape[1] - 1)), torch.nan)
    ax[1, 0].plot(rel * .01, torch.where(ok.sum(0) >= .3 * len(r), v.nanmedian(0).values, torch.nan), color='#eb6834', lw=1.5, ls='--', label='asked')
    for z, h in zip(ax.flat, ('TCP away from the plan [mm]', 'Base away from the plan [mm]', 'Yaw of the gripper away from the plan [deg]', 'Speed of the base [m/s]', 'Speed of the gripper [m/s]')):
        z.axvline(0, color='#1baf7a', lw=1), z.set_title(h + ', median, 25 .. 75 %'), z.set_xlabel('time from the beam of the plan [s]'), z.legend(frameon=False, fontsize=8), z.set_ylim(0, None)
    ax[0, 0].axhline(15, color='#eb6834', lw=1, ls=':')
    z, lab = ax[1, 2], ('success', 'upright', 'place at\nthe grasp', 'grasped', 'no stop')
    for j, (col, k) in enumerate((('#6b7280', ~B & ~C), ('#2a78d6', B), ('#1baf7a', C))):
        y = [int(m[h][k].sum()) for h in ('success', 'upright', 'good_tcp', 'grasped', 'no_stop')]
        z.bar([a + (j - 1) * .27 for a in range(5)], y, .25, color=col, label='ABC'[j])
        [z.text(a + (j - 1) * .27, b + .8, b, ha='center', fontsize=9) for a, b in enumerate(y)]
    z.set_xticks(range(5), lab, fontsize=9), z.set_ylim(0, 70), z.set_title('of 64 motions already solved kinematically'), z.legend(frameon=False)
    for z in ax.flat:
        z.spines[['top', 'right']].set_visible(False), z.grid(alpha=.25), z.set_axisbelow(True)
    fig.tight_layout(), fig.savefig(HERE / 'results/figures/track.png', dpi=120)


def film(items):
    """B, physics: wheels, motors, contact. Speeds of base and gripper are written into the picture."""
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    from . import track
    d = torch.load(HERE / 'cache/chosen.pt', weights_only=False)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 20)
    s = d['scene']

    def camera(W, st, l, n, end):
        eye = W.scene['eye']
        b, o = st['base'][:, :2], s['obj'][items].to(DEV)[:, :2]
        if not hasattr(W, 'look'):
            x = d['x'][items].to(DEV)
            mid = (x[:, 0, :2] + o) / 2
            v = torch.nn.functional.normalize(mid - o + 1e-3, dim=1)
            W.look = torch.stack((-v[:, 1], v[:, 0]), 1)
        c = (b + o) / 2
        dist = (b - o).norm(dim=1, keepdim=True).clamp(1.5, 4.) * .9 + 2.2
        at = torch.cat((c, torch.full_like(c[:, :1], .5)), 1) + W.org
        pos = torch.cat((c + W.look * dist, .75 * dist), 1) + W.org
        eye.set_world_poses_from_view(pos, at)
        W.sim.render()
        eye.update(0., force_recompute=True)
        x = eye.data.output['rgb']
        x = x.torch if hasattr(x, 'torch') else x
        return x[..., :3].cpu().numpy().copy(), [f"t {n * .01:5.2f} s   base {float(l['v'][i]):+5.2f} m/s (asked {float(l['dref'][i, 0] * torch.cos(l['ref'][i, 2]) + l['dref'][i, 1] * torch.sin(l['ref'][i, 2])):+5.2f})   gripper {float(l['tcp_v'][i, :2].norm()):4.2f} m/s   base off {1000 * float((l['base'][i, :2] - l['ref'][i, :2]).norm()):4.0f} mm" for i in range(len(items))], (n * .01 <= end + .3).tolist()
    _, shots = track.run(items, camera)
    (HERE / 'results/videos').mkdir(parents=True, exist_ok=True)
    for i, a in enumerate(items):
        q = d['rows'][a]
        with imageio.get_writer(HERE / f'results/videos/track_{a}.mp4', fps=25, macro_block_size=4, quality=7) as w:
            for rgb, text, go in shots:
                if go[i]:
                    im = Image.fromarray(rgb[i].astype(np.uint8))
                    g = ImageDraw.Draw(im)
                    g.rectangle((0, 0, 960, 56), fill=(20, 20, 20))
                    g.text((8, 4), f'PHYSICS: wheels and motors, no pose is written | {q[0]} {q[1]} from {SIDES[q[3]]}', font=font, fill=(240, 240, 240)), g.text((8, 30), text[i], font=font, fill=(240, 240, 240))
                    w.append_data(np.asarray(im))
        print('FILMED', a, q, flush=True)
