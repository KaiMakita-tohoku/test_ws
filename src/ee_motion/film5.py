"""Films in Isaac Sim. Never next to another run of the simulator.

  python film5.py ee N1=12 N2=12 ..       gripper alone, LIVE PhysX: the reference is run open loop, beam and closing react   -> results/videos_isaac/ee/<name>_<lane>_{oblique,top,follow}.mp4
  python film5.py whole N1=12 S1b=12 ..   whole robot, KINEMATIC REPLAY of the motion found by the whole-body search: no controller, no dynamics, nothing can fall or slip -> results/videos_isaac/whole/<name>_<lane>_{oblique,edge}.mp4
lane = candidate * 128 + start (candidates.py). Existing films are not overwritten."""
import json
import math
import os
import sys

import numpy as np
import torch

import pose as P
from pose import HERE

DEV, OUT, D = 'cuda:0', HERE / 'results/videos_isaac', math.pi / 180


def pairs(a):
    return [(x.split('=')[0], int(x.split('=')[1])) for x in a]


def ee(items):
    sys.path.append(str(HERE.parent / 'ee_trajectory_far'))
    os.environ['EE_SIM_EVENTS'] = str(HERE / 'results/sim_events.jsonl')
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont
    import far_film as F
    import gripper as G
    from candidates import SIZES
    from far_config import LEVELS, make
    from map_provider import OracleMap
    import sim5
    (OUT / 'ee').mkdir(parents=True, exist_ok=True)
    items = [x for x in items if not (OUT / f'ee/{x[0]}_{x[1]}_top.mp4').exists()]
    C = {q: torch.load(HERE / f'cache/cand_{q}.pt', weights_only=False) for q in {x[0] for x in items}}
    five = lambda x: torch.nn.functional.pad(x, (0, 5 - x.shape[-1]))
    keys = [k for k in next(iter(C.values()))['scene'] if all(k in c['scene'] for c in C.values())]
    s = {k: torch.stack([C[q]['scene'][k][i] for q, i in items]).to(DEV) for k in keys}
    N = len(items)
    cfg = make(**{**LEVELS['L4'], 'num_envs': N, 'seed': SIZES})
    back = sim5.PhysicsBackend5(cfg, DEV, camera=F.hook, given={k: s[k] for k in ('half', 'thick', 'd', 'h', 'm')})
    stage, font = F.Stage(back), ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 26)
    log = {}
    for n, (q, i) in enumerate(items):
        c, e = C[q], int(C[q]['ticks'][i])
        T = e + 100
        ref = [torch.zeros(N, T, 5, device=DEV) for _ in range(3)]
        for a, (q2, i2) in enumerate(items):                                # the other lanes run too, unseen
            c2, e2 = C[q2], int(C[q2]['ticks'][i2])
            for r, k in zip(ref, ('pref', 'vref', 'aref')):
                m = c2['motion'][k] if k in c2['motion'] else None
                x = five(m[i2]) if m is not None else torch.zeros(e2, 5)
                if m is None:                                               # policies: speeds of the reference from its places
                    y = five(c2['motion']['pref'][i2]).clone()
                    w = torch.cat((c2['scene']['p0'][i2, 3:4], y[:, 3])).double()
                    y[:, 3] = (w[1:] - 2 * math.pi * torch.round(torch.diff(w) / (2 * math.pi)).cumsum(0)).float()
                    g = torch.gradient(y[:e2], spacing=.01, dim=0)[0]
                    x = g if k == 'vref' else torch.gradient(g, spacing=.01, dim=0)[0]
                L = min(e2, T)
                r[a, :L] = x[:L].to(DEV)
            if L < T:
                t = .01 * torch.arange(1, T - L + 1, device=DEV)[:, None]
                v = ref[1][a, L - 1] * torch.tensor([1., 1., 0., 0., 0.], device=DEV)
                ref[0][a, L:], ref[1][a, L:] = ref[0][a, L - 1] + t * v, v
        stage.show(n, s, cfg.region_r)
        one = {k: v[n].cpu().numpy() for k, v in s.items()}
        co, si = math.cos(one['tyaw']), math.sin(one['tyaw'])
        tab = np.array([[x * one['half'][0], y * one['half'][1]] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) @ np.array([[co, si], [-si, co]]) + one['centre']
        way = ref[0][n, :e:10, :3].cpu().numpy()
        pts = np.concatenate((way, np.c_[tab, np.full(4, one['top'])], [[*one['region'], one['top']]]))
        w = np.linalg.svd(pts[:, :2] - pts[:, :2].mean(0))[2][0]
        nrm = np.array([-w[1], w[0]])
        view = {'oblique': F.fit(pts, [*(nrm * .8), .75]), 'top': F.fit(pts, [0, 0, 1.], up=(*nrm, 0.))}
        org, writer = back.org[n].cpu().numpy(), {v: imageio.get_writer(OUT / f'ee/{q}_{i}_{v}.mp4', fps=50, codec='libx264', macro_block_size=8, ffmpeg_params=['-crf', '20', '-preset', 'veryfast']) for v in F.VIEWS}
        grip, ir = G.GripperControl(cfg, N, DEV), torch.zeros(N, dtype=torch.bool, device=DEV)
        mp = OracleMap(s['centre'], s['tyaw'], s['half'], s['top'], s['thick'])
        back.reset(torch.ones(N, dtype=torch.bool, device=DEV), five(s['p0']), five(s['v0']), s)
        prev, mark, start, trail, hold, still = (back.p.clone(), back.q.clone()), {}, True, [], 0., None

        def put(v, eye, R):
            from isaaclab.utils.math import quat_from_matrix
            back.camera[v].set_world_poses(torch.tensor(eye + org, dtype=torch.float32, device=DEV)[None], quat_from_matrix(torch.tensor(R, dtype=torch.float32, device=DEV)[None]), convention='opengl')
        with torch.inference_mode():
            for k in range(T):
                back.advance(ref[0][:, k], ref[1][:, k], ref[2][:, k], grip.tick(ir, back.q.mean(-1)))
                ir = torch.zeros_like(ir)
                for pp, qq in ((back.p, back.q), ((back.p + prev[0]) / 2, (back.q + prev[1]) / 2)):
                    a, b = P.ir_segment(pp, qq)
                    ir = ir | G.segment_cylinder(a, b, back.obj_p, back.obj_axis, s['d'] / 2, s['h']) | G.segment_board(a, b, mp)
                prev = back.p.clone(), back.q.clone()
                p, sp, st = back.p[n].cpu().numpy(), float(back.v[n, :2].norm()), int(grip.state[n])
                hold = hold + .01 if bool(back.held()[n]) else 0.
                trail.append((*p[:3], sp))
                if bool(ir[n]) and 'beam' not in mark:
                    mark['beam'] = round(.01 * (k + 1), 2)
                if hold > .1 and 'hold' not in mark:
                    mark['hold'], mark['speed at the hold'] = round(.01 * (k + 1), 2), round(sp, 3)
                if k % 2:
                    continue
                side = np.array([-math.sin(p[3]) * .8 - math.cos(p[3]) * .35, math.cos(p[3]) * .8 - math.sin(p[3]) * .35, .35])
                eye = p[:3] + .85 * side / np.linalg.norm(side)
                view['follow'] = (eye, F.look(eye, p[:3]))
                for v in F.VIEWS if start else ('follow',):
                    put(v, *view[v])
                for _ in range(12 if start else 1):
                    back.sim.render()
                start = False
                for v in F.VIEWS:
                    cam = back.camera[v]
                    cam.update(.02, force_recompute=True)
                    img = Image.fromarray(cam.data.output['rgb'][0, ..., :3].cpu().numpy().astype('uint8'))
                    dr = ImageDraw.Draw(img, 'RGBA')
                    tr = np.array(trail[::5] + [trail[-1]])
                    u, d = F.project(tr[:, :3], *view[v])
                    top = max(tr[:, 3].max(), .1)
                    for x, y, d1, d2, z in zip(u, u[1:], d, d[1:], tr[:, 3]):
                        if min(d1, d2) > .15 and max(abs(x).max(), abs(y).max()) < 6000:
                            f = min(z / top, 1.)
                            dr.line([*x, *y], fill=(int(40 + 215 * f), int(110 + 40 * f), int(230 - 200 * f), 210), width=4)
                    lab = [f'{q} motion {i}   gripper alone, LIVE PhysX, real time', f"t {.01 * (k + 1):5.2f} s  speed {sp:4.2f} m/s  pitch {p[4] / D:+5.1f} deg  {('OPEN', 'CLOSING', 'HOLDING')[st]}" + ('  object held' if hold > .1 else '') + ('  (episode over)' if k >= e else '')]
                    dr.rectangle([0, 0, 1180, 84], fill=(0, 0, 0, 140))
                    for j, x in enumerate(lab):
                        dr.text((18, 8 + 38 * j), x, font=font, fill=(255, 255, 255))
                    writer[v].append_data(np.asarray(img))
                    if v == 'oblique' and 'hold' in mark and still is None:
                        still = img.copy()
        for x in writer.values():
            x.close()
        (still or img).save(OUT / f'ee/{q}_{i}.png')
        log[f'{q}={i}'] = dict(mark, held_at_the_end=hold > .1, seconds=e * .01)
        print('FILMED', q, i, log[f'{q}={i}'], flush=True)
        f = OUT / 'ee/videos.json'
        json.dump((json.load(open(f)) if f.exists() else {}) | log, open(f, 'w'), indent=1)
    sys.stdout.flush()
    os._exit(0)


def whole(items):
    import evaluate5 as E
    import whole as B
    from whole import P_
    import film
    items = [x for x in items if not (OUT / f'whole/{x[0]}_{x[1]}_edge.mp4').exists()]
    S, log = film.Set(), {}
    for q, i in items:
        W, (c, pref, held, beam) = torch.load(HERE / f'cache/whole_{q}.pt', weights_only=False), E.load(q)
        k, a = i // 128, i % 128
        x, j = W['parts'][k][0][a:a + 1].to(DEV), slice(i, i + 1)
        level = not q.startswith('N2')
        P5 = P_.Path(B.tables.Reach()) if level else B.Path5(B.tables.Reach())
        M = B.Given(q, pref[j], c['ticks'][j], held[j], beam[j], {k_: v[j] for k_, v in c['scene'].items()}, tol=(5 * D, 5 * D))
        if level:
            M.goal, M.fine = M.goal[..., :4], M.fine[..., :4]
        K = M.live.shape[1]
        o, y, e = P5.check(x[:, :K], M.live, M.fine, M.boxes(), torch.full((1,), .1, device=DEV))
        y, dist, last = y[0], e['dist'][0], (int(M.live[0].sum()) - 1) * 5
        s = {k_: v[i] for k_, v in c['scene'].items() if torch.is_tensor(v)}
        S.table(s['centre'].tolist(), float(s['tyaw']), (2 * s['half']).tolist(), float(s['top']), float(s['thick']))
        S.obj[1].Set(S.G.Vec3f(float(s['d']), float(s['d']), float(s['h'])))
        Pt, h0 = torch.nn.functional.pad(pref[i], (0, 5 - pref.shape[-1])), int(held[i])
        R0 = P.matrix(Pt[h0:h0 + 1, 3], Pt[h0:h0 + 1, 4])
        rel = R0.transpose(1, 2) @ (s['obj'] - Pt[h0, :3])[None, :, None]   # drawn as if it stuck to the gripper from the hold on
        g, mid, frames = s['obj'].tolist(), y[:last + 1, :2].mean(0).tolist(), []
        good = bool(o['ok'][0])
        for t in range(last + 1):
            z = y[t].float()
            S.put(S.r.stand(z[None, :3], z[None, 3:5].clamp(0, .252))[0], z[5:], z[3:5].clamp(0, .252), .034 if 2 * t < int(beam[i]) + 2 else max(float(s['d']) / 2 - .0015, .034 - .001 * (2 * t - int(beam[i]))))
            at = s['obj'] if 2 * t < h0 else Pt[2 * t, :3] + (P.matrix(Pt[2 * t:2 * t + 1, 3], Pt[2 * t:2 * t + 1, 4]) @ rel)[0, :, 0]
            S.obj[0].Set(S.G.Vec3d(*map(float, at)))
            v = np.array([mid[0] - g[0], mid[1] - g[1]])
            b = math.atan2(v[1], v[0]) + 1.
            S.shoot(dict(oblique=(g[0] + 3.8 * math.cos(b), g[1] + 3.8 * math.sin(b), 2.6), edge=(g[0] + .01, g[1], 5.6)), dict(oblique=((2 * g[0] + float(z[0])) / 3, (2 * g[1] + float(z[1])) / 3, .6), edge=(g[0], g[1], 0.)))
            m = int(dist[t].argmin())
            lab = [f'{q} motion {i}: KINEMATIC REPLAY of a computed motion, no controller, no dynamics | ' + ('whole-body motion found' if good else 'NOT found, best attempt'), f't {.02 * t:5.2f} s | pitch {float(Pt[2 * t, 4]) / D:+5.1f} deg | nearest to the table: {list(P_.PARTS)[m]} {1000 * float(dist[t, m]):.0f} mm' + ('  CONTACT' if float(dist[t, m]) < 0 else '')]
            frames.append({v_: film.text(p, lab) for v_, p in S.picture().items()})
        film.write(OUT / 'whole', f'{q}_{i}', frames)
        log[f'{q}={i}'] = dict(found=good, kind='kinematic replay', seconds=round(.02 * last, 2), smallest_distance_mm=round(1000 * float(dist[:last + 1].min()), 1))
        print('FILMED', q, i, log[f'{q}={i}'], flush=True)
        f = OUT / 'whole/videos.json'
        json.dump((json.load(open(f)) if f.exists() else {}) | log, open(f, 'w'), indent=1)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    dict(ee=ee, whole=whole)[sys.argv[1]](pairs(sys.argv[2:]))
