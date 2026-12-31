"""python -m ee_grasp_field.film GRIP NAME=D,PITCH,AL,V[,mm beside] ..   -> results/videos/<GRIP>_<NAME>.mp4 (a quarter of real time), cache/series_<GRIP>.pt
Gripper alone, LIVE PhysX, straight passes of field.py. `python -m ee_grasp_field.film figure GRIP ..` -> results/figures/series.png"""
import math
import sys

import torch

from . import HERE
from . import sim as S
import gripper as G

DEV, D = S.DEV, math.pi / 180


def film(grip, items):
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import far_film as F
    N, val = len(items), torch.tensor([i[1] for i in items], dtype=torch.float32)
    cfg = S.config(grip, N)
    s = dict(half=torch.tensor([[.45, .35]]).repeat(N, 1), thick=torch.full((N,), .03), d=val[:, 0] / 1000, h=torch.full((N,), .08), m=torch.full((N,), .12), top=torch.full((N,), .775), centre=torch.zeros(N, 2), tyaw=torch.zeros(N))
    s['obj'] = torch.tensor([[0., -.35 + .12, .775 + .04]]).repeat(N, 1)
    b = S.backend(grip, cfg, {k: s[k] for k in ('half', 'thick', 'd', 'h', 'm')}, mu=torch.full((N,), .8), camera=F.hook)
    stage, font = F.Stage(b), ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 24)
    s = {k: v.to(DEV) for k, v in s.items()} | dict(region=torch.tensor([[0., -5.]], device=DEV).repeat(N, 1))
    v = val.to(DEV)
    c = dict(th=v[:, 1] * D, al=v[:, 2] * D, v=v[:, 3], yaw=30 * D - v[:, 2] * D, up=torch.zeros(N, device=DEV), side=v[:, 4] / 1000)      # travels at 30 deg to the edge
    (HERE / 'results/videos').mkdir(exist_ok=True)
    keep = {}
    for n, (name, x) in enumerate(items):
        stage.show(n, s, .15)
        org, o = b.org[n].cpu().numpy(), s['obj'][n].cpu().numpy()
        eye = o + np.array([.10, -.62, .42])
        view = {'oblique': (eye, F.look(eye, o + np.array([.06, 0, .0])))}
        w = imageio.get_writer(HERE / f'results/videos/{grip}_{name}.mp4', fps=25, codec='libx264', macro_block_size=8, ffmpeg_params=['-crf', '20', '-preset', 'veryfast'])
        first = [True]

        def shot(k, t, on, g, h):
            tt = float(t[n]) - S.AWAY / x[3]
            if tt < -.30 or tt > 1.1 or not bool(on[n] if torch.is_tensor(on) and on.dim() else on):
                return
            from isaaclab.utils.math import quat_from_matrix
            e, R = view['oblique']
            if first[0]:
                b.camera['oblique'].set_world_poses(torch.tensor(e + org, dtype=torch.float32, device=DEV)[None], quat_from_matrix(torch.tensor(R, dtype=torch.float32, device=DEV)[None]), convention='opengl')
            for _ in range(12 if first[0] else 1):
                b.sim.render()
            first[0] = False
            cam = b.camera['oblique']
            cam.update(.01, force_recompute=True)
            im = Image.fromarray(cam.data.output['rgb'][0, ..., :3].cpu().numpy().astype('uint8'))
            dr = ImageDraw.Draw(im, 'RGBA')
            dr.rectangle([0, 0, 1280, 80], fill=(0, 0, 0, 150))
            for j, l in enumerate((f'gripper alone, LIVE PhysX, 1/4 speed | {"old model 0.10 m/s" if grip == "old" else "new model 0.40 m/s"} | {x[0]:.0f} mm, pitch {x[1]:+.0f}, travel - yaw {x[2]:+.0f} deg, {x[3]} m/s', f't {tt:+.2f} s  {("OPEN", "CLOSING", "HOLDING")[int(g.state[n])]}  opening {2000 * (float(b.q[n].mean()) + G.PAD_Y0):4.0f} mm' + ('  object held' if bool(h[n]) else ''))):
                dr.text((14, 8 + 34 * j), l, font=font, fill=(255, 255, 255))
            w.append_data(np.asarray(im))
        with torch.inference_mode():
            r, tr = S.passes(b, cfg, s, c, series=N, shots=shot)
        w.close()
        keep[name] = dict(what=x, series=tr[n], result={k: float(q[n]) for k, q in r.items()})
        print('FILMED', grip, name, S.WHY[int(r['why'][n])], 'beam to hold', round(float(r['t_hold'][n] - r['t_ir'][n]), 3), flush=True)
    torch.save(keep, HERE / f'cache/series_{grip}.pt')
    S.leave()


def figure(*names):
    """names: GRIP:NAME"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(5, len(names), figsize=(4.3 * len(names), 11.5), squeeze=False, sharex=True, sharey='row')
    for c, n in enumerate(names):
        g, m = n.split(':')
        z = torch.load(HERE / f'cache/series_{g}.pt', weights_only=False)[m]
        s, r = z['series'], z['result']
        t = s[:, 0]
        rows = ((('speed of the gripper', s[:, 6:8].norm(dim=1)),), (('opening', 2000 * (s[:, 11] + G.PAD_Y0)),), (('finger 1', s[:, 13]), ('finger 2', s[:, 14])), (('yaw', s[:, 4] / D), ('pitch', s[:, 5] / D)), (('object above the table', 1000 * (s[:, 17] - s[0, 17])),))
        for a, row in zip(ax[:, c], rows):
            for (l, y), col in zip(row, ('#2a78d6', '#eb6834')):
                a.plot(t, y, color=col, lw=1.8, label=l)
            for k, col in (('t_ir', '#6b7280'), ('t_both', '#eb6834'), ('t_hold', '#1baf7a')):
                a.axvline(r[k], color=col, lw=1, ls='--')
            a.spines[['top', 'right']].set_visible(False), a.grid(alpha=.25), a.set_xlim(-.3, 1.2)
            if c == 0 and len(row) > 1:
                a.legend(frameon=False, fontsize=8)
        x = z['what']
        ax[0, c].set_title(f'{"old" if g == "old" else "new"} model: {x[0]:.0f} mm, pitch {x[1]:.0f}, al {x[2]:.0f} deg, {x[3]} m/s\n{S.WHY[int(r["why"])]}', fontsize=9.5), ax[-1, c].set_xlabel('time from the axis of the object [s]')
    for a, l in zip(ax[:, 0], ('Speed [m/s]', 'Opening [mm]', 'Force on the object [N]', 'Yaw, pitch [deg]', 'Object lifted [mm]')):
        a.set_ylabel(l)
    ax[2, 0].set_ylim(0, 60), ax[4, 0].set_ylim(-60, 130)
    fig.suptitle('Dashed: beam (grey), both fingers (orange), hold (green)', y=.995, fontsize=10)
    fig.tight_layout(), fig.savefig(HERE / 'results/figures/series.png', dpi=110)


if __name__ == '__main__':
    if sys.argv[1] == 'figure':
        figure(*sys.argv[2:])
    else:
        film(sys.argv[1], [(a.split('=')[0], (tuple(float(v) for v in a.split('=')[1].split(',')) + (0.,))[:5]) for a in sys.argv[2:]])
