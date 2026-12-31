"""Typical successes and failures of a run in the simulator: python -m ee_grasp_field.explore.film RUN -> <RUN>/videos/*.mp4 (a quarter of real time), <RUN>/films.json. The trial nearest to the middle of each group is taken, not the prettiest."""
import json
import math
import sys

import torch

from .. import sim as S
from ..sim import WHY
from . import worker as W
from .run import LEARN, folder, read
from .space import Space, load
import gripper as G

DEV, D = S.DEV, math.pi / 180


def choose(run, sp):
    X, y, w, _ = read(run, LEARN)
    c = {n: X[:, k] for n, k in sp.i.items()}
    lev = (c['vz'].abs() < .15) & (c['close'] > .25) & (c['h'] > .06) & (c['h'] < .12) & (c['d'] > .025) & (c['d'] < .055)
    g = dict(fast=(y > 0) & (c['v'] > 1.5), slanting=(y > 0) & (c['al'].abs() > 45) & (c['al'].abs() < 80) & (c['v'] > .7), steep=(y > 0) & (c['pitch'] > 50) & (c['v'] > .5), rising=(y > 0) & (c['vz'] > .2) & (c['v'] > .5), wide=(y > 0) & (c['d'] > .060) & (c['v'] > .7),
             failed_pushed=(w == 2) & (c['al'].abs() < 45), failed_empty=(w == 4) & (c['v'] > .8), failed_lost=(w == 5) & (c['v'] > .5), failed_no_beam=(w == 3) & (c['al'].abs() < 30))
    U, out = sp.unit(X), {}
    for n, m in g.items():
        m = m & lev if n not in ('rising', 'wide') else m
        i = m.nonzero()[:, 0]
        if len(i):
            u = U[i]
            out[n] = int(i[(u - u.median(0).values).square().sum(1).argmin()])
    return X, y, w, out


def main(run):
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import far_film as F
    run = folder(run)
    conf = load(run / 'config.json')
    sp = Space(conf)
    X, y, w, pick = choose(run, sp)
    names, x = list(pick), X[list(pick.values())]
    dims = dict(half=torch.tensor([[.45, .35]]).repeat(len(x), 1), thick=torch.full((len(x),), .03)) | {k: x[:, sp.i[k]].clone() for k in ('d', 'h', 'm')}
    b, cfg = W.make(sp, conf, dims, camera=F.hook)
    stage, font, out = F.Stage(b), ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 22), {}
    (run / 'videos').mkdir(exist_ok=True)
    keep = W.scene
    for n, name in enumerate(names):
        s, _ = keep(x, sp, dims, 77)
        stage.show(n, {k: v.to(DEV) for k, v in s.items()} | dict(region=torch.tensor([[0., -5.]], device=DEV).repeat(len(x), 1)), .15)
        org, o = b.org[n].cpu().numpy(), s['obj'][n].numpy()
        c = {k: float(x[n, j]) for k, j in sp.i.items()}
        al = math.atan2(o[1] - float(s['centre'][n, 1]), o[0] - float(s['centre'][n, 0]))
        eye = o + np.array([.62 * math.cos(al), .62 * math.sin(al), .45])
        R = F.look(eye, o)
        vid = imageio.get_writer(run / f'videos/{name}.mp4', fps=25, codec='libx264', macro_block_size=8, ffmpeg_params=['-crf', '20', '-preset', 'veryfast'])
        first = [True]

        def shot(t, g, h):
            if not -.35 < float(t[n]) < 1.1:
                return
            from isaaclab.utils.math import quat_from_matrix
            if first[0]:
                b.camera['oblique'].set_world_poses(torch.tensor(eye + org, dtype=torch.float32, device=DEV)[None], quat_from_matrix(torch.tensor(R, dtype=torch.float32, device=DEV)[None]), convention='opengl')
            for _ in range(12 if first[0] else 1):
                b.sim.render()
            first[0] = False
            cam = b.camera['oblique']
            cam.update(.01, force_recompute=True)
            im = Image.fromarray(cam.data.output['rgb'][0, ..., :3].cpu().numpy().astype('uint8'))
            dr = ImageDraw.Draw(im, 'RGBA')
            dr.rectangle([0, 0, 1280, 78], fill=(0, 0, 0, 150))
            for j, l in enumerate((f'{name}: {1000 * c["d"]:.0f} mm, pitch {c["pitch"]:+.0f}, travel-yaw {c["al"]:+.0f} deg, {c["v"]:.2f} m/s, up {c["vz"]:+.2f} m/s, closing {c["close"]:.2f} m/s', f'gripper alone, LIVE PhysX, 1/4 speed   t {float(t[n]):+.2f} s  {("OPEN", "CLOSING", "HOLDING")[int(g.state[n])]}  opening {2000 * (float(b.q[n].mean()) + G.PAD_Y0):4.0f} mm' + ('  object held' if bool(h[n]) else ''))):
                dr.text((12, 8 + 32 * j), l, font=font, fill=(255, 255, 255))
            vid.append_data(np.asarray(im))
        with torch.inference_mode():
            r = W.batch(b, cfg, sp, x, dims, 77, shots=shot)
        vid.close()
        out[name] = dict(c, trial=pick[name], result_in_the_search=WHY[int(w[pick[name]])], result_in_the_film=WHY[int(r['why'][n])])
        print('FILMED', name, out[name]['result_in_the_search'], '->', out[name]['result_in_the_film'], flush=True)
        json.dump(out, open(run / 'films.json', 'w'), indent=1)
    S.leave()


if __name__ == '__main__':
    main(sys.argv[1])
