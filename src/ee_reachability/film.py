"""Pictures and videos of the whole robot in Isaac Sim (poses and motions computed here are put into the simulator frame by frame: no controller, no dynamics). python film.py poses | motions <name>=<lane>[:C0] ... | slides"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

import isaac
from collision import PARTS, table
from model import ARM, HERE, Robot, rz

DEV, SIZE = 'cuda:0', (1600, 900)
OUT = HERE / 'results/videos_isaac'


class Set:
    """One robot, one table with legs, one object, two cameras."""

    def __init__(self):
        cams = {}

        def extra(c, su):
            from isaaclab.assets import AssetBaseCfg
            c.sun = AssetBaseCfg(prim_path='/World/sun', spawn=su.DistantLightCfg(intensity=900., angle=1.), init_state=AssetBaseCfg.InitialStateCfg(rot=(.30, .25, 0., .92)))
        self.sim, self.scene, su = isaac.world(1, False, cameras=True, gravity=False, extra=extra)
        from isaaclab.sensors import Camera, CameraCfg
        from isaaclab.sim.utils.stage import get_current_stage
        from pxr import Gf, UsdGeom
        self.G, self.U, self.st = Gf, UsdGeom, get_current_stage()
        for v in ('oblique', 'edge'):
            cams[v] = Camera(CameraCfg(prim_path=f'/World/cam_{v}', update_period=0., height=SIZE[1], width=SIZE[0], data_types=['rgb'], spawn=su.PinholeCameraCfg(focal_length=24., horizontal_aperture=36., clipping_range=(.05, 60.))))
        self.cams = cams
        f = UsdGeom.Cube.Define(self.st, '/World/film/floor')
        f.CreateSizeAttr(1.), f.CreateDisplayColorAttr([(.33, .35, .38)])
        f.AddTranslateOp().Set(Gf.Vec3d(0, 0, -.006)), f.AddScaleOp().Set(Gf.Vec3f(14, 14, .01))
        for k in range(-12, 13):
            for ax in (0, 1):
                l = UsdGeom.Cube.Define(self.st, f'/World/film/l_{ax}_{k + 12}')
                l.CreateSizeAttr(1.), l.CreateDisplayColorAttr([(.55, .57, .6)])
                t = [0., 0., 0.]
                t[1 - ax] = .5 * k
                l.AddTranslateOp().Set(Gf.Vec3d(*t)), l.AddScaleOp().Set(Gf.Vec3f(*((14, .006, .002) if ax == 0 else (.006, 14, .002))))
        self.box = []
        for i in range(5):
            b = UsdGeom.Cube.Define(self.st, f'/World/film/box_{i}')
            b.CreateSizeAttr(1.), b.CreateDisplayColorAttr([(.62, .46, .30)])
            self.box.append((b, b.AddTranslateOp(), b.AddRotateZOp(), b.AddScaleOp()))
        o = UsdGeom.Cylinder.Define(self.st, '/World/film/object')
        o.CreateHeightAttr(1.), o.CreateRadiusAttr(.5), o.CreateDisplayColorAttr([(.1, .45, .95)])
        self.obj = o.AddTranslateOp(), o.AddScaleOp()
        self.sim.reset()
        self.rob, self.r = self.scene['robot'], Robot(DEV)
        self.names = list(self.rob.joint_names)
        for p in self.st.Traverse():
            q = str(p.GetPath())
            if '/Robot' in q and p.IsA(UsdGeom.Mesh):
                UsdGeom.Gprim(p).CreateDisplayColorAttr([(.93, .47, .13) if 'Finger' in q else (.25, .5, .85) if 'Shoulder_Bend' in q or 'Upper_Arm' in q else (.25, .7, .45) if 'Wrist_Twist_Link' in q or 'Lower_Arm' in q else (.1, .1, .12) if 'Tire' in q or 'Camera' in q or 'Livox' in q else (.62, .64, .67)])

    def table(self, centre, yaw, size, top, thick=.03, legs=True):
        T, h = table(*(torch.as_tensor(x, device=DEV, dtype=torch.float32)[None] for x in (centre, yaw, size, top)), legs=legs)
        T[0, 0, 2, 3], h[0, 0, 2] = top - thick / 2, thick / 2
        for i, (b, t, ro, s) in enumerate(self.box):
            on = i < T.shape[1]
            t.Set(self.G.Vec3d(*map(float, T[0, i, :3, 3] if on else (0, 0, -5)))), ro.Set(math.degrees(float(yaw))), s.Set(self.G.Vec3f(*map(float, 2 * h[0, i] if on else (.01, .01, .01))))

    def put(self, W, q, s, finger):
        w = torch.sqrt((1 + W[0, 0] + W[1, 1] + W[2, 2]).clamp_min(1e-9)) / 2
        quat = torch.stack(((W[2, 1] - W[1, 2]) / (4 * w), (W[0, 2] - W[2, 0]) / (4 * w), (W[1, 0] - W[0, 1]) / (4 * w), w)) if float(w) > .1 else torch.tensor([0., 0., math.sin(math.atan2(float(W[1, 0]), float(W[0, 0])) / 2), math.cos(math.atan2(float(W[1, 0]), float(W[0, 0])) / 2)], device=DEV)
        self.rob.write_root_pose_to_sim_index(root_pose=torch.cat((W[:3, 3] + self.scene.env_origins[0], quat))[None])
        j = isaac.joint_values(self.names, q[None], s[None], torch.full((1,), float(finger), device=DEV))
        self.rob.write_joint_position_to_sim_index(position=j), self.rob.write_joint_velocity_to_sim_index(velocity=0 * j)
        self.rob.set_joint_position_target_index(target=j)
        self.rob.write_data_to_sim()
        self.sim.step(render=False)

    def shoot(self, eye, at):
        for v, c in self.cams.items():
            c.set_world_poses_from_view(torch.tensor([eye[v]], device=DEV, dtype=torch.float32), torch.tensor([at[v]], device=DEV, dtype=torch.float32))

    def picture(self):
        self.sim.render()
        out = {}
        for v, c in self.cams.items():
            c.update(0., force_recompute=True)
            x = c.data.output['rgb']
            x = x.torch if hasattr(x, 'torch') else x
            out[v] = x[0, ..., :3].cpu().numpy().astype(np.uint8).copy()
        return out


def text(img, lines):
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 22)
    p = Image.fromarray(img)
    d = ImageDraw.Draw(p, 'RGBA')
    d.rectangle((0, 0, SIZE[0], 12 + 28 * len(lines)), fill=(0, 0, 0, 150))
    for i, l in enumerate(lines):
        d.text((14, 8 + 28 * i), l, font=f, fill=(255, 255, 255, 255))
    return np.asarray(p)


def write(folder, name, frames, fps=50):
    import imageio.v2 as imageio
    folder.mkdir(parents=True, exist_ok=True)
    for v in frames[0]:
        w = imageio.get_writer(folder / f'{name}_{v}.mp4', fps=fps, codec='libx264', quality=7, macro_block_size=4)
        for f in frames:
            w.append_data(f[v])
        w.close()
    imageio.imwrite(folder / f'{name}.png', np.concatenate([frames[len(frames) // 2][v] for v in frames[0]], 1)[::2, ::2])


def poses():
    """Grasps at the border of what is reached (table 0.75 m, straight edge), level body and slides used, and the nearest one that is not."""
    S, K = Set(), torch.load(HERE / 'cache/table_edge.pt', map_location=DEV, weights_only=False)
    g, info = K['grid'].to(DEV), {}
    frames = []
    for yaw in (0., 45., 90., 105.):
        for cond in ('C0', 'C2'):
            o = K[cond]
            i = ((g[:, 0] - .75).abs() < 1e-3) & ((g[:, 2] - yaw).abs() < 1e-3) & (o['score'] >= K['margin'])
            if not i.any():
                continue
            n = int((g[:, 1] * i).argmax())
            S.table((.6, 0.), 0., (1.2, 3.), .75)
            d = float(g[n, 1])
            S.obj[0].Set(S.G.Vec3d(d, 0., .75 + .04)), S.obj[1].Set(S.G.Vec3f(.04, .04, .08))
            W = S.r.stand(o['base'][n:n + 1].float(), o['s'][n:n + 1].float())[0]
            h, p, ro = (float(x[0]) for x in S.r.attitude(o['s'][n:n + 1].float()))
            S.put(W, o['q'][n].float(), o['s'][n].float(), .03)
            b = o['base'][n].tolist()
            at = ((d + b[0]) / 2, b[1] / 2, .6)
            k = int(o['parts'][n].argmin())
            info[f'{yaw:.0f} deg {cond}'] = dict(depth_m=round(d, 3), base=[round(x, 3) for x in b], pitch_deg=round(math.degrees(p), 1), roll_deg=round(math.degrees(ro), 1), nearest_part=list(PARTS)[k], clearance_mm=round(1000 * float(o['parts'][n, k]), 1))
            lab = [f'table 0.75 m, gripper yaw {yaw:.0f} deg to the inward normal, {cond}: deepest grasp found {100 * d:.1f} cm', f"body pitch {math.degrees(p):.1f} deg, roll {math.degrees(ro):.1f} deg | nearest to the table: {list(PARTS)[k]}, {1000 * float(o['parts'][n, k]):.0f} mm"]
            for t in range(100):                                            # camera goes around
                a = math.radians(-150 + 1.1 * t)
                S.shoot(dict(oblique=(at[0] + 2. * math.cos(a), at[1] + 2. * math.sin(a), 1.55), edge=(d - .05, -2.3, .95)), dict(oblique=at, edge=(d - .15, 0., .7)))
                frames.append({v: text(x, lab) for v, x in S.picture().items()})
    write(OUT / 'grasps', 'border', frames)
    json.dump(info, open(OUT / 'grasps/border.json', 'w'), indent=1)


def slides():
    """What the slides do to the body, the arm at rest in the body."""
    S, frames = Set(), []
    S.table((9., 9.), 0., (.5, .5), .7), S.obj[0].Set(S.G.Vec3d(9., 9., .8))
    q = torch.tensor([0., .5, .5, 0., 0.], device=DEV)
    for t in range(300):
        a = t / 50
        s = torch.tensor([.126 - .126 * math.cos(2 * math.pi * a / 3)] * 2 if a < 3 else [.126 + .1 * math.sin(2 * math.pi * (a - 3) / 3), .126 - .1 * math.sin(2 * math.pi * (a - 3) / 3)], device=DEV).clamp(0, .252)
        h, p, ro = (float(x[0]) for x in S.r.attitude(s[None]))
        S.put(S.r.stand(torch.zeros(1, 3, device=DEV), s[None])[0], q, s, .03)
        S.shoot(dict(oblique=(1.5, -1.5, 1.2), edge=(0., -2.3, .7)), dict(oblique=(-.1, 0., .55), edge=(-.1, 0., .6)))
        lab = [f'slides left {1000 * float(s[0]):.0f} mm, right {1000 * float(s[1]):.0f} mm', f'body pitch {math.degrees(p):+.1f} deg (nose down +), roll {math.degrees(ro):+.1f} deg']
        frames.append({v: text(x, lab) for v, x in S.picture().items()})
    write(OUT / 'slides', 'slides', frames)


def motions(items):
    S, meta = Set(), {}
    for it in items:
        name, lane = it.split('=')
        lane, *cond = lane.split(':')
        key = cond[0] if cond else 'C2'
        new = HERE / f'cache/paths15_film_{name}.pt'                         # stage 15: starts 258 - 769
        new = new if new.exists() and int(lane) >= 258 else None
        D = torch.load(new or HERE / f'cache/paths_{name}.pt', map_location=DEV, weights_only=False)
        if new and not cond:
            key = 'ROLL' if int(lane) in D['rolls'] else 'C2'
        folder = ('stage16' if name.startswith('S1b') else 'stage15') if new else 'motions'
        n = list(D['lanes'].tolist()).index(int(lane))
        o, tab = D[key], {k: v[n] for k, v in D['table'].items()}
        y, last = o['fine'][n], (int(D['live'][n].sum()) - 1) * 5
        S.table(tab['centre'].tolist(), float(tab['tyaw']), tab['size'].tolist(), float(tab['top']), float(tab['thick']))
        mo = torch.load(HERE / f'cache/motion_{name}.pt', map_location='cpu', weights_only=False)
        ob, qf, dia, hh = mo['motion']['obj'][int(lane)], mo['motion']['q'][int(lane)], float(mo['scene']['d'][int(lane)]), float(mo['scene']['h'][int(lane)])
        S.obj[1].Set(S.G.Vec3f(dia, dia, hh))
        mid = y[:last + 1, :2].mean(0).tolist()
        grasp = D['goal'][n, D['hold'][n], :3].tolist()
        good, frames = bool(o['ok'][n]), []
        for t in range(0, last + 1):
            x = y[t].float()
            W = S.r.stand(x[None, :3], x[None, 3:5].clamp(0, .252))[0]
            S.put(W, x[5:], x[3:5].clamp(0, .252), float(qf[min(2 * t, len(qf) - 1)].mean()))
            S.obj[0].Set(S.G.Vec3d(*map(float, ob[min(2 * t, len(ob) - 1)])))
            c = ((grasp[0] * 2 + float(x[0])) / 3, (grasp[1] * 2 + float(x[1])) / 3, .6)
            v = np.array([mid[0] - grasp[0], mid[1] - grasp[1]])
            v = v / max(np.linalg.norm(v), 1e-3)
            a = math.atan2(v[1], v[0]) + 1.0
            S.shoot(dict(oblique=(grasp[0] + 3.6 * math.cos(a), grasp[1] + 3.6 * math.sin(a), 2.5), edge=(grasp[0] + .01, grasp[1], 5.2)), dict(oblique=c, edge=(grasp[0], grasp[1], 0.)))
            d = o['dist'][n, t]
            k = int(d.argmin())
            lab = [f'{name} episode {lane}{", base keeps rolling" if key == "ROLL" else ", " + key}: ' + ('continuous whole-body motion found' if good else 'NO valid motion found; best attempt shown'), f't {t * .02:5.2f} s | nearest to the table: {list(PARTS)[k]} {1000 * float(d[k]):.0f} mm' + ('  CONTACT' if float(d[k]) < 0 else '')]
            frames.append({q: text(p, lab) for q, p in S.picture().items()})
        write(OUT / folder, f'{name}_{lane}_{key}', frames)
        meta[it] = dict(found=good, seconds=round(last * .02, 2), smallest_distance_m={p: round(float(o['table'][n, i]), 3) for i, p in enumerate(PARTS)}, base_distance_m=round(float(o['distance'][n]), 2), base_turning_rad=round(float(o['turning'][n]), 2))
        print('FILMED', it, meta[it], flush=True)
        f = OUT / folder / 'motions.json'
        old = json.load(open(f)) if f.exists() else {}
        json.dump(old | {it: meta[it]}, open(f, 'w'), indent=1)


if __name__ == '__main__':
    a = sys.argv[1]
    motions(sys.argv[2:]) if a == 'motions' else dict(poses=poses, slides=slides)[a]()
    print('DONE', a, flush=True)
    sys.stdout.flush()
    os._exit(0)
