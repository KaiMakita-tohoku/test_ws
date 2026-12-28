"""Isaac Sim videos of evaluated episodes (after a training, never during one).

  python far_film.py --run D3G=<model.pt> --level L4 --name stage5/D3G_g998 [--scenes momentum from_behind ..] [--set 'depart="front"']

The scene is that of far_eval.py collect: the same number of environments, seed, policy and physics. A first pass without rendering finds the episodes and
their paths (for the cameras only). Then the evaluation is run again for every scene and the simulator itself is filmed while it computes: contacts, fingers
and object are those of PhysX, nothing is replayed from the plan. Only the filmed environment is shown. The filmed outcome is compared with the
first pass and with results/ep. Text, path and markers are drawn on the pictures afterwards. Visual additions without collision: floor grid, exit disc.
"""
import argparse
import json
import math
import time

import torch

import far_eval as FE
from far_config import LEVELS, asdict, parse_set, run_info
from far_env import REASONS, FarEnv
from trajectory import CLOSING, HOLDING

W, H, F_MM, AP = 1920, 1080, 24., 36.                                       # full frame, 24 mm: 74 deg wide
PX = F_MM / AP * W
VIEWS = ('oblique', 'top', 'follow')
EVERY = 2                                                                   # one picture per 2 ticks of 0.01 s: 50 pictures per second, real time


# ------------------------------------------------------------------ cameras
def look(eye, at, up=(0., 0., 1.)):
    """Rotation camera -> world (columns right, up, back), camera of USD: looks along -z."""
    import numpy as np
    b = np.asarray(eye, float) - np.asarray(at, float)
    b /= np.linalg.norm(b)
    r = np.cross(up, b)
    r /= np.linalg.norm(r)
    return np.stack((r, np.cross(b, r), b), 1)


def project(x, eye, R):
    """World points [n, 3] -> pixels, depth."""
    q = (x - eye) @ R
    d = -q[:, 2]
    s = PX / d.clip(1e-6)
    import numpy as np
    return np.stack((W / 2 + q[:, 0] * s, H / 2 - q[:, 1] * s), 1), d


def fit(pts, direction, up=(0., 0., 1.), room=.86):
    """Nearest camera in this direction that shows all points."""
    import numpy as np
    direction, at, best = np.asarray(direction, float) / np.linalg.norm(direction), pts.mean(0), None
    for _ in range(4):
        for D in np.geomspace(1., 40., 160):
            eye = at + D * direction
            u, d = project(pts, eye, look(eye, at, up))
            if d.min() > .2 and (abs(u - [W / 2, H / 2]) < room * np.array([W / 2, H / 2])).all():
                best = eye
                break
        R = look(best, at, up)                                              # centre the picture
        off = (u.max(0) + u.min(0)) / 2 - [W / 2, H / 2]
        at = at + (R[:, 0] * off[0] - R[:, 1] * off[1]) * np.linalg.norm(best - at) / PX
    eye = best
    return eye, look(eye, at, up)


def hook(back):
    """Cameras (before the simulation starts)."""
    import isaaclab.sim as su
    from isaaclab.sensors import Camera, CameraCfg
    cam = {}
    for v in VIEWS:
        cam[v] = Camera(CameraCfg(prim_path=f'/World/film_{v}', update_period=0., height=H, width=W, data_types=['rgb'],
                                  spawn=su.PinholeCameraCfg(focal_length=F_MM, horizontal_aperture=AP, clipping_range=(.05, 100.))))
    return cam


class Stage:
    """Visual side of the simulator: which environment is seen, floor, exit disc, colours."""

    def __init__(self, back):
        from isaaclab.sim.utils.stage import get_current_stage
        from pxr import Gf, Sdf, UsdGeom, UsdLux
        self.b, self.st, self.G, self.U = back, get_current_stage(), Gf, UsdGeom
        N = back.cfg.num_envs
        with Sdf.ChangeBlock():
            for i in range(N):
                p = Sdf.CreatePrimInLayer(self.st.GetRootLayer(), f'/World/envs/env_{i}')
                a = p.attributes.get('visibility') or Sdf.AttributeSpec(p, 'visibility', Sdf.ValueTypeNames.Token)
                a.default = 'invisible'
        self.seen = None
        root = self.root = UsdGeom.Xform.Define(self.st, '/World/film')
        self.at = root.AddTranslateOp()
        f = UsdGeom.Mesh.Define(self.st, '/World/film/floor')
        f.CreatePointsAttr([(-15, -15, 0), (15, -15, 0), (15, 15, 0), (-15, 15, 0)])
        f.CreateFaceVertexCountsAttr([4]), f.CreateFaceVertexIndicesAttr([0, 1, 2, 3]), f.CreateDisplayColorAttr([(.30, .32, .35)])
        for k in range(-30, 31):                                            # lines every 0.5 m
            for ax in (0, 1):
                c = UsdGeom.Cube.Define(self.st, f'/World/film/line_{ax}_{k + 30}')
                c.CreateSizeAttr(1.), c.CreateDisplayColorAttr([(.62, .64, .67) if k % 2 == 0 else (.42, .44, .47)])
                t, s = [0., 0., .001], [30., .012 if k % 2 == 0 else .006, .002]
                t[1 - ax] = .5 * k
                c.AddTranslateOp().Set(Gf.Vec3d(*t)), c.AddScaleOp().Set(Gf.Vec3f(*(s if ax == 0 else (s[1], s[0], s[2]))))
        d = self.disc = UsdGeom.Cylinder.Define(self.st, '/World/film/exit')
        d.CreateHeightAttr(.004), d.CreateDisplayColorAttr([(.10, .62, .43)])
        self.disc_at = d.AddTranslateOp()
        sun = UsdLux.DistantLight.Define(self.st, '/World/film_sun')
        sun.CreateIntensityAttr(700.), sun.CreateAngleAttr(1.)
        self.st.GetPrimAtPath('/World/light').GetAttribute('inputs:intensity').Set(450.)      # the light of the simulation is too bright for pictures
        sun.AddRotateXYZOp().Set(Gf.Vec3f(35., -25., 0.))

    def show(self, i, s, r):
        U = self.U
        if self.seen is not None:
            U.Imageable(self.st.GetPrimAtPath(f'/World/envs/env_{self.seen}')).MakeInvisible()
        U.Imageable(self.st.GetPrimAtPath(f'/World/envs/env_{i}')).MakeVisible()
        self.seen = i
        self.at.Set(self.G.Vec3d(*map(float, self.b.org[i])))
        g = s['region'][i].tolist()
        self.disc.CreateRadiusAttr(float(r)), self.disc_at.Set(self.G.Vec3d(g[0], g[1], .01))
        for p in self.st.Traverse():
            q = str(p.GetPath())
            if q.startswith(f'/World/envs/env_{i}/EE') and p.IsA(U.Mesh):
                n = p.GetName()
                U.Gprim(p).CreateDisplayColorAttr([(.95, .45, .12) if n.startswith('Finger') and 'Guide' not in n else (.12, .12, .14) if 'Camera' in n or 'IR' in n else (.55, .57, .60)])


# ------------------------------------------------------------------ evaluation of far_eval.rollout, optionally filmed
def run(env, fn, lane=None, on_tick=None, on_end=None):
    """The loop of far_eval.rollout (same resets), until the filmed lane is over."""
    N, dev = env.N, env.device
    env.last_plan = None
    if hasattr(env, 'j_last'):
        del env.j_last
    env.reset(torch.ones(N, dtype=torch.bool, device=dev))
    left, tail = torch.zeros(N, dtype=torch.long, device=dev), None
    if on_tick:
        adv = env.back.advance

        def advance(*a):
            adv(*a)
            on_tick()
        env.back.advance = advance
    try:
        for k in range(env.cfg.max_steps + FE.TAIL):
            _, te, _, info = env.step_plan(fn(env))
            over, left = left == 1, (left - 1).clamp_min(0)
            won = te & (info['reason'] == 1)
            left = torch.where(won & (left == 0) & ~over, FE.TAIL, left)
            m = (te & (left == 0)) | over
            if tail is not None:
                tail -= 1
            elif bool(te[lane]):                                            # shown for one more second, whatever the end was
                tail = FE.TAIL
                on_end(info, lane)
            if tail == 0:
                break
            m[lane] = False
            env.reset(m)
    finally:
        if on_tick:
            env.back.advance = adv


def scenes(k):
    """Lanes for the scenes asked for."""
    ok, d, s, yaw = k['true_success'] > 0, k['i_dist'], k['i_side'].abs() * 180 / math.pi, k['i_yaw'].abs() * 180 / math.pi
    nn = lambda x, v=0.: torch.nan_to_num(x, nan=v)
    turn, slow, vm = nn(k['turn_grasp'], 180.), nn(k['v_min_ir']), k['v_max']
    typical = (k['depth_max'] - k['depth_max'][ok].median()).abs() * 5
    want = {'momentum': turn / 20 - 6 * slow - .5 * vm, 'momentum_2': turn / 20 - 6 * slow - .5 * vm + 5. * (s < 90), 'front': s / 15 + (d - 2.5).abs() + typical, 'side': (s - 90).abs() / 15 + (d - 2.5).abs() + typical, 'behind': (180 - s) / 15 + (d - 3).abs(),
            'from_1m': (d - 1).abs() * 6 + typical, 'from_5m': (5 - d).abs() * 6 + typical, 'fast': -4 * vm + turn / 90, 'faces_away': (180 - yaw) / 15 + (d - 2.5).abs(), 'deep_intrusion': -30 * k['depth_max'], 'shallow_from_behind': 60 * k['depth_max'] + 100. * (s < 135)}
    out = {}
    for q, c in want.items():
        used = torch.zeros_like(ok)
        used[list(out.values())] = True
        out[q] = int((c + 1e3 * ~ok + 1e4 * used).argmin())
    for r in sorted(set(k['reason'][~ok].long().tolist())):                 # one of every kind of failure, the most ordinary one
        m = ~ok & (k['reason'] == r)
        out['fail_' + ('proxy_only' if r == 1 else REASONS[r])] = int(((k['time'] - k['time'][m].median()).abs() + 1e4 * ~m).argmin())
    return out


# ------------------------------------------------------------------ pictures
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='name=<model.pt> or B0 .. B3')
    ap.add_argument('--level', default='L4')
    ap.add_argument('--name', required=True, help='folder below results/videos_isaac; has to be new')
    ap.add_argument('--tag', default='_F1', help='of the file in results/ep to compare with')
    ap.add_argument('--episodes', type=int, default=2048)
    ap.add_argument('--scenes', nargs='*')
    ap.add_argument('--hand', help='D4 before its training (far_pre4.WAYS): via states set by hand, shown as crosses')
    ap.add_argument('--stage7', choices=('D3G', 'D4', 'D4_forced', 'D4_hand', 'D4_one', 'D4_Q', 'D5_E1', 'D5_E2', 'D5_E3', 'G', 'R_A', 'R_B'), help='networks of far_train4 (--run name=<model.pt>): the policy as trained, or D4 made to take a way at the start, or with the way two_along set by hand (diagnosis)')
    ap.add_argument('--lanes', nargs='*', default=[], help='name=episode: these instead of the automatic choice')
    ap.add_argument('--set', nargs='*', default=['depart="front"'])
    a = ap.parse_args()
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import far_check
    label, path = a.run.split('=', 1) if '=' in a.run else (a.run, None)
    out = FE.OUT / 'videos_isaac' / a.name
    if a.stage7:
        import far_train4
        import far_d5
        c = far_d5.settings(a.episodes, 1) if a.stage7 in ('D4_Q', 'D5_E1', 'D5_E2', 'D5_E3', 'G', 'R_A', 'R_B') else far_train4.config(num_envs=a.episodes, **{k: v for k, v in far_train4.STAGE[next((s for s in (8, 9) if f'stage{s}' in str(path)), 7)].items() if k != 'num_envs'})
    else:
        c = FE.cfg_of(label, path, {**LEVELS[a.level], 'num_envs': a.episodes, 'seed': FE.SEED, **parse_set(a.set)})
    if a.hand:
        import far_pre4
        c = far_pre4.settings(num_envs=a.episodes)
    import sim
    back = sim.PhysicsBackend(c, camera=hook)
    far_check.run(back, c)
    assert not out.exists(), f'{out} exists: videos are not overwritten'

    def fresh():
        if a.stage7:
            from far_d4 import GlobalEnv, policy4
            e = __import__('far_flow').env_of(c, back, 1, stay=True) if a.stage7 in ('R_A', 'R_B') else GlobalEnv(c, FE.DEV, back, record=True)
            if a.stage7 in ('D4_Q', 'D5_E1', 'D5_E2', 'D5_E3', 'G', 'R_A', 'R_B'):
                fn = __import__('far_g').film_policy(e, path) if a.stage7 == 'G' else __import__('far_flow').film_policy(e, path, a.stage7 == 'R_B') if a.stage7 in ('R_A', 'R_B') else far_d5.film_policy(e, a.stage7.replace('D5_', ''))
                e.gen.manual_seed(FE.SEED), torch.manual_seed(0)
                return e, fn
            net = far_train4.networks(e, c, a.stage7.split('_')[0], path, 1.)[0].actor.eval()
            e.gen.manual_seed(FE.SEED)
            if a.stage7 == 'D4_hand':
                from far_pre4 import hand
                return e, policy4(net, choose=hand(angle=75., gap=.12, along=45.))
            if a.stage7 == 'D4_one':
                return e, far_train4.act_fn(net, 'D4', force=far_train4.ONE)
            return e, policy4(net, choose=far_train4.always_a_way(net)) if a.stage7 == 'D4_forced' else far_train4.act_fn(net, a.stage7)
        if a.hand:
            return far_pre4.ready(c, back, a.hand)
        e = FarEnv(c, FE.DEV, back, record=True)
        e.gen.manual_seed(FE.SEED)
        return e, FE.method(e, label, path)
    # first pass: which episodes, and where they go
    env, fn = fresh()
    P, adv = [], back.advance
    back.advance = lambda *x: (adv(*x), P.append(back.p.clone()))[0]
    with torch.inference_mode():
        k = FE.rollout(env, fn)
    back.advance = adv
    P = torch.stack(P, 1)
    ref = FE.EP / f'{a.level}_{label}{a.tag}.pt'
    ref = torch.load(ref, weights_only=False)['k'] if ref.exists() else None
    lanes = {q: i for q, i in scenes(k).items() if not a.scenes or q in a.scenes} if not a.lanes else {x.split('=')[0]: int(x.split('=')[1]) for x in a.lanes}
    print('RES', lanes, flush=True)
    out.mkdir(parents=True)
    stage, font = Stage(back), {n: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', n) for n in (22, 30)}
    log = dict(run=run_info(), policy=path or label, via_states=f'{a.hand}: set by hand (diagnosis), D4 is not trained' if a.hand else {'D4': 'chosen by the policy', 'D4_forced': 'numbers of the policy, but a way forced at the start (diagnosis)', 'D4_hand': 'set by hand (diagnosis), weights of the trained D4', 'D4_Q': 'kind by Q(s, kind) of D4', 'G': 'chosen by the policy (stage 12, far_g.py)', 'R_A': 'chosen by the policy (stage 13, far_flow.py), usual first decision', 'R_B': 'chosen by the policy (stage 13, far_flow.py), wide first decision', 'D5_E1': 'candidate chosen by the evaluator E1', 'D5_E2': 'candidate chosen by the evaluator E2', 'D5_E3': 'candidate chosen by the evaluator E3 (stage 11)', 'D4_one': 'one via state forced at the first decision, its numbers by the policy (diagnosis)'}.get(a.stage7), level=a.level, seed=FE.SEED, episodes=a.episodes, conditions=asdict(c), fps=round(1 / (EVERY * c.tick)), size=[W, H], speed='real time', filmed='live PhysX state, one rollout of all environments per scene; drawn afterwards: text, path, markers', scenes={})
    for name, i in lanes.items():
        t0 = time.time()
        env, fn = fresh()
        n = int(round(float(k['time'][i]) / c.tick))
        org = back.org[i].cpu().numpy()
        S = {}

        def begin():
            s = {q: x[i].cpu().numpy() for q, x in env.scene.items()}
            stage.show(i, env.scene, c.region_r)
            co, si = math.cos(s['tyaw']), math.sin(s['tyaw'])
            tab = np.array([[x * s['half'][0], y * s['half'][1]] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) @ np.array([[co, si], [-si, co]]) + s['centre']
            way = P[i, :n:10, :3].cpu().numpy()
            pts = np.concatenate((way, np.c_[tab, np.full(4, s['top'])], [[*s['region'], s['top']]]))
            ob = s['obj'][:2]
            j = max(int(round(float(k['t_ir'][i]) / c.tick)) - 1, 0) or n - 1
            appr = P[i, j, :2].cpu().numpy() - P[i, max(j - 40, 0), :2].cpu().numpy()      # approach over the last 0.4 s: side views look across it
            appr = appr / max(np.linalg.norm(appr), 1e-6)
            far = pts[:, :2] - pts[:, :2].mean(0)
            w = np.linalg.svd(far)[2][0]                                    # long axis of the path: horizontal in the pictures
            nrm = np.array([-w[1], w[0]])
            S['view'] = {'oblique': fit(pts, [*(nrm * .8), .75]), 'top': fit(pts, [0, 0, 1.], up=(*nrm, 0.))}
            S['side'] = np.array([*(np.array([-appr[1], appr[0]]) * .62 - appr * .38), .52])
            S.update(scene=s, trail=[], speed=[], mark={}, end=None, info=None, n=0, start=True)
            S['w'] = {v: imageio.get_writer(out / f'{name}_{v}.mp4', fps=log['fps'], codec='libx264', macro_block_size=8, ffmpeg_params=['-crf', '19', '-preset', 'veryfast']) for v in VIEWS}

        def pose(v, eye, R):
            from isaaclab.utils.math import quat_from_matrix
            back.camera[v].set_world_poses(torch.tensor(eye + org, dtype=torch.float32, device=FE.DEV)[None], quat_from_matrix(torch.tensor(R, dtype=torch.float32, device=FE.DEV)[None]), convention='opengl')

        def shoot():
            if not S:
                begin()
            p, v = back.p[i].cpu().numpy(), back.v[i].cpu().numpy()
            st, sp = int(env.grip.state[i]), float(np.linalg.norm(v[:2]))
            S['trail'].append(p[:3].copy()), S['speed'].append(sp)
            S['n'] += 1
            for q, m in (('IR', st >= CLOSING), ('hold', st == HOLDING)):
                if m and q not in S['mark']:
                    S['mark'][q] = p[:3].copy()
            if S['n'] % EVERY:
                return
            eye = p[:3] + .85 * S['side'] / np.linalg.norm(S['side'])
            S['view']['follow'] = (eye, look(eye, p[:3]))
            for q in (VIEWS if S['start'] else ('follow',)):
                pose(q, *S['view'][q])
            for _ in range(12 if S['start'] else 1):
                back.sim.render()
            S['start'] = False
            depth = float((-env.map.sdf(env.points(back.p, back.q)[..., :2])).amax(-1)[i].clamp_min(0))
            S['deep'] = max(S.get('deep', 0.), depth)
            for q in VIEWS:
                cam = back.camera[q]
                cam.update(EVERY * c.tick, force_recompute=True)
                img = Image.fromarray(cam.data.output['rgb'][0, ..., :3].cpu().numpy().astype('uint8'))
                S.setdefault('first', {}).setdefault(q, img.copy())
                paint(img, q, p, v, st, sp, depth)
                S['w'][q].append_data(np.asarray(img))
                S.setdefault('last', {})[q] = img
                if S['mark'].get('hold') is not None and q not in S.setdefault('still', {}):
                    S['still'][q] = img

        def paint(img, q, p, v, st, sp, depth):
            eye, R = S['view'][q]
            dr = ImageDraw.Draw(img, 'RGBA')
            tr = np.array(S['trail'][::4] + [p[:3]])
            u, d = project(tr, eye, R)
            fastest = max(float(k['v_max'][i]), .1)
            for x, y, d1, d2, s_ in zip(u, u[1:], d, d[1:], S['speed'][::4]):
                if min(d1, d2) > .15 and max(abs(x).max(), abs(y).max()) < 6000:
                    f = min(s_ / fastest, 1.)
                    dr.line([*x, *y], fill=(int(40 + 215 * f), int(110 + 40 * f), int(230 - 200 * f), 210), width=4)
            for m, col in (('IR', (255, 210, 0)), ('hold', (30, 200, 120))):
                if m in S['mark']:
                    (x, y), = project(S['mark'][m][None], eye, R)[0]
                    dr.ellipse([x - 8, y - 8, x + 8, y + 8], outline=col, width=4)
                    dr.text((x + 12, y - 28 if m == 'IR' else y + 6), m, font=font[22], fill=col)
            if getattr(env, 'via_on', None) is not None and bool(env.via_on[i]):
                for n_ in range(int(env.via_i[i]), int(env.via_n[i])):
                    w_ = np.array([*env.via_p[i, n_].cpu().numpy(), p[2]])
                    (a_, b_), dd = project(np.stack((w_, w_ + .4 * np.array([*env.via_v[i, n_].cpu().numpy(), 0.]))), eye, R)
                    if dd.min() > .1:
                        dr.line([a_[0] - 14, a_[1], a_[0] + 14, a_[1]], fill=(160, 60, 220, 255), width=5), dr.line([a_[0], a_[1] - 14, a_[0], a_[1] + 14], fill=(160, 60, 220, 255), width=5)
                        dr.line([*a_, *b_], fill=(160, 60, 220, 160), width=3)
            t2 = p[:3] + np.array([v[0], v[1], v[2]]) * (.4 if q != 'follow' else .15)
            (a_, b_), dd = project(np.stack((p[:3], t2)), eye, R)
            if dd.min() > .1:
                dr.line([*a_, *b_], fill=(225, 40, 40, 255), width=6)
                dr.ellipse([b_[0] - 7, b_[1] - 7, b_[0] + 7, b_[1] + 7], fill=(225, 40, 40, 255))
            lines = [f"{label}  {a.level}  episode {i}  seed {FE.SEED}   {name}", f"t {S['n'] * c.tick:5.2f} s   speed {sp:4.2f} m/s   {('OPEN', 'CLOSING', 'HOLDING')[st]:8s}  {'' if st == HOLDING else 'IR blocked' if bool(env.ir[i]) else 'IR clear'}", f"intrusion {100 * depth:4.1f} cm  (largest {100 * S['deep']:4.1f})"]
            if S['info'] is not None:
                lines.append(S['info'])
            dr.rectangle([0, 0, 1010, 26 + 38 * len(lines)], fill=(0, 0, 0, 130))
            for j, x in enumerate(lines):
                dr.text((18, 12 + 38 * j), x, font=font[30 if j else 22], fill=(255, 255, 255))
            dr.rectangle([0, H - 48, 1270 + 620 * bool(a.hand), H], fill=(0, 0, 0, 130))
            dr.text((18, H - 38), 'Isaac Sim, live physics, real time. Line: path so far (blue slow, orange fast), red: velocity' + (', purple: via states held (set by hand)' if a.hand else ''), font=font[22], fill=(255, 255, 255))

        def ended(info, lane):
            r = int(info['reason'][lane])
            S['end'] = dict(reason=REASONS[r], time=round(float(env.t[lane]), 3))
            S['info'] = f"episode over: {REASONS[r]}" + ('' if r != 1 else '' if k['true_success'][lane] > 0 else ' (sensors only, not confirmed)')
        with torch.inference_mode():
            run(env, fn, i, shoot, ended)
        for w in S['w'].values():
            w.close()
        panel(out / f'{name}.png', S['still'] if 'still' in S else S['last'], S['last'], S['speed'], S['trail'], c.tick, name)
        same = S['end']['reason'] == REASONS[int(k['reason'][i])] and abs(S['end']['time'] - float(k['time'][i])) < .051
        num = lambda q: None if float(k[q][i]) != float(k[q][i]) else round(float(k[q][i]), 4)
        log['scenes'][name] = dict(episode=i, true_success=bool(k['true_success'][i] > 0), filmed=S['end'], evaluated=dict(reason=REASONS[int(k['reason'][i])], time=round(float(k['time'][i]), 3)), same_outcome=same,
                                   same_as_common_evaluation=None if ref is None else bool(ref['true_success'][i] == k['true_success'][i] and abs(float(ref['time'][i] - k['time'][i])) < .051), start=dict(distance=num('i_dist'), direction_deg=round(float(k['i_side'][i]) * 180 / math.pi, 1), yaw_error_deg=round(float(k['i_yaw'][i]) * 180 / math.pi, 1), speed_limit=num('i_v_lim')),
                                   v_max=num('v_max'), v_at_ir=num('v_at_ir'), v_at_hold=num('v_at_hold'), v_min_around_ir=num('v_min_ir'), turn_over_grasp_deg=num('turn_grasp'), depth_max=num('depth_max'), jerk_int=num('jerk_int'), slip_mm=round(1000 * float(k['slip_hold'][i]), 2))
        json.dump(log, open(out / 'videos.json', 'w'), indent=1)
        print('RES', name, i, log['scenes'][name]['filmed'], 'same outcome', same, round(time.time() - t0), 's', flush=True)
    FE.leave()


def panel(path, still, last, speed, trail, dt, name):
    """One picture per scene: the three views at the hold, the oblique view at the end, speed and direction of travel over time."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(2, 3, figsize=(19, 8.2))
    for q, (x, t) in zip(ax.flat, ((still['follow'], 'follow, at the hold'), (still['oblique'], 'oblique, at the hold'), (still['top'], 'top, at the hold'), (last['oblique'], 'oblique, end'))):
        q.imshow(x), q.set_title(t, fontsize=9), q.axis('off')
    t, p = np.arange(len(speed)) * dt, np.array(trail)
    ax[1, 1].plot(t, speed, color='#257de0'), ax[1, 1].set(title='horizontal speed [m/s]', xlabel='s', ylim=(0, None))
    v = (p[10:, :2] - p[:-10, :2]) / (10 * dt)
    h = np.degrees(np.unwrap(np.arctan2(v[:, 1], v[:, 0])))
    h[np.linalg.norm(v, axis=1) < .05] = np.nan
    ax[1, 2].plot(t[5:5 + len(h)], h, color='#f47230'), ax[1, 2].set(title='direction of travel [deg] (none below 0.05 m/s)', xlabel='s')
    fig.suptitle(name, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


if __name__ == '__main__':
    main()
