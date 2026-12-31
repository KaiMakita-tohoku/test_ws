"""Pictures of Isaac Sim from the records of verify.py: python -m ee_field_rl.film3d -> results/videos/3d_<name>.mp4, results/films.json. The recorded states (gripper, fingers, object) are written into the simulator and drawn; no trial is run again. A quarter of real time around the grasp, else real time."""
import json
import math

import torch

from ee_grasp_field import sim as S

from . import config as F
from . import physics as PH
from .verify import CASES, N, motions

import gripper as G
import pose as P

DEV, D = F.DEV, math.pi / 180


def choose():
    """The motion nearest to the middle of its group, not the prettiest. -> name, case, lane, seconds before the beam and after it"""
    from .verify_report import Case
    s, plan, v1 = motions()
    v1 = v1.to(DEV)
    al, pg, d = plan['alpha'].abs() / D, plan['grasp'][:, 4] / D, s['d']
    out = []
    z = Case('D', s, plan)
    v = z.j['v_hold']
    ok = z.true & z.j['held_after'].bool() & (z.j['slowest'] >= .2) & (z.j['turn'] <= 90)
    x = torch.stack((al / 20, pg / 10, v / .3, d / .005), 1)

    def mid(m):
        i = m.nonzero()[:, 0]
        return int(i[(x[i] - x[i].median(0).values).square().sum(1).argmin()])
    out += [('V0_usual', 'D', mid(ok & ~v1)), ('V1_travel_35_deg_beside_the_yaw', 'D', mid(ok & v1 & (al > 35) & (v > .7))), ('V1_pitch_over_20_deg', 'D', mid(ok & v1 & (pg > 20) & (al < 15))), ('V1_fast_over_1.2_m_s', 'D', mid(ok & v1 & (v > 1.2)))]
    end = z.O['obj'][torch.arange(N, device=DEV), z.end - 1, 2] - s['top']
    fell = (z.dropped & (end < 0)).nonzero()[:, 0]
    out.append(('really_dropped', 'D', int(fell[0])))
    del z
    a = Case('A', s, plan)
    out.append(('judged_as_lost_but_held_1000_Hz', 'A', mid(a.true & ~a.j['held_after'].bool() & v1)))
    return s, plan, out


def main():
    s, plan, items = choose()
    torch.cuda.empty_cache()
    Z = {c: torch.load(F.CACHE / f'verify_{c}.pt', weights_only=False) for c in {c for _, c, _ in items}}
    cpu = {k: v.cpu() if torch.is_tensor(v) and v.dim() and len(v) == N else v for k, v in s.items()}
    draw([(name, Z[c]['series'], Z[c]['judged'], cpu, plan['ticks'].cpu(), plan['alpha'].cpu(), None, lane) for name, c, lane in items], F.RESULTS / 'films.json')


def draw(items, out):
    """items: name, series of the lanes, judged, scene, ticks, alpha, _, lane. Writes videos/3d_<name>.mp4 and what is seen to `out`."""
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from isaaclab.utils.math import quat_from_matrix
    import far_film as FF
    q = {k: torch.stack([x[3][k][x[-1]] for x in items]).to(DEV) for k in ('half', 'thick', 'd', 'h', 'm', 'top', 'centre', 'tyaw', 'obj', 'region', 'p0')}
    m = len(items)
    b, cfg = PH.make(F.GRIP, m, {k: q[k] for k in ('half', 'thick', 'd', 'h', 'm')}, 61, 4., camera=FF.hook)
    stage, font, log = FF.Stage(b), ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 24), {}
    b.reset(torch.ones(m, dtype=torch.bool, device=DEV), torch.nn.functional.pad(q['p0'], (0, 1)), torch.zeros(m, 5, device=DEV), q)
    (F.RESULTS / 'videos').mkdir(exist_ok=True)
    ids = lambda n: torch.tensor([n], device=DEV)
    for n, (name, series, judged, s, ends, alpha, _, lane) in enumerate(items):
        r, j = {k: v[lane] for k, v in series.items() if torch.is_tensor(v)}, {k: v[lane] for k, v in judged.items()}
        beam, end = int(j['beam']), int(ends[lane])
        held = (r['held'] if 'held' in r else r['ok'] & r['last']).tolist()
        fall = next((t for t in range(int(j['shut']) + 5, end) if float(r['obj'][t, 2]) < float(s['top'][lane]) - .02), None)
        stop = min(end + 50, fall + 50 if fall else beam + 330)
        ticks = [*range(max(beam - 90, 0), beam - 25, 4), *range(beam - 25, beam + 35), *range(beam + 35, stop, 4)]
        stage.show(n, q, .15)
        org, w = b.org[n].cpu().numpy(), imageio.get_writer(F.RESULTS / f'videos/3d_{name}.mp4', fps=25, codec='libx264', macro_block_size=8, ffmpeg_params=['-crf', '20', '-preset', 'veryfast'])
        head, first = float(torch.atan2(r['v'][beam, 1].float(), r['v'][beam, 0].float())), True
        # on the side from which the object is not hidden by the board: across the travel, a little from the front
        R_ = np.array([math.cos(head) * .45 - math.sin(head), math.sin(head) * .45 + math.cos(head), .62])
        for t in ticks:
            p, f = r['p'][t].to(DEV), r['q'][t].float().to(DEV)
            jp = torch.cat((p, f))[None]
            H = P.matrix(p[3:4], p[4:5])[0]
            ax = H @ r['ax'][t].float().to(DEV)
            ax = ax / ax.norm()
            e = torch.linalg.cross(torch.tensor([0., 0., 1.], device=DEV), ax)
            u = torch.cat((e, (1 + ax[2:3]).clamp_min(1e-4)))
            pose = torch.cat((r['obj'][t].to(DEV) + b.org[n], u / u.norm()))[None]
            for x, y in ((b.robot.write_joint_position_to_sim_index, dict(position=jp, joint_ids=b.jid)), (b.robot.write_joint_velocity_to_sim_index, dict(velocity=0 * jp, joint_ids=b.jid)), (b.object.write_root_pose_to_sim_index, dict(root_pose=pose)), (b.object.write_root_velocity_to_sim_index, dict(root_velocity=torch.zeros(1, 6, device=DEV)))):
                x(**y, env_ids=ids(n))
            b.robot.set_joint_position_target_index(target=jp.expand(m, -1), joint_ids=b.jid)
            b.scene.write_data_to_sim()
            b.sim.step(render=False)
            b.scene.update(b.dt)
            at = p[:3].cpu().numpy()
            eye = at + .62 * R_ / np.linalg.norm(R_)
            b.camera['oblique'].set_world_poses(torch.tensor(eye + org, dtype=torch.float32, device=DEV)[None], quat_from_matrix(torch.tensor(FF.look(eye, at), dtype=torch.float32, device=DEV)[None]), convention='opengl')
            for _ in range(12 if first else 1):
                b.sim.render()
            first = False
            cam = b.camera['oblique']
            cam.update(.02, force_recompute=True)
            im = Image.fromarray(cam.data.output['rgb'][0, ..., :3].cpu().numpy().astype('uint8'))
            g = ImageDraw.Draw(im, 'RGBA')
            g.rectangle((0, 0, im.width, 76), fill=(0, 0, 0, 150))
            g.text((14, 6), f'{name.replace("_", " ")}   {1000 * float(s["d"][lane]):.0f} mm   recorded physics, drawn again', font=font, fill=(255, 255, 255))
            state = ('OPEN', 'CLOSING', 'CLOSED')[int(r['state'][t])]
            g.text((14, 38), f'beam {(t - beam) * .01:+5.2f} s  {float(r["v"][t, :2].float().norm()):4.2f} m/s  pitch {float(p[4]) / D:+3.0f} deg  {state}  judged held: {"yes" if held[t] else "no"}{"   slow motion" if beam - 25 <= t < beam + 35 else ""}', font=font, fill=(255, 255, 255) if held[t] or t < int(j['shut']) else (255, 150, 90))
            w.append_data(np.asarray(im))
        w.close()
        log[name] = dict(lane=lane, diameter_mm=round(1000 * float(s['d'][lane])), alpha_deg=round(float(alpha[lane]) / D, 1), pitch_deg=round(float(r['p'][beam, 4]) / D, 1), v_hold=round(float(j['v_hold']), 2), strict=bool(j['held_after']), pictures=len(ticks))
        print('FILM', name, log[name], flush=True)
    json.dump(log, open(out, 'w'), indent=1)


if __name__ == '__main__':
    import time
    from .check import note
    t0 = time.time()
    main()
    note('films of Isaac Sim from records', 0, t0)
    S.leave()
