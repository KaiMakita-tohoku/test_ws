"""Evaluation videos: one frame per replanning step with the predicted trajectory of that step."""
from dataclasses import replace

import numpy as np
import torch

from .env import REASONS, EETrajectoryEnv
from .geometry import FAR, rotate, transform


@torch.no_grad()
def rollout(cfg, act, device, seed, **override):
    """One episode in a 1-lane environment; returns the scene and per-step frames (CPU numpy)."""
    ecfg = replace(cfg, num_envs=1, **override).check()
    env = EETrajectoryEnv(ecfg, device, seed=seed, record_metrics=True)
    np_ = lambda x: x.detach().cpu().numpy()
    scene = dict(obstacles=np_(env.obstacles[0]), tables=np_(env.tables[0]), object=np_(env.object[0]),
                 goal=np_(env.goal[0]), grip=np_(env.grip), object_size=ecfg.object_size)
    obs = env.observe()
    frames = []
    for k in range(ecfg.max_steps):
        pose, vel = env.pose[0].clone(), env.vel[0].clone()
        rays = env.sense(env.pose)[0]
        lidar = None
        if ecfg.sensor == 'base':
            o, d, r = env.lidar()
            lidar = dict(base=np_(env.base[0]), origin=np_(o[0]), dirs=np_(d[0]), ranges=np_(r[0]))
            if ecfg.camera:
                lidar['camera'] = np_(env.camera()[0])
        obs, _, term, trunc, info = env.step(act(env, obs))
        plan = info['plan']
        frames.append(dict(time=k * ecfg.replan, pose=np_(pose), speed=float(vel[:2].norm()), omega=float(vel[2]),
                           rays=np_(rays), reference=np_(plan['reference'][0]), plan=np_(plan['position'][0]),
                           executed=np_(plan['position'][0, :env.M]), reason=REASONS[int(info['reason'][0])],
                           end_pose=np_(info['pose'][0]), lidar=lidar))
        if bool((term | trunc)[0]):
            break
    metrics = dict(zip(env.metric_names, info['metrics'][0].tolist()))
    return dict(scene=scene, frames=frames, outcome=frames[-1]['reason'], cfg=ecfg, ray_dirs=np_(env.ray_dirs),
                metrics=metrics, base_shape=np_(env.base_shape))


def _poly(ax, P, **kw):
    from matplotlib.patches import Polygon
    if np.abs(P).max() < FAR / 2:
        ax.add_patch(Polygon(P, closed=True, **kw))


def write_video(ep, path, fps=None, dpi=90):
    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg, sc, frames = ep['cfg'], ep['scene'], ep['frames']
    path_xy = np.array([f['pose'][:2] for f in frames] + [frames[-1]['end_pose'][:2]])
    pts = [path_xy, sc['goal'][None, :2]] + [p for p in sc['obstacles'] if np.abs(p).max() < FAR / 2]
    pts += [f['lidar']['base'][None, :2] for f in frames if f.get('lidar') is not None]
    allp = np.concatenate([np.asarray(p).reshape(-1, 2) for p in pts])
    lo, hi = allp.min(0) - 0.4, allp.max(0) + 0.4
    span = max(hi - lo)
    mid = (lo + hi) / 2
    lo, hi = mid - span / 2, mid + span / 2
    fig, ax = plt.subplots(figsize=(7, 7))
    writer = imageio.get_writer(str(path), fps=fps or round(1 / cfg.replan), macro_block_size=1)
    grip = sc['grip']
    try:
        for i, f in enumerate(frames + [None]):
            last = f is None
            f = frames[-1] if last else f
            pose = f['end_pose'] if last else f['pose']
            ax.clear()
            for P in sc['tables']:
                _poly(ax, P, facecolor='tan', alpha=.35, edgecolor='peru')
            for P in sc['obstacles']:
                _poly(ax, P, facecolor='dimgray', edgecolor='black')
            o = sc['object']
            h = sc['object_size'] / 2
            box = np.array([[-h, -h], [h, -h], [h, h], [-h, h]])
            _poly(ax, box @ np.array([[np.cos(o[2]), np.sin(o[2])], [-np.sin(o[2]), np.cos(o[2])]]) + o[:2],
                  facecolor='firebrick')
            g = sc['goal']
            for part in grip:
                _poly(ax, transform(torch.tensor(g), torch.tensor(part)).numpy(), facecolor='none',
                      edgecolor='green', linestyle='--')
            ax.plot(*g[:2], 'g+', ms=12)
            # base LiDAR (sensor 'base'): base footprint, its rays and hit points
            if not last and f.get('lidar') is not None:
                L = f['lidar']
                _poly(ax, transform(torch.tensor(L['base']), torch.tensor(ep['base_shape'])).numpy(),
                      facecolor='khaki', edgecolor='olive', alpha=.7)
                ax.plot(*L['origin'], 'o', color='olive', ms=4)
                hit = L['ranges'] < cfg.lidar_range - 1e-6
                ends = L['origin'] + L['dirs'] * L['ranges'][:, None]
                for e in ends[~hit][::6]:
                    ax.plot([L['origin'][0], e[0]], [L['origin'][1], e[1]], color='olivedrab', lw=.4, alpha=.15)
                ax.plot(*ends[hit].T, '.', color='orangered', ms=3, label='base LiDAR hits')
            # wrist camera field; solid when the object's box is detected
            if not last and f.get('lidar') is not None and 'camera' in f['lidar']:
                vis = f['lidar']['camera'][0] > 0.5
                ends = [pose[:2] + cfg.camera_range * np.array([np.cos(pose[2] + s * cfg.camera_fov / 2),
                                                                np.sin(pose[2] + s * cfg.camera_fov / 2)])
                        for s in (-1, 1)]
                ax.fill([pose[0], ends[0][0], ends[1][0]], [pose[1], ends[0][1], ends[1][1]],
                        color='limegreen' if vis else 'gray', alpha=.18 if vis else .06,
                        label='camera: object seen' if vis else 'camera field')
            # observation around the EE (sector distances)
            if not last:
                d = f['rays']
                dirs = rotate(torch.tensor(pose[2]), torch.tensor(ep['ray_dirs'])).numpy()
                hit = d < cfg.ray_range - 1e-6
                if cfg.sensor == 'base':        # no sensor at the EE: mark the observed nearest point per sector
                    ends = pose[:2] + dirs[hit] * d[hit][:, None]
                    ax.plot(*ends.T, 'x', color='purple', ms=5, mew=1.2,
                            label='observed: nearest per EE sector (from base LiDAR)')
                else:                           # sensor 'ee': the virtual rays really start at the EE
                    for r, u, h in zip(d, dirs, hit):
                        end = pose[:2] + u * r
                        ax.plot([pose[0], end[0]], [pose[1], end[1]], color='red' if h else 'lightsteelblue',
                                lw=.6, alpha=.8 if h else .35)
            k = i if not last else len(frames)
            ax.plot(*path_xy[:k + 1].T, color='navy', lw=1.5, label='executed')
            if not last:
                ax.plot(*f['reference'][:, :2].T, color='orange', ls=':', lw=1.2, label='reference (actor)')
                ax.plot(*f['plan'][:, :2].T, color='darkorange', lw=1.5, label='predicted (feasible)')
                ax.plot(*f['executed'][:, :2].T, color='magenta', lw=2.5, label='executed part')
            for part in grip:
                _poly(ax, transform(torch.tensor(pose), torch.tensor(part)).numpy(), facecolor='royalblue',
                      edgecolor='black')
            status = f['reason'] if last else 'running'
            ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect='equal',
                   title=f"t={f['time'] + (cfg.replan if last else 0):.1f}s  |v|={f['speed']:.2f} m/s  "
                         f"w={f['omega']:+.2f} rad/s  {status}")
            ax.legend(loc='upper right', fontsize=7)
            fig.canvas.draw()
            img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
            for _ in range(5 if last else 1):
                writer.append_data(img)
    finally:
        writer.close()
        plt.close(fig)


def find_episodes(cfg, act, device, wanted, seeds, **override):
    """Roll out seeds in order and keep the first episode of each wanted outcome (dict outcome -> count)."""
    need = dict(wanted)
    out = []
    for s in seeds:
        ep = rollout(cfg, act, device, s, **override)
        if need.get(ep['outcome'], 0) > 0:
            need[ep['outcome']] -= 1
            ep['seed'] = s
            out.append(ep)
        if not any(need.values()):
            break
    return out
