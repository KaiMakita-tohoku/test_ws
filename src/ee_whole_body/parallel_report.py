"""Results of parallel.py -> results/parallel.json, results/figures/parallel.png"""
import json
import math

import torch

from . import HERE
from . import parallel as A

D = math.pi / 180
CLOSE = .35                                                                 # s that the hand must keep its way past the object: 0.1 s before the beam to the hold (0.19 .. 0.34 s behind the beam, method C)


def report():
    G, C, S, W = (torch.load(HERE / f'cache/parallel_{n}.pt', weights_only=False) for n in ('poses', 'carry', 'speed', 'window'))
    conds, yaws = list(A.CONDS), torch.tensor(A.YAWS)
    fold = lambda y: (y + 180) % 360 - 180
    out = dict(note=A.__doc__, library=A.LIBRARY, tcp_above_the_board_m=[round(v, 3) for v in G['above']], grasp_height={}, carry_height={})
    for name, X, dep in (('grasp_height', G, A.DEPTHS), ('carry_height', C, A.CARRY)):
        c = X['count'] > 0
        for a, p in enumerate(A.PITCHES):
            use = [k for k, v in enumerate(dep) if (.1 <= v <= .2) or name == 'carry_height']
            r = out[name][str(p)] = dict(yaws_with_a_pose={q: round(float(c[a][:, use][..., i].float().mean()), 3) for i, q in enumerate(conds)}, by_depth_parallel={str(v): round(float(c[a, :, k, :, 0].float().mean()), 2) for k, v in enumerate(dep)}, share_of_the_poses_that_fit={q: round(float(X['share'][a][:, use][..., i].mean()), 3) for i, q in enumerate(conds)})
            w = [int(y) for k, y in enumerate(yaws) if float(c[a][:, use][:, :, k, 0].float().mean()) >= .5]
            r['yaws_with_a_pose_in_half_of_the_cases_parallel'] = [min(w), max(w)] if w else None
            for i, q in ((0, 'P00'), (3, 'free')):
                m = c[a][:, use][..., i]
                if m.any():
                    r[f'joint_margin_rad_{q}'] = round(float(X['limit'][a][:, use][..., i][m].median()), 2)
                    r[f'most_room_of_each_part_cm_{q}'] = {n: round(100 * float(v), 1) for n, v in zip(X['parts_names'], X['parts'][a][:, use][..., i, :][m].median(0).values)}
                    b = X['base'][a][:, use][..., i, :][m]
                    r[f'axle_from_the_edge_m_{q}'] = [round(float(b[:, 0].median()), 2), round(float(b[:, 1].median()), 2)]
    k, s = S['kept'], S['speed']
    names = ('with the travel', 'against the travel', 'into the table', 'out of the table', 'where the fingers point')
    out['speed_of_the_hand'] = {}
    for a, p in enumerate(A.PITCHES):
        for i, q in ((0, 'P00'), (1, 'P15'), (3, 'free')):
            m = (k[:, 0] == a) & (k[:, 3] == i)
            if int(m.sum()) >= 20:
                out['speed_of_the_hand'][f'{p} {q}'] = dict(poses=int(m.sum()), base={str(v): dict({n: round(float(s[m, j, e].clamp_min(0).median()), 2) for e, n in enumerate(names)}, half_a_m_s_where_the_fingers_point=round(float((s[m, j, 5] < 1).float().mean()), 2), share_of_the_joint_speeds_it_needs=round(float(s[m, j, 5].median()), 2)) for j, v in enumerate(A.SPEEDS)})
    L = W['length'].amax(-1)                                                 # best distance from the edge
    out['window'] = dict(note='length [m] over which a base that drives straight and exactly parallel can keep the pose of the hand (best distance from the edge; lower bound: 12 beginnings per place)', by_pitch={str(p): {str(y): round(float(L[a, :, :, e].amax(-1).mean()), 2) for e, y in enumerate(W['yaw'])} for a, p in enumerate(W['pitch'])})
    # travel along +y: a hand of yaw y (0 = into the table) moves with cos(y - 90) of its speed with the base
    fast = {}
    for a, p in enumerate(W['pitch']):
        for u in (.5, .75, 1., 1.5):
            v = []
            for e, y in enumerate(W['yaw']):
                for f, h in enumerate((90, -90)):
                    q = L[a, :, :, e, f]
                    v.append(torch.where(q > 0, u * math.cos((y - h) * D) + q / CLOSE, 0.).mean().item())
            b = max(range(len(v)), key=lambda z: v[z])
            fast[f'pitch {p}, hand {u} m/s'] = dict(fastest_base_m_s=round(v[b], 2), yaw_against_the_travel_deg=int(abs(fold(W['yaw'][b // 2] - (90, -90)[b % 2]))), straight_in=round(max(v[2 * W['yaw'].index(0)], v[2 * W['yaw'].index(0) + 1]), 2))
    out['fastest_parallel_base_estimated'] = dict(note=f'the hand goes on at its speed for {CLOSE} s while the base passes: |V - u cos| x {CLOSE} s = length of the window; mean over depths and heights; estimate, not simulated', rows=fast)
    json.dump(out, open(HERE / 'results/parallel.json', 'w'), indent=1)
    for q in ('grasp_height', 'carry_height'):
        for p, r in out[q].items():
            print(q[:5], p, r['yaws_with_a_pose'], r['yaws_with_a_pose_in_half_of_the_cases_parallel'], r.get('joint_margin_rad_P00'), r.get('axle_from_the_edge_m_P00'), {n: v for n, v in r.get('most_room_of_each_part_cm_P00', {}).items() if n in ('base', 'shoulder', 'upper_arm', 'elbow', 'wrist', 'forearm', 'gripper', 'camera')})
    print(json.dumps(fast, indent=0))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list('b', ('#f4f8fd', '#9ec5f4', '#2a78d6', '#0d366b'))
    fig, ax = plt.subplots(2, 2, figsize=(14, 9.4))
    use = [1, 2, 3]
    for z, X, u, h in ((ax[0, 0], G, use, 'Grasp height, object 0.10 - 0.20 m behind the edge'), (ax[0, 1], C, list(range(len(A.CARRY))), 'On the way (20 cm above the board), -0.30 .. 0.35 m')):
        v = (X['count'][:, :, u, :, 0] > 0).float().mean((1, 2))
        im = z.imshow(v, origin='lower', aspect='auto', cmap=cm, vmin=0, vmax=1, extent=(-187.5, 172.5, -32.5, 32.5))
        z.set_title(h + '\nbase parallel to the edge: share of cases with a whole-body pose', fontsize=10), z.set_xlabel('yaw of the gripper against "straight into the table" [deg]'), z.set_ylabel('pitch [deg], + = finger tips down'), fig.colorbar(im, ax=z)
    z = ax[1, 0]
    for p, col in ((0, '#6b7280'), (10, '#2a78d6'), (30, '#eb6834')):
        z.plot(W['yaw'], L[W['pitch'].index(p)].amax(-1).mean((0, 1)), color=col, lw=2, marker='o', label=f'pitch {p} deg')
    z.set_title('Base passes straight and parallel: length over which\nthe hand can keep its pose in the world [m]', fontsize=10), z.set_xlabel('yaw of the gripper against "straight into the table" [deg]'), z.legend(frameon=False), z.set_ylim(0, None), z.set_xlim(-120, 120)
    z = ax[1, 1]
    for p, col in ((0, '#6b7280'), (10, '#2a78d6'), (20, '#1baf7a')):
        m = (k[:, 0] == A.PITCHES.index(p)) & (k[:, 3] == 0)
        z.plot(A.SPEEDS, [float((s[m, j, 5] < 1).float().mean()) for j in range(5)], color=col, lw=2, marker='o', label=f'pitch {p} deg')
    z.set_title('Share of the parallel poses whose joints can move the hand\n0.5 m/s where the fingers point', fontsize=10), z.set_xlabel('speed of the base along the edge [m/s]'), z.set_ylim(0, 1.05), z.legend(frameon=False)
    for z in ax[1]:
        z.spines[['top', 'right']].set_visible(False), z.grid(alpha=.25)
    fig.tight_layout(), fig.savefig(HERE / 'results/figures/parallel.png', dpi=110)
