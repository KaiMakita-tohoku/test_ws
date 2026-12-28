"""Step 7: how fast the TCP can move at whole-body grasps that exist (cache/table_edge.pt). -> results/speed.json

  V_EE = J_b (v, omega) + J_a qd + J_s sd   with v, omega, qd (elbow motors!), sd inside their limits, roll and pitch rate zero, vertical speed zero: linear programmes, exact for the instant.
kinematic: only speeds. acceleration: the same with the (provisional) limits of acceleration, without the terms in qd^2. torque: base at rest, qdd limited by the peak and by the rated torque of the arm motors against
inertia and gravity (Pinocchio) - says nothing about grip on the floor, tipping or heat."""
import json
import math
import time

import numpy as np
import torch
from scipy.optimize import linprog

from model import ARM, HERE, Robot

BASE = (0., .5, 1., 2., 3.)


def best(A, b, d, G, h, bounds):
    """max t with A x = b + t d, |G x| <= h."""
    n = A.shape[1]
    r = linprog(np.r_[np.zeros(n), -1.], A_ub=np.c_[np.r_[G, -G], np.zeros((2 * len(G), 1))], b_ub=np.r_[h, h], A_eq=np.c_[A, -d[:, None]], b_eq=b, bounds=[*bounds, (0, None)], method='highs')
    return -r.fun if r.status == 0 else (math.inf if r.status == 3 else -1.)


def main(per=30):
    t0, r = time.time(), Robot('cuda:0', torch.float64)
    v, a, bs = (r.set[k] for k in ('speed_limits', 'acceleration_limits', 'base'))
    K = torch.load(HERE / 'cache/table_edge.pt', map_location='cpu', weights_only=False)
    grid = K['grid']
    G = np.zeros((2, 9))                                                    # elbow motors: bend + twist, bend - twist
    G[0, 4], G[0, 5], G[1, 4], G[1, 5] = 1, 1, 1, -1
    lim = lambda V, W, x: [(-V, V), (-W, W), *[(-x[0], x[0])] * 2, *[(-1e3, 1e3)] * 2, (-x[2], x[2]), *[(-x[3], x[3])] * 2]
    sp = v['Shoulder_Revolve'], v['Elbow_Motor'], v['Wrist_Twist'], v['Slide']
    import pinocchio as pin
    pm = pin.buildModelFromUrdf(str(r.dir / 'urdf/urdf_zentai.urdf'))
    pd = pm.createData()
    iv = [pm.joints[pm.getJointId(n)].idx_v for n in ARM]
    motors = json.load(open(r.dir / 'config/arm_motor_specs.json'))
    tq = lambda k: np.array([motors['AK80_8']['output'][k], motors['AK80_8']['output'][k], motors['AK70_9_V3']['output'][k], motors['AK70_9_V3']['output'][k], motors['AK45_10_V3']['output'][k]])
    out = dict(note=__doc__, rows=[])
    rng = np.random.default_rng(0)
    for cond in ('C0', 'C2'):
        o = K[cond]
        for yaw in (0., 45., 90.):
            ok = ((o['score'] >= K['margin']) & ((grid[:, 0] - .75).abs() < .06) & ((grid[:, 2] - yaw).abs() < 8)).nonzero()[:, 0].numpy()
            i = torch.tensor(rng.permutation(ok)[:per])
            q, s, b = (o[k][i].to('cuda:0', torch.float64) for k in ('q', 's', 'base'))
            Jb, Ja, Js = (x.cpu().numpy() for x in r.jacobian(b, s, q))
            Y = (b[:, 2] * 0 + torch.deg2rad(grid[i, 2].to('cuda:0', torch.float64))).cpu().numpy()      # yaw of the gripper
            sv = np.linalg.svd(Ja * np.array([1, 1, 1, .3, .3, .3])[None, :, None], compute_uv=False)
            R = dict(condition=cond, gripper_yaw_to_normal=yaw, poses=len(i), smallest_singular_value_arm=[round(float(x), 3) for x in np.quantile(sv[:, -1], (.1, .5, .9))], base={})
            for V in BASE:
                W = bs['omega_max'] if V > 0 else 0.
                bd = lim(V, W, sp)
                if cond == 'C0':
                    bd[-2:] = [(0, 0), (0, 0)]
                rows = {k: [] for k in ('forward', 'sideways', 'backward', 'forward_yaw_free', 'sideways_yaw_free', 'forward_yaw_90', 'sideways_yaw_90', 'yaw_rate_at_rest', 'yaw_rate_at_035')}
                for n in range(len(i)):
                    A = np.c_[Jb[n], Ja[n], Js[n]]
                    GG, hh = np.r_[G], np.array([sp[1]] * 2)
                    f, l = np.array([math.cos(Y[n]), math.sin(Y[n]), 0, 0, 0, 0]), np.array([-math.sin(Y[n]), math.cos(Y[n]), 0, 0, 0, 0])
                    z = np.eye(6)[5]
                    free = [0, 1, 2, 3, 4]                                  # the yaw rate row left out: free
                    q90 = math.pi / 2
                    rows['forward'].append(best(A, 0 * f, f, GG, hh, bd)), rows['backward'].append(best(A, 0 * f, -f, GG, hh, bd)), rows['sideways'].append(best(A, 0 * f, l, GG, hh, bd))
                    rows['forward_yaw_free'].append(best(A[free], 0 * f[free], f[free], GG, hh, bd)), rows['sideways_yaw_free'].append(best(A[free], 0 * f[free], l[free], GG, hh, bd))
                    rows['forward_yaw_90'].append(best(A, q90 * z, f, GG, hh, bd)), rows['sideways_yaw_90'].append(best(A, q90 * z, l, GG, hh, bd))
                    rows['yaw_rate_at_rest'].append(best(A, 0 * z, z, GG, hh, bd)), rows['yaw_rate_at_035'].append(best(A, .35 * f, z, GG, hh, bd))
                R['base'][str(V)] = {k: dict(possible=round(float(np.mean(np.array(x) > 1e-3)), 2), quantiles_10_50_90=[round(float(y), 2) for y in np.quantile(np.clip(x, 0, 99), (.1, .5, .9))]) for k, x in rows.items()}
            # accelerations of the TCP, whole body, provisional limits, and by torque of the arm alone (yaw kept, base at rest)
            ac, rated, peak, grav = [], [], [], []
            bd = lim(a['base_linear'], a['base_angular'], (a['arm'], 0, a['arm'], a['slide'] if cond != 'C0' else 0.))
            for n in range(len(i)):
                A = np.c_[Jb[n], Ja[n], Js[n]]
                for d in (Y[n], Y[n] + math.pi / 2):
                    e = np.array([math.cos(d), math.sin(d), 0, 0, 0, 0])
                    ac.append(best(A, 0 * e, e, G, np.array([a['arm']] * 2), bd))
                x = pin.neutral(pm)
                full = dict(zip(ARM, q[n].tolist()))
                for m, val in full.items():
                    j = pm.joints[pm.getJointId(m)]
                    x[j.idx_q:j.idx_q + j.nq] = [math.cos(val), math.sin(val)] if j.nq == 2 else [val]
                W = r.stand(b[n:n + 1] * 0, s[n:n + 1])[0, :3, :3].cpu().numpy()
                pm.gravity.linear = W.T @ np.array([0, 0, -9.81])
                M = pin.crba(pm, pd, x)
                M = (np.triu(M) + np.triu(M, 1).T)[np.ix_(iv, iv)]
                g = pin.computeGeneralizedGravity(pm, pd, x)[iv]
                D = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, .5, .5, 0], [0, 0, .5, -.5, 0], [0, 0, 0, 0, 1.]])      # joint torque -> motor torque
                grav.append(np.abs(D @ g) / tq('rated_torque'))
                for lst, k in ((rated, 'rated_torque'), (peak, 'peak_torque')):
                    e = np.array([math.cos(Y[n]), math.sin(Y[n]), 0, 0, 0])      # forwards, yaw free, height and level kept
                    B, c = Ja[n][:5], D @ g
                    n5 = 5
                    rr = linprog(np.r_[np.zeros(n5), -1.], A_ub=np.c_[np.r_[D @ M, -D @ M], np.zeros((10, 1))], b_ub=np.r_[tq(k) - c, tq(k) + c], A_eq=np.c_[B, -e[:, None]], b_eq=np.zeros(5), bounds=[(None, None)] * n5 + [(0, 1e4)], method='highs')
                    lst.append(-rr.fun if rr.status == 0 else -1.)
            R['acceleration_whole_body_m_s2'] = [round(float(x), 1) for x in np.quantile(np.clip(ac, 0, 999), (.1, .5, .9))]
            R['gravity_share_of_rated_torque'] = {m: [round(float(x), 2) for x in np.quantile(np.array(grav)[:, k], (.5, 1.))] for k, m in enumerate(('Shoulder_Revolve', 'Shoulder_Bend', 'Elbow_Motor_1', 'Elbow_Motor_2', 'Wrist_Twist'))}
            R['arm_alone_forward_acceleration_m_s2'] = dict(rated=[round(float(x), 1) for x in np.quantile(np.clip(rated, 0, 999), (.1, .5, .9))], peak=[round(float(x), 1) for x in np.quantile(np.clip(peak, 0, 999), (.1, .5, .9))], possible=round(float(np.mean(np.array(peak) > .01)), 2))
            out['rows'].append(R)
            print('SPEED', json.dumps({k: x for k, x in R.items() if k != 'base'}), flush=True)
            for V, x in R['base'].items():
                print('SPEED   base', V, {k: (y['possible'], y['quantiles_10_50_90']) for k, y in x.items()}, flush=True)
    out['seconds'] = round(time.time() - t0)
    json.dump(out, open(HERE / 'results/speed.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
