"""Known motions right after every start of the simulator, before anything is trained or evaluated. No policy is involved.

Isaac Sim sometimes starts with a scene that behaves differently for the whole process (ee_trajectory_isaac: no contact with the table; stage 3: one start
passed that check and still gave other results after the grasp). Every lane: rest on the table - free motion over 3 m at 2 m/s - approach, beam, closing, hold
- lift - 2.5 m at 2 m/s with the object, turning - stop. The limits below are fixed; they do not depend on any success rate of a policy. A start that
breaks one is restarted (at most 5 times). Every start is logged with all values in results/stage4/checks.jsonl.

  python far_check.py [n]        # one start, values only"""
import json
import math
import os
import sys
import time

import torch

from far_config import HERE, LEVELS, make  # sets the module path
import gripper as G
from trajectory import poly, quintic, rot2

LOG = HERE / 'results/stage4/checks.jsonl'
# fixed on 2026-12-26 after one healthy start (values about a third of the limits or better), before any evaluation of stage 4
LIMITS = dict(rest_moved_mm=('max', 0.5), rest_speed_mm_s=('max', 10.0),                          # object on the table, worst lane
              free_error_mm=('max', 0.6), free_speed_error=('max', 0.01),                          # worst lane
              beam_ok=('min', 1.0),                                                                # beam blocked if and only if the object is between the fingers (known pose), all lanes react
              close_time_low=('min', 0.12), close_time_high=('max', 0.35), opening_error_mm=('max', 3.0),      # 1 % / 99 % of the lanes; 99 %
              held_after_close=('min', 0.99), held_after_lift=('min', 0.99), held_after_carry=('min', 0.99),
              carry_error_mm=('max', 1.0), carry_speed_error=('max', 0.2), slip_mm=('max', 2.0))    # 99 % of the lanes that hold


def measure(b, cfg):
    """All lanes run the same script on their own table and object. -> dict of numbers."""
    from far_env import FarEnv
    N, dev, dt = b.cfg.num_envs, b.device, b.cfg.tick
    c = make(**{**LEVELS['L2'], 'num_envs': N, 'seed': 5, 'table_w': cfg.table_w, 'table_d': cfg.table_d, 'obj_d': cfg.obj_d})
    e = FarEnv(c, dev, b)
    s, on, z4 = e.scene, torch.ones(N, dtype=torch.bool, device=dev), torch.zeros(N, 4, device=dev)
    ar, out = torch.arange(N, device=dev), {}
    q99 = lambda x, q=.99: float(x.float().quantile(q)) if len(x) else 99.
    open_ = torch.full((N,), G.TRAVEL, device=dev)

    def go(p0, p1, T, cmd, each=None):
        k = quintic(p0, z4, z4, p1, z4, z4, torch.full((N,), T, device=dev))
        ep, ev = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
        for i in range(1, round(T / dt) + 1):
            p, v, a, _ = (x[:, 0] for x in poly(k, torch.full((N, 1), i * dt, device=dev)))
            b.advance(p, v, a, cmd())
            ep, ev = torch.maximum(ep, (b.p - p)[:, :3].norm(dim=-1)), torch.maximum(ev, (b.v - v)[:, :3].norm(dim=-1))
            if each:
                each()
        return ep, ev
    # free motion past the table while the object rests on it
    th = ar * 2.399963                                                      # directions spread evenly
    up = s['top'] + .9
    d = torch.stack((torch.cos(th), torch.sin(th)), -1)
    at = lambda xy, h, yaw: torch.cat((xy, h[:, None], yaw[:, None]), -1)
    a0, a1 = at(s['obj'][:, :2] - 1.5 * d, up, 0 * th), at(s['obj'][:, :2] + 1.5 * d, up, 0 * th + 1.)
    b.reset(on, a0, z4, s)
    ep, ev = go(a0, a1, 1.875 * 3 / 2, lambda: open_)
    out.update(free_error_mm=1e3 * float(ep.max()), free_speed_error=float(ev.max()), rest_moved_mm=1e3 * float((b.obj_p - s['obj']).norm(dim=-1).max()), rest_speed_mm_s=1e3 * float(b.obj_v.norm(dim=-1).max()))
    # grasp from the side of the nearest edge, up to 50 deg off its normal
    o, yaw = e.grasp_p, torch.atan2(-s['edge_n'][:, 1], -s['edge_n'][:, 0]) + (ar % 11 - 5) / 5 * 50 * math.pi / 180
    f = torch.stack((torch.cos(yaw), torch.sin(yaw)), -1)
    g0, g1 = at(o[:, :2] - .15 * f, o[:, 2], yaw), at(o[:, :2], o[:, 2], yaw)
    b.reset(on, g0, z4, s)
    e.grip.reset(on)
    st = dict(ir=torch.zeros(N, dtype=torch.bool, device=dev), wrong=torch.zeros(N, device=dev), t=0., t_ir=torch.zeros(N, device=dev), t_shut=torch.zeros(N, device=dev))
    axis = torch.tensor([0., 0., 1.], device=dev).expand(N, 3)

    def look():
        st['t'] += dt
        st['ir'] = G.segment_cylinder(*G.ir_segment(b.p, b.q), b.obj_p, b.obj_axis, s['d'] / 2, s['h'])
        x = rot2(-b.p[:, 3], s['obj'] - b.p[:, :3])                        # from the known pose: between the fingers and at the beam (3 mm left open)
        near, far = (x[:, 0] - G.IR_X).abs() < s['d'] / 2 - .003, (x[:, 0] - G.IR_X).abs() > s['d'] / 2 + .003
        st['wrong'] += (e.grip.state == 0) * ((near & ~st['ir']) | (far & st['ir']))
        st['t_ir'] = torch.where(st['ir'] & (st['t_ir'] == 0), st['t'], st['t_ir'])
        st['t_shut'] = torch.where((e.grip.state == 2) & (st['t_shut'] == 0), st['t'], st['t_shut'])
    close = lambda: e.grip.tick(st['ir'], b.q.mean(-1))
    go(g0, g1, .8, close, look)
    go(g1, g1, .5, close, look)
    ct, held = (st['t_shut'] - st['t_ir'])[(st['t_shut'] > 0) & (st['t_ir'] > 0)], b.held()
    out.update(beam_ok=float(((st['t_ir'] > 0) & (st['wrong'] == 0)).float().mean()), closed=float((st['t_shut'] > 0).float().mean()), close_time_low=q99(ct, .01), close_time_high=q99(ct), close_time_mean=float(ct.mean()) if len(ct) else 99.,
               opening_error_mm=1e3 * q99((G.opening(b.q.mean(-1)) - s['d']).abs()), held_after_close=float(held.float().mean()))
    g2 = g1 + torch.tensor([0., 0., .15, 0.], device=dev)
    go(g1, g2, .7, close)
    held &= b.held()
    r0 = rot2(-b.p[:, 3], b.obj_p - b.p[:, :3])
    g3 = g2 + torch.cat((2.5 * d, 0 * th[:, None], 0 * th[:, None] + 1.), -1)
    out['held_after_lift'] = float(held.float().mean())
    ep, ev = go(g2, g3, 1.875 * 2.5 / 2, close)
    go(g3, g3, .3, close)
    held &= b.held()
    slip = (rot2(-b.p[:, 3], b.obj_p - b.p[:, :3]) - r0).norm(dim=-1)[held]
    out.update(held_after_carry=float(held.float().mean()), carry_error_mm=1e3 * q99(ep[held]), carry_error_mean_mm=1e3 * float(ep[held].mean()), carry_speed_error=q99(ev[held]), carry_speed_error_mean=float(ev[held].mean()), slip_mm=1e3 * q99(slip), slip_mean_mm=1e3 * float(slip.mean()))
    return {k: float(f'{v:.5g}') for k, v in out.items()}


def run(b, cfg):
    t0, n = time.time(), int(os.environ.get('EE_FAR_RESTARTS', 0))
    with torch.inference_mode():
        r = measure(b, cfg)
    bad = [k for k, (how, x) in LIMITS.items() if not (r[k] <= x if how == 'max' else r[k] >= x)]
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, 'a') as f:
        f.write(json.dumps(dict(time=time.strftime('%F %T'), pid=os.getpid(), start=n + 1, object_check_restarts=int(os.environ.get('EE_SIM_RESTARTS', 0)), command=' '.join(sys.argv)[-200:], num_envs=b.cfg.num_envs, seed=b.cfg.seed, passed=not bad, broken=bad, seconds=round(time.time() - t0, 1), **r)) + '\n')
    print('start check', 'FAILED ' + ' '.join(bad) if bad else 'passed', f'({time.time() - t0:.0f} s)', r, flush=True)
    if bad and not os.environ.get('EE_FAR_CHECK_ONLY'):
        if n >= 5:
            os._exit(4)
        os.environ['EE_FAR_RESTARTS'] = str(n + 1)
        os.execv(sys.executable, [sys.executable] + sys.argv)
    return r


if __name__ == '__main__':
    os.environ['EE_FAR_CHECK_ONLY'] = '1'
    import far_eval as FE
    FE.backend(make(**{**LEVELS['L4'], 'num_envs': int(sys.argv[1]) if len(sys.argv) > 1 else 2048, 'seed': FE.SEED}))
    FE.leave()
