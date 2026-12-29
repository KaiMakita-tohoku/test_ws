"""One judgement of the physical grasp for all methods, from what was recorded at 100 Hz: the rules of ee_trajectory_far (far_env.step_plan, far_eval.rollout, far_eval.motion) with pitch. Nothing here knows which method made the motion.

record: p, v [N, T, 5] simulated pose and speed, pref, jref [N, T, 5] reference, q [N, T, 2] fingers, ir [N, T] beam (object or table), state [N, T] (0 open, 1 closing, 2 holding), obj [N, T, 3], held [N, T] (true hold), contact [N, T] largest
force gripper - table in the tick, end [N]: ticks of the episode; at least TAIL more ticks are recorded where the motion goes on.

  failure before the end   reference pose of the gripper in the board | object pushed away (beam silent for 0.3 s although the object should be there) | closed on nothing or lost (opening below the diameter) | outside of the work space | time
  true passage             held for 0.5 s without a break, bottom at least 5 cm above the table, object outside of the outline of the table, at most 15 cm from the middle of the exit; ends with the hold: a drop afterwards takes it back
  success                  the passage has lasted 0.5 s at the last tick of the episode, still held, table contact never above 2 N; or it completes within the second behind the end without a break (as in far_eval: the proxies that end an episode see the
                           passage slightly earlier). `held_after`: still held at the last recorded tick, 1 s behind the end
  hold                     moment in which HOLDING with a fitting opening has lasted 0.1 s (far_env)
  speeds                   as far_eval.motion: lowest level speed from 0.5 s before the beam to 0.5 s after the fingers stand still (HOLDING); turn: mean velocity over the 0.3 s before the beam against that over the 0.3 s after the fingers stand still;
                           speed at the hold: at the moment of `hold`. jerk: reference, whole episode and 0.3 s before the beam .. 0.5 s after the fingers stand still"""
import math

import torch

import pose as P

DEV, TAIL = 'cuda:0', 100
FAIL = ('', 'table', 'pushed', 'empty', 'drop', 'outside', 'time', 'no beam')


def first(m):
    """First tick at which m [N, T] is true, -1 if never."""
    return torch.where(m.any(1), m.float().argmax(1), torch.full((len(m),), -1, device=m.device))


def judge(R, s, cfg, part=128):
    out = [_judge({k: v[i].to(DEV) for k, v in R.items()}, {k: v[i].to(DEV) for k, v in s.items() if torch.is_tensor(v) and v.dim() and len(v) == len(R['end'])}, cfg) for i in torch.arange(len(R['end'])).split(part)]
    return {k: torch.cat([o[k] for o in out]).cpu() for k in out[0]}


def _judge(R, s, c):
    import gripper as G
    from map_provider import OracleMap
    N, T = R['ir'].shape
    t, end, dt = torch.arange(T, device=DEV)[None], R['end'][:, None], .01
    on = t < end
    m = OracleMap(s['centre'], s['tyaw'], s['half'], s['top'], s['thick'])
    X = G.GripperPoints(DEV)
    d, h, obj0 = s['d'][:, None], s['h'][:, None], s['obj']
    beam = first(R['ir'] & on)
    latched = (t >= beam[:, None]) & (beam >= 0)[:, None]
    # failures seen by the proxies
    hit = _hits(X, m, R['pref'], R['q'])
    pts_in, gone = _object_there(X, R['p'], R['q'], obj0, s, G)
    push0 = first((pts_in | gone) & ~latched & ~R['ir'] & on)
    k = torch.arange(N, device=DEV)
    later = push0 + round(c.push_wait * 100)
    pushed = (push0 >= 0) & (later < R['end']) & ~latched[k, later.clamp(0, T - 1)]
    op, hold = G.opening(R['q'].mean(-1)), R['state'] == 2
    lost = hold & (op < d - c.open_tol)
    fits = hold & (op - d > -c.open_tol) & (op - d < c.open_tol_hi)
    run = _run(fits)
    got = first((run >= 10) & on)
    far = ((R['p'][..., :2] - obj0[:, None, :2]).norm(dim=-1) > c.r_max) | (R['p'][..., 2] - s['top'][:, None] < c.z_lo) | (R['p'][..., 2] - s['top'][:, None] > c.z_hi)
    big, was = 10 ** 9, (got >= 0)[:, None] & (t >= got[:, None])
    at = lambda x: torch.where(first(x & on) >= 0, first(x & on), big)
    ev = torch.stack((at(hit), torch.where(pushed, later, big), at(lost & ~was), at(lost & was), at(far), torch.where(R['end'] >= 1800, 1799, big)), 1)
    why = torch.where(ev.amin(1) < big, ev.argmin(1) + 1, torch.where(beam < 0, 7, 0))
    # truth
    true = R['held']
    ht = _run(true)
    bottom = R['obj'][..., 2] - h / 2 - s['top'][:, None]
    away = m.sdf(R['obj'][..., :2]) - d / 2 > 0
    enter = (ht >= 50) & (bottom >= c.lift) & away & ((R['obj'][..., :2] - s['region'][:, None]).norm(dim=-1) <= c.region_r)
    # passed: entered since the hold began (a break of the hold clears it)
    begin = torch.where(~true, t.expand(N, T), torch.full_like(ht, -1)).cummax(1).values
    e_last = torch.where(enter, t.expand(N, T), torch.full_like(ht, -1)).cummax(1).values
    passed = true & (e_last > begin)
    pt = _run(passed)
    over = torch.cummax(R['contact'], 1).values > 2.
    ok = (pt >= 50) & ~over
    last = (R['end'] - 1).clamp(0, T - 1)
    now = ok[k, last]
    behind = (t >= last[:, None]) & (t < (R['end'] + TAIL)[:, None])
    intact = passed | ~behind
    late = (ok & behind & (torch.cumprod(intact.long(), 1) > 0)).any(1) & passed[k, last]
    good = (now | late) & (why == 0)
    end2 = (R['end'] + TAIL - 1).clamp(0, T - 1)
    sp = R['v'][..., :2].norm(dim=-1)
    shut = first(hold & on)                                                 # as far_eval.motion: the fingers stand still
    both = (beam >= 0) & (shut > 0)
    win = (t >= (beam - 50)[:, None]) & (t <= (shut + 50)[:, None]) & on
    low = torch.where(both, torch.where(win, sp, 9.).amin(1), torch.zeros(N, device=DEV))
    mean = lambda i, j: (R['v'][..., :2] * ((t >= i[:, None]) & (t < j[:, None]) & on)[..., None]).sum(1)
    a, b = mean(beam - 30, beam), mean(shut, shut + 30)
    turn = torch.rad2deg(torch.acos(torch.nn.functional.cosine_similarity(a, b, dim=-1).clamp(-1, 1)))
    J = R['jref'].square()
    near = (t >= (beam - 30)[:, None]) & (t <= (shut + 50)[:, None]) & on & both[:, None]
    g = lambda c_, w: (J[..., c_].sum(-1) * w).sum(1) * dt
    return dict(success=good, why=why, beam=beam, hold=got, held_once=(ht >= 10).any(1), held_after=true[k, end2] & good, contact=torch.where(on, R['contact'], 0.).amax(1), v_beam=sp[k, beam.clamp_min(0)] * (beam >= 0), v_hold=sp[k, got.clamp_min(0)] * (got >= 0), slowest=low, turn=torch.where(both, turn, 180.), shut=shut, time=R['end'] * dt,
                jerk=g([0, 1, 2], on), jerk_yaw=g([3], on), jerk_pitch=g([4], on), grasp_jerk=g([0, 1, 2], near), grasp_jerk_yaw=g([3], near), grasp_jerk_pitch=g([4], near))


def _run(m):
    """Ticks for which m has been true without a break."""
    N, T = m.shape
    t = torch.arange(T, device=m.device)[None].expand(N, T)
    off = torch.where(~m, t, torch.full_like(t, -1)).cummax(1).values
    return (t - off) * m


def _hits(X, m, p, q, step=100):
    N, T = p.shape[:2]
    out = []
    for a in range(0, T, step):
        x, y = p[:, a:a + step], q[:, a:a + step]
        n = x.shape[1]
        out.append(m.hits(P.gripper_points(X, x.reshape(-1, 5), y.reshape(-1, 2)).view(N, -1, 3)).view(N, n, -1).any(-1))
    return torch.cat(out, 1)


def _object_there(X, p, q, obj, s, G, step=100):
    """far_env: a point of the gripper inside the known first place of the object, or the object should block the beam there."""
    N, T, tol = *p.shape[:2], .004
    a_, b_ = [], []
    for a in range(0, T, step):
        x = p[:, a:a + step]
        n = x.shape[1]
        w = P.gripper_points(X, x.reshape(-1, 5), q[:, a:a + step].reshape(-1, 2)).view(N, n, -1, 3) - obj[:, None, None]
        a_.append(((w[..., :2].norm(dim=-1) < s['d'][:, None, None] / 2 - tol) & (w[..., 2].abs() < s['h'][:, None, None] / 2 - tol)).any(-1))
        R = P.matrix(x[..., 3].reshape(-1), x[..., 4].reshape(-1)).view(N, n, 3, 3)
        l = (R.transpose(-1, -2) @ (obj[:, None] - x[..., :3])[..., None])[..., 0]
        b_.append((l[..., 0].abs() < .01) & (l[..., 1].abs() < .01) & (l[..., 2].abs() < s['h'][:, None] / 2))
    return torch.cat(a_, 1), torch.cat(b_, 1)
