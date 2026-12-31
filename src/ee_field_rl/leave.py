"""How the motion goes on until the object is taken away: measured level speed of the gripper in three sections, and the reward that takes the place of `flow` of g2 in V4 (nothing else changes, no new term).

  sections   grasp: 0.5 s before the beam .. hold | board: hold .. object as a whole off the board | way: .. middle of the object within 15 cm of the exit and off the board
  flow       W * grasp * (turn <= 90 deg, as before) * slowest speed of the three sections / 0.5 m/s, at most 1: the formula of g2, only the window is longer. 0.5 m/s is full, faster is not better
  short      compared with it, reported, not paid: seconds that are missing to 0.5 m/s, integral of (1 - v / 0.5)+ over the sections (study.py leave: as good for the usual motion, weaker for the slowest tenth and a smaller signal)
Only a strict grasp that reaches the exit is paid, so nothing is gained by failing, by stopping early or by never coming to the exit. The exit is given by the task. A longer way at full speed neither helps nor harms (a mean over the time would reward it)."""
import torch

from ee_geometry_rl import config as K

NEAR, LEAD, FULL, HALF, GAP = .15, 50, .5, .25, 10                           # m (as judge5), ticks, m/s (as g2), s, ticks: a hold may flicker so long (stored grasps of f1: 10 .. 90 ms in 2 % of them, all held on)


def sections(v, obj, rad, beam, hold, ticks, off, region):
    """v [N, T, 2] speed of the gripper, obj [N, T, 2], rad [N, T]: how far the object reaches from its middle, off(p, r) -> bool [N, T]. Ticks -1: never. -> per motion: clear, exit (ticks), low_* slowest speed and short_* missing seconds of each section (nan / 0 where there is none)"""
    T = v.shape[1]
    t, ok = torch.arange(T, device=v.device)[None], (beam >= 0) & (hold >= 0)
    b, h, e = beam[:, None], hold[:, None], ticks[:, None]
    away = off(obj, rad) & (t >= h) & (t < e) & ok[:, None]
    first = lambda m: torch.where(m.any(1), m.float().argmax(1), -1)
    clear = first(away)
    out = first(away & ((obj - region[:, None]).norm(dim=-1) <= NEAR))
    end = torch.where(out >= 0, out, ticks - 1)
    c = torch.where(clear >= 0, torch.minimum(clear, end), end)[:, None]
    sp = v.norm(dim=-1)
    lack = (1 - sp / FULL).clamp_min(0) * K.DT
    on = (t < e) & (t <= end[:, None]) & ok[:, None]
    sec = dict(grasp=on & (t >= b - LEAD) & (t <= h), board=on & (t > h) & (t <= c), way=on & (t > h) & (t > c))
    o = dict(clear=clear, exit=out)
    for k, m in sec.items():
        o[f'low_{k}'] = torch.where(m.any(1), torch.where(m, sp, 99.).amin(1), torch.nan)
        o[f'short_{k}'] = (lack * m).sum(1)
        o[f'seconds_{k}'] = m.sum(1) * K.DT
    return o


def longest_gap(m, on):
    """Longest run of ticks [N] in `on` without m."""
    t = torch.arange(1, m.shape[1] + 1, device=m.device)[None]
    off = on & ~m
    return ((t - torch.where(~off, t, 0).cummax(1).values) * off).amax(1)


def of_run(O, axis, s, beam, hold, part=1024):
    """From what the simulator recorded (judge5) and the direction of the axis of the object."""
    from map_provider import OracleMap
    out, beam, hold = [], beam.to(O['v'].device), hold.to(O['v'].device)      # judge5 answers on the CPU
    for i in torch.arange(len(beam), device=beam.device).split(part):
        m = OracleMap(*(s[k][i] for k in ('centre', 'tyaw', 'half', 'top', 'thick')))
        z = axis[i, :, 2].float().abs().clamp_max(1)
        rad = s['d'][i, None] / 2 * z + s['h'][i, None] / 2 * (1 - z.square()).clamp_min(0).sqrt()
        out.append(sections(O['v'][i][..., :2], O['obj'][i][..., :2], rad, beam[i].long(), hold[i].long(), O['end'][i].long(), lambda p, r: m.sdf(p) > r, s['region'][i]))
        o, t = out[-1], torch.arange(O['v'].shape[1], device=beam.device)[None]
        if 'held' in O:                                                      # from the hold to the exit
            o['gap'] = longest_gap(O['held'][i], (t >= hold[i, None]) & (t <= o['exit'][:, None]) & (hold[i, None] >= 0))
        if 'pref' in O:                                                      # the same ticks of the plan: is a slow moment asked for or made by the physics?
            p = O['pref'][i][..., :2]
            v = torch.nn.functional.pad((p[:, 2:] - p[:, :-2]) / (2 * K.DT), (0, 0, 1, 1))
            v[:, 0], v[:, -1] = v[:, 1], v[:, -2]
            w = (t >= beam[i, None] - LEAD) & (t <= o['exit'][:, None]) & (beam[i, None] >= 0) & (t < O['end'][i, None])
            real, plan = O['v'][i][..., :2].norm(dim=-1), v.norm(dim=-1)
            low = lambda x: torch.where(w.any(1), torch.where(w, x, 99.).amin(1), torch.nan)
            o |= dict(low_plan=low(plan), low_real=low(real), dip=torch.where(w, plan - real, -9.).amax(1).clamp_min(0))
    return {k: torch.cat([o[k] for o in out]) for k in out[0]}


def short(j):
    return j['short_grasp'] + j['short_board'] + j['short_way']


def slowest(j):
    """Measured, 0 without an exit or if the hold broke for more than GAP ticks on the way."""
    x = torch.stack([torch.nan_to_num(j[f'low_{k}'], nan=99.) for k in ('grasp', 'board', 'way')], 1).amin(1)
    ok = j['exit'] >= 0
    return torch.where(ok & (j['gap'] <= GAP) if 'gap' in j else ok, x, 0.)


def flow(j):
    """Share of the flow reward [N]: 0 .. 1."""
    return j['held_after'].float() * (j['turn'] <= 90) * (slowest(j) / FULL).clamp(0, 1)


def flow_short(j, half=HALF):
    return j['held_after'].float() * (j['exit'] >= 0) * (j['turn'] <= 90) / (1 + short(j) / half)


OTHERS = dict(short_0_25=flow_short,                                         # compared with `flow` on stored motions (study.py), not used
              mean_of_sections=lambda j: j['held_after'].float() * (j['turn'] <= 90) * (j['exit'] >= 0) * torch.stack([(torch.nan_to_num(j[f'low_{k}'], nan=FULL) / FULL).clamp(0, 1) for k in ('grasp', 'board', 'way')]).mean(0),
              mean_over_time=lambda j: j['held_after'].float() * (j['turn'] <= 90) * (j['exit'] >= 0) * (1 - short(j) / sum(j[f'seconds_{k}'] for k in ('grasp', 'board', 'way')).clamp_min(.01)))
