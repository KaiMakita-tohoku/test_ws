"""python -m ee_field_rl.verify report: judgement, places of the lanes, 1000 against 400 Hz, from the four records (rules: knowledge/tasks/ee_field_rl.md, 7)."""
import json
import math

import torch

from . import config as F
from . import physics as PH
from .check import r3
from .check_report import quant
from .train import bridged, held
from .verify import CASES, N, motions

import gripper as G
import judge5

DEV, D, TAIL = F.DEV, math.pi / 180, 100
GAPS = (0, 10, 20, 30, 50)
PRESS = dict(last='last', mean='mean', any_contact=0, half_of_the_time=.5)


class Case:
    """One record on the GPU, and what is asked of it."""

    def __init__(self, name, s, plan):
        z = torch.load(F.CACHE / f'verify_{name}.pt', weights_only=False)
        self.name, self.s, self.plan, self.seconds, self.watch = name, s, plan, z['seconds'], z['watch']
        S = {k: v.to(DEV) for k, v in z['series'].items()}
        self.h = {k: S[k].float() if S[k].dtype == torch.half else S[k] for k in ('ok', 'last', 'pressed', 'mean', 'rel', 'slip', 'ax', 'both', 'tau', 'finger')}
        self.T, self.end = S['p'].shape[1], plan['ticks']
        pad = lambda x: torch.nn.functional.pad(x, (0, 0, 0, self.T - x.shape[1]))
        L = self.T
        e = self.end - 1
        n = torch.arange(N, device=DEV)
        late = (torch.arange(L, device=DEV)[None] - e[:, None]).clamp_min(0)[..., None]
        ref, vel, jer = pad(plan['R'][0]), pad(plan['R'][1]), pad(plan['R'][3])
        ve = vel[n, e] * torch.tensor([1., 1., 0., 0., 0.], device=DEV)
        self.O = {k: S[k].float() if S[k].dtype == torch.half else S[k] for k in ('p', 'v', 'q', 'obj', 'ir', 'state', 'contact')} | dict(pref=torch.where(late > 0, ref[n, e][:, None] + .01 * late * ve[:, None], ref), jref=torch.where(late > 0, 0., jer), end=self.end)
        self.vref = vel
        from ee_grasp_field import sim as SI
        grip, sp = CASES[name]
        self.cfg = SI.config(grip, N, seed=61)
        self.fine, self.t = plan['fine'], torch.arange(L, device=DEV)[None]
        self.j = {k: v.to(DEV) for k, v in z['judged'].items()}
        self.truth()

    def judge(self, h):
        return {k: v.to(DEV) for k, v in judge5.judge(dict(self.O, held=h), self.s, self.cfg).items()}

    def truth(self):
        """in the hand, by place, tilt and speed alone."""
        j, h, n = self.j, self.h, torch.arange(N, device=DEV)
        self.shut = torch.where(j['hold'] >= 0, j['hold'], j['shut']).long()
        some = (self.shut > 0) & self.fine
        # a hold at all: both fingers pressed and the object between them for 0.1 s
        on = h['ok'] & (h['pressed'] > 0)
        i = torch.where(~on, self.t, -1).cummax(1).values
        first = (self.t - i >= 10) & on & (self.t >= self.shut[:, None] - 12)
        self.once = first.any(1) & some
        t0 = torch.where(self.once, first.float().argmax(1), 0)
        self.t0 = (t0 + 5).clamp_max(self.T - 1)
        r0, a0 = h['rel'][n, self.t0], h['ax'][n, self.t0]
        self.off = (h['rel'] - r0[:, None]).norm(dim=-1)
        self.tilt = torch.rad2deg(torch.acos((h['ax'] * a0[:, None]).sum(-1).clamp(-1, 1)))
        box = (h['rel'][..., 0].abs() < .06) & (h['rel'][..., 1].abs() < .03) & (h['rel'][..., 2].abs() < .08)
        inside = box & (self.off < .020) & (self.tilt < 45) & (h['slip'] < .5)
        self.w = (self.t >= self.t0[:, None]) & (self.t < (self.end + TAIL)[:, None])
        out = ~inside & self.w
        self.dropped = out.any(1) & self.once
        lost = torch.where(self.dropped, out.float().argmax(1), 10 ** 6)
        near = box & on
        back = torch.where(self.t > lost[:, None], near, False)
        i = torch.where(~back, self.t, -1).cummax(1).values
        self.again = (((self.t - i) >= 50) & back).any(1) & self.dropped
        self.moved = torch.where(self.w, self.off, 0.).amax(1)
        self.slid = self.once & ~self.dropped & (self.moved > .002)
        true = self.once[:, None] & (self.t >= self.t0[:, None] - 5) & (self.t < lost[:, None])
        self.right = self.judge(true)
        self.true = self.fine & self.right['held_after'].bool()

    def breaks(self):
        """Breaks of the force while the object is in the hand: per second, lengths [ms], how far it moved meanwhile."""
        out = {}
        w = self.w & (self.t < self.end[:, None] + TAIL) & (self.once & ~self.dropped)[:, None]
        for k, on in (('last step', self.h['last']), ('any contact in the tick', self.h['pressed'] > 0)):
            o = ~on & w
            starts = o & ~torch.nn.functional.pad(o, (1, 0))[:, :-1]
            nxt = torch.where(~o, self.t, 10 ** 6).flip(1).cummin(1).values.flip(1)
            L = (nxt - self.t)[starts].clamp_max(self.T).float() * 10
            i = starts.nonzero()
            b = nxt[starts].clamp_max(self.T - 1)
            m = 1000 * (self.h['rel'][i[:, 0], b] - self.h['rel'][i[:, 0], (i[:, 1] - 1).clamp_min(0)]).norm(dim=-1)
            out[k] = dict(per_100_s=r3(100 * len(L) / (float(w.sum()) * .01)), motions_with_some=r3((o.any(1)[self.once & ~self.dropped]).float().mean()), length_ms=quant(L.cpu(), (.5, .9, .99, 1.), 0) if len(L) else None, longer_than_30_ms=int((L > 30).sum()), moved_mm=quant(m.cpu(), (.5, .95, .99), 2) if len(L) else None)
        return out


def paired(a, b, n=3):
    """b - a in points with the 95 % interval; starts are the independent things: 8 x 2 motions each. a, b [N] bool."""
    d = 100 * (b.float() - a.float())
    return dict(first=round(100 * float(a.float().mean()), 1), second=round(100 * float(b.float().mean()), 1), difference=round(float(d.mean()), 2), low=round(float(d.mean() - 1.96 * d.std() / len(d) ** .5), 2), high=round(float(d.mean() + 1.96 * d.std() / len(d) ** .5), 2), changed=round(100 * float((a != b).float().mean()), 1)) if len(d) else None


def main():
    s, plan, v1 = motions()
    v1 = v1.to(DEV)
    C = {k: Case(k, s, plan) for k in CASES}
    out = dict(note=__doc__, fine=r3(plan['fine'].float().mean()))
    d, V, al = s['d'], plan['grasp'], plan['alpha'].abs() / D
    i = ((plan['tg'] * 100).round().long() - 1).clamp(0, plan['R'][1].shape[1] - 1)
    sp = plan['R'][1][torch.arange(N, device=DEV), i, :2].norm(dim=-1)
    from ee_grasp_field.explore.space import lowest
    low = V[:, 2] - s['top'] - lowest(V[:, 4])
    f = plan['fine']
    G_ = dict(all=f, V0=f & ~v1, V1=f & v1, thin_below_35_mm=f & (d < .035), fast_from_1_m_s=f & (sp >= 1.), V1_alpha_from_30=f & v1 & (al >= 30), V1_lowest_point_below_6_mm=f & v1 & (low < .006), V1_pitch_from_20=f & v1 & (V[:, 4] >= 20 * D), thin_and_fast=f & (d < .035) & (sp >= .75))
    # ---- 1: judgement
    J = {}
    for c, z in C.items():
        J[c] = {}
        for p, how in PRESS.items():
            for g in GAPS:
                J[c][p, g] = z.fine & z.judge(held(z.h, dict(press=how, gap_ms=g)))['held_after'].bool()
    tab = {}
    for c, z in C.items():
        ok = z.once
        tab[c] = dict(held_once=int(ok.sum()), truth_kept_to_the_end=int(z.true.sum()), dropped=int(z.dropped.sum()), of_them_held_again=int(z.again.sum()), slid_2_to_20_mm=int(z.slid.sum()), rules={})
        for (p, g), y in J[c].items():
            tab[c]['rules'][f'{p}, {g} ms'] = dict(kept_but_failed=int((z.true & ~y).sum()), percent=r3(100 * float((z.true & ~y).sum()) / int(z.true.sum())), not_kept_but_success=int((~z.true & y).sum()), dropped_but_success=int((z.dropped & y).sum()), held_again_but_success=int((z.again & y).sum()))
    out['judgement'] = tab
    tot = {k: [sum(int((C[c].true & ~J[c][k]).sum()) for c in C), sum(int((~C[c].true & J[c][k]).sum()) for c in C), sum(int(((C[c].dropped | C[c].again) & J[c][k]).sum()) for c in C)] for k in J['A']}
    kept = sum(int(z.true.sum()) for z in C.values())
    base = tot['last', 0]
    can = {k: v for k, v in tot.items() if v[1] <= base[1] and v[2] <= base[2]}
    least = min(v[0] for v in can.values())
    good = [k for k, v in can.items() if v[0] <= least + .002 * kept]
    order = list(PRESS)
    best = min(good, key=lambda k: (k[1], order.index(k[0])))
    out['all_rules_together'] = {f'{k[0]}, {k[1]} ms': dict(kept_but_failed=v[0], percent=round(100 * v[0] / kept, 2), not_kept_but_success=v[1], dropped_but_success=v[2]) for k, v in tot.items()}
    out['chosen_rule'] = dict(press=str(PRESS[best[0]]), gap_ms=best[1], among=[f'{a}, {b} ms' for a, b in good])
    y0, y1 = {c: J[c]['last', 0] for c in C}, {c: J[c][best] for c in C}
    out['misjudged_by_group_percent'] = {g: {c: [r3(100 * float((C[c].true & ~y[c] & m).sum()) / max(int((C[c].true & m).sum()), 1)) for y in (y0, y1)] for c in C} for g, m in G_.items()}
    out['breaks_of_the_force'] = {c: z.breaks() for c, z in C.items()}
    # ---- 2: place
    far = PH.far(N, CASES['A'][1]).to(DEV)
    place = {}
    for c in ('A', 'C'):
        z, b = C[c], C[dict(A='B', C='D')[c]]
        place[c] = {}
        for lo, hi in ((0, 64), (64, 128), (128, 182)):
            m = z.fine & (far >= lo) & (far < hi)
            e = lambda q: r3(100 * float((q.true & ~J[q.name]['last', 0] & m).sum()) / max(int((q.true & m).sum()), 1))
            br = lambda q: r3((((~q.h['last']) & q.w).any(1) & q.once & ~q.dropped & m).float().sum() / (q.once & ~q.dropped & m).float().sum())
            place[c][f'{lo} .. {hi} m'] = dict(motions=int(m.sum()), kept_but_failed_percent=dict(wide=e(z), near=e(b)), motions_with_breaks=dict(wide=br(z), near=br(b)), dropped=dict(wide=int((z.dropped & m).sum()), near=int((b.dropped & m).sum())), held_once=dict(wide=int((z.once & m).sum()), near=int((b.once & m).sum())), moved_in_the_hand_mm=dict(wide=quant(1000 * z.moved[z.once & ~z.dropped & m].cpu(), (.5, .95)), near=quant(1000 * b.moved[b.once & ~b.dropped & m].cpu(), (.5, .95))))
    out['place'] = place
    flow = lambda z, y: y & (z.j['slowest'] >= .2) & (z.j['turn'] <= 90)

    def against(a, b):
        A, B = C[a], C[b]
        q = dict(held_once=(A.once, B.once), kept_true=(A.true, B.true), kept_strict_rule=(y0[a], y0[b]), kept_chosen_rule=(y1[a], y1[b]), kept_chosen_and_no_stop=(flow(A, y1[a]), flow(B, y1[b])), table=(f & (A.j['contact'] > 2), f & (B.j['contact'] > 2)), dropped=(A.dropped, B.dropped))
        return {k: {g: paired(x[m], y[m]) for g, m in ({'every motion': f | True} | G_).items()} for k, (x, y) in q.items()}
    out['compared'] = {f'{b} minus {a}': against(a, b) for a, b in (('A', 'B'), ('C', 'D'), ('B', 'D'), ('A', 'C'))}
    # ---- 3: more physics
    more = {}
    for c, z in C.items():
        m, w = z.once & ~z.dropped, z.t < z.end[:, None]
        off = z.O['p'] - z.O['pref']
        top = lambda x, k=(.5, .95, .99), n=2: quant(torch.where(w, x, 0.).amax(1)[f].cpu(), k, n)
        near_ = (z.t >= z.j['beam'][:, None] - 5) & (z.t <= z.j['beam'][:, None] + 15)
        more[c] = dict(beam_to_both_ms=quant(10 * (z.j['both'] - z.j['beam'])[m & (z.j['both'] >= 0)].cpu(), (.05, .5, .95), 0), beam_to_both_mean_ms=r3(10 * (z.j['both'] - z.j['beam'])[m & (z.j['both'] >= 0)].float().mean()), beam_to_hold_ms=quant(10 * (z.j['hold'] - z.j['beam'])[m].cpu(), (.05, .5, .95), 0), moved_in_the_hand_mm=quant(1000 * z.moved[m].cpu(), (.5, .95, .99), 2), tilted_in_the_hand_deg=quant(torch.where(z.w, z.tilt, 0.).amax(1)[m].cpu(), (.5, .95, .99), 2), finger_speed_m_s=quant(z.h['finger'].amax(1)[m].cpu(), (.05, .5, .95)), motor_torque_Nm=quant(z.h['tau'].amax(1)[m].cpu(), (.05, .5, .95)),
                       place_off_the_plan_mm=top(1000 * off[..., :3].norm(dim=-1)), place_off_around_the_grasp_mm=quant(torch.where(near_ & w, 1000 * off[..., :3].norm(dim=-1), 0.).amax(1)[f].cpu(), (.5, .95, .99), 2), height_below_the_plan_around_the_grasp_mm=quant(torch.where(near_ & w, -1000 * off[..., 2], 0.).amax(1)[f].cpu(), (.5, .95, .99), 2), yaw_off_deg=top(off[..., 3].abs() / D), pitch_off_deg=top(off[..., 4].abs() / D), pitch_rate_over_the_limit=r3((z.j['over_ticks'][f] > 0).float().mean()),
                       jerk=quant(z.j['jerk'][f].cpu(), n=1), seconds=z.seconds, watch=z.watch)
    out['physics'] = more
    # ---- rules for 400 Hz
    c, a, b = out['compared']['D minus B'], more['B'], more['D']
    rules = dict(rates=all(c[k]['every motion']['low'] > -2 for k in ('held_once', 'kept_chosen_rule', 'kept_chosen_and_no_stop')), groups=all(c['kept_chosen_rule'][g]['low'] > -5 for g in ('thin_below_35_mm', 'fast_from_1_m_s', 'V1_alpha_from_30', 'V1_lowest_point_below_6_mm')), table_and_drops=all(c[k]['every motion']['high'] < 1 for k in ('table', 'dropped')),
                 details=abs(a['beam_to_both_ms'][1] - b['beam_to_both_ms'][1]) <= 5 and abs(a['moved_in_the_hand_mm'][1] - b['moved_in_the_hand_mm'][1]) <= 1 and abs(a['place_off_the_plan_mm'][1] - b['place_off_the_plan_mm'][1]) <= 1, time=b['seconds']['physics'] <= .5 * a['seconds']['physics'])
    out['400_Hz'] = rules | dict(passed=all(rules.values()))
    json.dump(out, open(F.RESULTS / 'verify.json', 'w'), indent=1)
    from .check_report import show
    show(out)
