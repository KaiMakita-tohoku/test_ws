"""Numbers and figures of the short check (check.py report). Failures of the plan (outside of the limits) and of the physics are in every rate unless `of those run` is said."""
import json
import math

import torch

from . import config as F
from . import field as Q
from .check import WAYS, r3

D, WHY = math.pi / 180, ('', 'table', 'pushed', 'empty', 'drop', 'outside', 'time', 'no beam')


def quant(x, p=(.05, .5, .95), n=3):
    return [round(float(v), n) for v in x.float().quantile(torch.tensor(p))] if len(x) else None


def auc(p, y):
    r = torch.empty_like(p).scatter_(0, p.argsort(), torch.arange(1., len(p) + 1))
    a, b = int(y.sum()), int((~y).sum())
    return r3((r[y].sum() - a * (a + 1) / 2) / (a * b)) if a and b else None


def read(name):
    z = torch.load(F.CACHE / f'{name}.pt', weights_only=False)
    z = {k: v.detach() if torch.is_tensor(v) else {q: x.detach() if torch.is_tensor(x) else x for q, x in v.items()} if isinstance(v, dict) else v for k, v in z.items()}
    j, f = z['judged'], z['fine']
    z['got'] = f & j['held_after'].bool()
    z['flow'] = z['got'] & (j['slowest'] >= .2) & (j['turn'] <= 90)
    z['closed'] = f & (j['both'] >= 0) & (j['beam'] >= 0)
    # what the search called a grasp: a hold at all. The strict success also needs the way out (no contact with the board, exit reached, held for one second behind the end)
    z['held'] = f & j['held_once'].bool()
    return z


def groups(z, v):
    d, g = z['d'], {}
    for a, b in ((.03, .035), (.035, .04), (.04, .045), (.045, .051)):
        g[f'diameter {1000 * a:.0f} .. {1000 * min(b, .05):.0f} mm'] = (d >= a) & (d < b)
    sp = z['numbers']['v']
    for a, b in ((.2, .5), (.5, .75), (.75, 1.), (1., 1.25), (1.25, 1.51)):
        g[f'speed {a} .. {b if b < 1.5 else 1.5}'] = (sp >= a) & (sp < b)
    if v == 'V1':
        al, pg = z['alpha'].abs() / D, z['grasp'][:, 4] / D
        for a, b in ((0, 10), (10, 20), (20, 35), (35, 51)):
            g[f'alpha {a} .. {min(b, 50)}'] = (al >= a) & (al < b)
        for a, b in ((0, 5), (5, 10), (10, 20), (20, 31)):
            g[f'pitch {a} .. {min(b, 30)}'] = (pg >= a) & (pg < b)
        low = 1000 * z['numbers']['clear']
        for a, b in ((0, 6), (6, 11), (11, 25)):
            g[f'lowest point {a} .. {b} mm'] = (low >= a) & (low < b)
    return g


def one(z, v):
    j, f, c, g = z['judged'], z['fine'], z['closed'], z['got']
    rate = lambda m: dict(motions=int(m.sum()), strict_grasp=r3(g[m].float().mean()), grasp_no_stop=r3(z['flow'][m].float().mean()), hold_at_all=r3(z['held'][m].float().mean()))
    t = lambda k: (j[k] - 1 - (z['tg'] * 100).round())[c].float() * .01
    ps, ran = z['numbers'], {k: rate(m & f) for k, m in groups(z, v).items()}
    limits = z['figures']
    y, p, ok, pm = z['held'], z['said'], z['trusted'] & f, j['field_measured']
    def judged(q, m, y):
        w = m & (q >= .9)
        return dict(motions=int(m.sum()), auc=auc(q[m], y[m]), log_loss=r3(-(torch.where(y, q, 1 - q)[m].clamp_min(1e-3).log()).mean()), said=r3(q[m].mean()), was=r3(y[m].float().mean()), called_90=int(w.sum()), of_them_were=r3(y[w].float().mean()), below_90_but_held=r3(y[m & (q < .9)].float().mean()))
    back = z['side'] == 2
    return dict(all=rate(f | True), of_those_run=rate(f), plans_within_the_limits=r3(f.float().mean()), by_side={n: rate(z['side'] == i) for i, n in enumerate(('front', 'side', 'behind'))}, groups_of_those_run=ran,
                why_of_those_run={WHY[i]: r3((j['why'][f] == i).float().mean()) for i in range(1, 8)}, table_contact=r3((j['contact'][f] > 2).float().mean()),
                around=dict(behind_and_grasped_without_crossing_the_board=r3((g & ~z['geo']['crossing'])[back].float().mean()), behind_crossing=r3(z['geo']['crossing'][back & f].float().mean()), no_stop_too=r3((z['flow'] & ~z['geo']['crossing'])[back].float().mean())),
                times_s=dict(beam_to_both=quant((j['both'] - j['beam'])[c] * .01), planned_grasp_to_beam=quant(t('beam'), (.001, .05, .5, .95, .999)), planned_grasp_to_both=quant(t('both'), (.001, .05, .5, .95, .999)), planned_grasp_to_still=quant(t('shut'), (.001, .05, .5, .95, .999)), planned_grasp_to_hold=quant(t('hold')[j['hold'][c] >= 0], (.001, .05, .5, .95, .999))),
                outside_of_the_still_pitch=r3(((t('beam') < -(F.BEFORE[0] + F.BEFORE[1] / ps['v'][c])) | (t('shut') > F.BEHIND[0] + F.BEHIND[1] / ps['v'][c])).float().mean()),
                speed_at_the_hold=quant(j['v_hold'][g]), speed_planned=quant(ps['v'][f]), vertical_speed_beam_to_both=[quant(j['vz_low'][c]), quant(j['vz_high'][c])],
                pitch=dict(asked=quant((15 + 15 * z['action'][:, 28].clamp(-1, 1))[f], n=1), planned=quant(z['grasp'][f, 4] / D, n=1), brought_nearer_for_lack_of_time=r3((z['cut'][f] > D).float().mean()), measured_at_the_beam=quant(j['pitch_beam'][c] / D, n=1)) if v == 'V1' else None,
                alpha=quant(z['alpha'][f] / D, n=1), aim_mm=quant(1000 * ps['side'][f], n=1), aim_against_the_usual_mm=quant(1000 * (ps['side'] - .042 * torch.sin(z['alpha']))[f], n=1), lowest_point_mm=quant(1000 * ps['clear'][f], n=1),
                jerk=quant(j['jerk'][f], n=1), jerk_yaw=quant(j['jerk_yaw'][f], n=1), jerk_pitch=quant(j['jerk_pitch'][f], n=1), seconds=quant(z['ticks'][f] * .01, n=1), reward=r3(z['r'].mean()), rear=r3(z['geo']['rear'][f].mean()), deep=r3(z['geo']['deep'][f].mean()),
                field=dict(trusted_of_those_run=r3(ok[f].float().mean()), planned_curve_against_the_hold=judged(p, ok, y), measured_motion_against_the_hold=judged(pm, ok & j['field_measured_ok'].bool(), y), not_trusted_hold=r3(y[f & ~ok].float().mean()), planned_against_strict=judged(p, ok, g)), physics_seconds=z['seconds'], memory_gb=round(z['memory_gb'], 1))


def v2(z, w=.05):
    """The reward of V2 from the motions and physics of V1."""
    m = z['fine'] & z['trusted'] & ~z['got']
    c = torch.where(m, w * Q.cost(z['said']), 0.)
    r1, r2, B = z['r'], z['r'] - c, 8
    a, b = r1.view(-1, B), r2.view(-1, B)
    adv = lambda q: q - (q.sum(1, keepdim=True) - q) / (B - 1)
    lt, l2 = (torch.sign(q[:, :, None] - q[:, None]) for q in (a, b))
    iu = torch.triu(torch.ones(B, B, dtype=torch.bool), 1)
    alt = {}
    for lab, k in {'grasps pay too': z['fine'] & z['trusted'], 'as proposed': m}.items():
        q = z['said'][k]
        alt[lab] = dict(paying=r3((k & (z['said'] < .9)).float().mean()), mean_cost=r3((w * Q.cost(q)).sum() / len(k)))
    gm = z['got']
    return dict(weight=w, motions_that_pay=r3((c > .001).float().mean()), mean_cost_of_those=r3(c[c > .001].mean()), largest=r3(c.max()), order_of_pairs_changed=r3((lt != l2)[:, iu].float().mean()), correlation_of_the_advantages=r3(torch.corrcoef(torch.stack((adv(a).flatten(), adv(b).flatten())))[0, 1]), advantage_spread=dict(V1=r3(adv(a).std()), V2=r3(adv(b).std())),
                grasps_never_pay=bool(c[gm].abs().max() == 0), worst_reward_of_a_plan_that_was_run=r3(r2[z['fine']].min()), reward_of_a_plan_outside_of_the_limits=r3(r2[~z['fine']].max()), worst_grasp=r3(r2[gm].min()), best_failure=r3(r2[z['fine'] & ~gm].max()), starts_in_which_a_failure_beats_a_grasp=r3(((torch.where(gm, r2, 9.).view(-1, B).amin(1)) < (torch.where(z['fine'] & ~gm, r2, -9.).view(-1, B).amax(1))).float().mean()), alternatives=alt)


def ways(z):
    n, j = z['n'], z['judged']
    s = lambda k: k.view(len(WAYS), n)
    both, out = s(z['fine']).all(0), {}
    g, w = s(z['got']), s(z['flow'])
    for i, k in enumerate(WAYS):
        d = (g[i].float() - g[0].float())[both]
        c = both & s(z['closed'])[i]
        out[k] = dict(motions=int(both.sum()), strict_grasp=r3(g[i][both].float().mean()), minus_g2=[r3(d.mean()), r3(1.96 * d.std() / len(d) ** .5)], grasp_no_stop=r3(w[i][both].float().mean()), table=r3((s(j['contact'])[i][both] > 2).float().mean()), table_planned=r3((s(j['why'])[i][both] == 1).float().mean()), vertical_speed=[quant(s(j['vz_low'])[i][c]), quant(s(j['vz_high'])[i][c])], jerk=quant(s(j['jerk'])[i][both], n=1), within_the_limits=r3(s(z['fine'])[i].float().mean()))
    return out


def lost_later():
    """Held, nothing else wrong, and lost before the end: a matter of the motion or of the simulator? By the distance of the lane from the origin of the simulated world (positions are 32 bit numbers: 8 um steps up to 128 m, 15 um beyond), and the same plans once more in a small run (again.pt)."""
    Z, N, out = [read('round_V0'), read('round_V1')], 8192, {}
    c = math.ceil(math.sqrt(N))
    i = torch.arange(N)
    far = torch.maximum((i // c - (math.ceil(N / c) - 1) / 2).abs(), (i % c - (c - 1) / 2).abs()) * 4. >= 128
    for m, (v, z) in enumerate(zip(('V0', 'V1'), Z)):
        ok, w = z['fine'] & (z['judged']['why'] == 0), far[m * 4096:(m + 1) * 4096]
        lost = ok & ~z['got']
        q = lambda k: dict(motions=int(k.sum()), lost=r3(lost[k].float().mean()))
        d, sp = z['d'], z['numbers']['v']
        out[v] = dict(nearer_than_128_m=q(ok & ~w), farther=q(ok & w), thin_below_35_mm=q(ok & (d < .035)), thicker=q(ok & (d >= .035)), thin_and_faster_than_075=q(ok & (d < .035) & (sp > .75)), strict_grasp_of_those_run_near=r3(z['got'][z['fine'] & ~w].float().mean()), strict_grasp_of_those_run_far=r3(z['got'][z['fine'] & w].float().mean()))
    a = torch.load(F.CACHE / 'again.pt', weights_only=False)
    now, was = ~a['judged']['held_after'].bool(), a['rows'][:, 2] == 1
    for m, v in enumerate(('V0', 'V1')):
        w = a['rows'][:, 0] == m
        out[v]['same_plans_in_a_run_of_460_lanes'] = dict(lost_before=int((was & w).sum()), of_them_lost_again=int((was & w & now).sum()), kept_before=int((~was & w).sum()), of_them_lost_now=int((~was & w & now).sum()))
    # what became of the objects of that small run
    import pose as P
    S, j, s, h = a['series'], a['judged'], a['scene'], a['series']['held'].bool()
    n, T, e = torch.arange(len(h)), h.shape[1], (a['ticks'] + 99).clamp_max(h.shape[1] - 1)
    R = P.matrix(S['p'][..., 3].flatten(), S['p'][..., 4].flatten())
    rel = (R.transpose(1, 2) @ (S['obj'] - S['p'][..., :3]).flatten(0, 1)[..., None])[..., 0].view(*h.shape, 3)
    b, t = j['hold'].clamp_min(0), torch.arange(T)[None]
    w, run, gap = (t >= b[:, None]) & (t <= e[:, None]), torch.zeros(len(h)), torch.zeros(len(h))
    for k in range(T):
        run = torch.where(~h[:, k] & w[:, k], run + 1, 0.)
        gap = torch.maximum(gap, run)
    there = (rel[n, e].norm(dim=-1) < .06) & (S['obj'][n, e, 2] - s['top'] - s['h'] / 2 > .05)
    moved = 1000 * (rel[n, e] - rel[n, (b + 20).clamp_max(T - 1)]).norm(dim=-1)
    out['small_run'] = dict(judged_as_lost=int(now.sum()), object_still_in_the_hand_one_second_after_the_end=int((now & there).sum()), only_breaks_of_1_to_3_ticks=int((now & there & (gap >= 1) & (gap <= 3)).sum()), moved_in_the_hand_mm=quant(moved[now & there], (.5, .95), 1), grasps_judged_as_kept_that_were_in_the_hand=r3(there[~now].float().mean()))
    return out


def online():
    """One start, one motion: seconds from the observation to the reference."""
    import time
    import train5 as T5
    from . import check as C, policy as PO, trajectory as T
    out = {}
    for v in ('V0', 'V1'):
        f = F.VARIANTS[v]['form']
        s = T5.ready(C.pool(0))
        a, tm, g = PO.actor(f, T.observe(s).shape[1]), [], Q.Field()
        for i in range(80):
            q = {k: x[i:i + 1] if torch.is_tensor(x) and x.dim() and len(x) == 512 else x for k, x in s.items()}
            torch.cuda.synchronize()
            t = time.time()
            with torch.no_grad():
                k, _, x = a.most_likely(T.observe(q))
                p = T.plans(q, k, x, f)
                torch.cuda.synchronize()
                t1 = time.time()
                g(p, q)
                torch.cuda.synchronize()
            tm.append((1000 * (t1 - t), 1000 * (time.time() - t1)))
        tm = torch.tensor(tm[20:])
        out[v] = dict(policy_and_curve_ms=quant(tm[:, 0], (.5, .95), 1), field_ms=quant(tm[:, 1], (.5, .95), 1))
    return out


def main():
    Z = {v: read(f'round_{v}') for v in ('V0', 'V1')}
    a, b = Z['V0'], Z['V1']
    diff = lambda k: (lambda d: [r3(d.mean()), r3(1.96 * d.view(-1, 8).mean(1).std() / 512 ** .5)])(b[k].float() - a[k].float())
    out = dict(note=__doc__, budget=[json.loads(l) for l in open(F.RESULTS / 'runs.jsonl')], ways=ways(read('ways')), **{v: one(z, v) for v, z in Z.items()}, V1_minus_V0={k: diff(k) for k in ('got', 'flow', 'held', 'fine')}, V2_from_V1=v2(b), held_and_lost_later=lost_later(), online=online())
    json.dump(out, open(F.RESULTS / 'check.json', 'w'), indent=1)
    show(out)


def show(o, pre=''):
    for k, v in o.items():
        if isinstance(v, dict) and any(isinstance(x, dict) for x in v.values()):
            print(pre + k), show(v, pre + '  ')
        else:
            print(pre + k, json.dumps(v))
