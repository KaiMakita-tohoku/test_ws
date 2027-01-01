"""PPO on whole motions (actor5.py), physics with the new gripper, reward of g2 (V2: and the field). One actor, one Gaussian, eight motions per start.

  python -m ee_field_rl.train main RUN V0,V1 [UNTIL]     a main training of one or several variants in ONE simulator, up to UNTIL updates (25); the same command goes on after a stop. ONLY with the user's approval. Not run yet
  The variants share nothing but the physics: own actor, optimiser, random numbers, reward, advantage, update, files. Lane i of a round is start i // 8, draw i % 8 for every variant; in the simulator the variants take turns, so all lie equally far from the origin.
Rounds without any update of the weights (short check): check.py"""
import json
import math
import sys
import time

import torch

from ee_geometry_rl import config as K
from ee_geometry_rl import geometry as G
from ee_geometry_rl import train as TR
from ee_grasp_field import sim as S

from . import config as F
from . import field as Q
from . import leave as LV
from . import outline as OL
from . import place as PL
from . import sense as SE
from . import shortcut as SC
from . import physics as PH
from . import policy as PO
from . import trajectory as T
from .reward import reward

import actor5 as A
import main5 as M5
import train5 as T5

DEV = F.DEV
TIDY = True                                                                  # give memory that PyTorch keeps but does not use back after every round (after_n1.py loop). No number of a training depends on it. n1 and before: off
ROOM = 7.                                                                    # GB that must be free (or reserved and unused) before a round: 5.4 are used at most within one


class World(TR.World):
    """The judged physics of g1 .. g3 with a gripper of ee_grasp_field/sim.py. grip 'old': their gripper. spacing [m] between the environments, fast: physics.py."""

    def __init__(self, s, grip=F.GRIP, spacing=None, fast=None):
        self.N, self.grip = len(s['top']), grip
        fast = S.GRIPS[grip]['kind'] == 'crank' if fast is None else fast
        self.back, self.cfg = PH.make(grip, self.N, {k: s[k] for k in ('half', 'thick', 'd', 'h', 'm')}, T5.SIZES, F.SPACING if spacing is None else spacing, fast)
        self.series, self.record, self.fast, self.leaving = None, False, fast, False      # leaving: also measure the way to the exit (leave.py)

    def run(self, s, R, ticks, field=None, tg=None):
        """field, tg: the numbers of the field from what the gripper really did (reports only, never reward or observation). Besides: when both fingers touch, vertical speed from the beam until then. self.record: everything for verify.py -> self.kept."""
        import judge5
        was, step, seen, more = judge5.judge, self.back.advance, [], {}
        assert F.HOLD == dict(press='last', gap_ms=0)
        t0, self.seconds = time.time(), {}

        def advance(*a):
            step(*a)
            b = self.back
            ok, rel, slip, ax = PH.between(b)
            x = dict(both=(b.touch_body[:, 1:] > .05).all(1), ok=ok, last=(b.F[:, 1, 0] > PH.PRESS) & (b.F[:, 2, 0] > PH.PRESS), ax=ax)
            if self.fast:
                x['pressed'] = b.pressed
                if self.record:
                    x |= dict(mean=b.force_mean, rel=rel, slip=slip, tau=b.tau_max, finger=b.finger_speed)
            seen.append(x)

        def judge(O, *a, **k):
            self.seconds['physics'] = time.time() - t0
            h = {q: torch.stack([x[q] for x in seen], 1) for q in seen[0]}
            seen.clear()
            j = dict(was(O, *a, **k))
            if self.fast:                                                    # the judgement that forgives the last physics step: only motions in which it could say something else
                other = held(h, F.HOLD_ALSO)
                i = (other != O['held']).any(1).nonzero()[:, 0]
                y = j['held_after'].clone()
                if len(i):
                    y[i.cpu()] = was({q: v[i] for q, v in O.items()} | dict(held=other[i]), {q: v[i] if torch.is_tensor(v) and v.dim() and len(v) == self.N else v for q, v in a[0].items()}, *a[1:], **k)['held_after']
                j['held_after_also'] = y
            b, t2 = j['beam'].to(DEV), h['both']
            t = torch.arange(t2.shape[1], device=DEV)[None]
            m = t2 & (t >= b[:, None]) & (b >= 0)[:, None]
            both = torch.where(m.any(1), m.float().argmax(1), -1)
            w = (t >= b[:, None]) & (t <= torch.where(both >= 0, both, b + 9)[:, None]) & (b >= 0)[:, None]
            vz = O['v'].to(DEV)[..., 2]
            more.update(both=both, vz_low=torch.where(w, vz, 9.).amin(1), vz_high=torch.where(w, vz, -9.).amax(1), pitch_beam=O['p'].to(DEV)[torch.arange(len(b), device=DEV), b.clamp_min(0), 4])
            if self.leaving:
                more.update(LV.of_run(O, h['ax'], s, j['beam'], j['hold']))
                m = (t >= b[:, None]) & (t <= torch.where(both >= 0, both, j['hold'].to(DEV))[:, None]) & (b >= 0)[:, None]
                x, obj = O['obj'].to(DEV), s['obj'][:, None]
                more.update(sunk_mm=1000 * torch.where(m, obj[..., 2] - x[..., 2], 0.).amax(1), taken_along_mm=1000 * torch.where(m, (x - obj).norm(dim=-1), 0.).amax(1), pushed_mm=1000 * torch.where(t < b[:, None], (x - obj).norm(dim=-1), 0.).amax(1))
            if field is not None:
                q, ok, _ = field.local(O['p'].to(DEV), O['v'].to(DEV), tg, s)
                more.update(field_measured=field.m(field.inputs(q)), field_measured_ok=ok)
            if self.record:
                more['series'] = {k_: O[k_].cpu() for k_ in ('p', 'obj', 'ir', 'state')} | {k_: O[k_].half().cpu() for k_ in ('v', 'q', 'contact')} | {k_: (v if v.dtype == torch.bool else v.half()).cpu() for k_, v in h.items()}
            elif self.series is not None:
                i = self.series(j) if callable(self.series) else self.series
                more['series'] = {k_: O[k_][i.to(O[k_].device)].cpu() for k_ in ('p', 'v', 'q', 'state', 'obj', 'held', 'pref')} | dict(ax=h['ax'][i.to(DEV)].cpu(), pressed=h['pressed'][i.to(DEV)].cpu() if self.fast else None, lanes=i.cpu())
            self.seconds['judgement'] = time.time() - t0 - self.seconds['physics']
            return j
        judge5.judge, self.back.advance = judge, advance
        try:
            j = super().run(s, R, ticks)
        finally:
            judge5.judge, self.back.advance = was, step
        self.kept = more.pop('series', None)
        return j | more


def bridged(held, gap):
    """held [N, T] with the breaks of at most `gap` ticks between two holds filled."""
    if not gap:
        return held
    t = torch.arange(held.shape[1], device=held.device)[None].expand_as(held)
    last = torch.where(held, t, -10 ** 6).cummax(1).values
    nxt = torch.where(held, t, 10 ** 6).flip(1).cummin(1).values.flip(1)
    return held | (nxt - last - 1 <= gap)


def held(h, rule):
    """h: series of the contact [N, T]. The object lies between the fingers and moves with them (never bridged) AND both fingers press, where breaks of the force up to gap_ms do not count.
    press: last (force of the last physics step of the tick, as g1 .. g3), mean (mean force of the tick), or the least share of the tick in which both press."""
    p = rule['press']
    on = h['last'] if p == 'last' else (h['mean'] > PH.PRESS).all(-1) if p == 'mean' else h['pressed'] > 1e-3 if p == 0 else h['pressed'] >= p - 1e-3
    return h['ok'] & bridged(on, round(rule['gap_ms'] / 10))


def kl_new(actor, a, o):
    """KL old -> new of the pitch and of alpha alone, and where their means are (degrees; 5, 50, 95 % of the starts)."""
    with torch.no_grad():
        b, w = actor.dist(o), a['kind'].exp()
        g = (b['log_std'] - a['log_std'] + ((2 * a['log_std']).exp() + (a['mean'] - b['mean']).square()) / (2 * (2 * b['log_std']).exp()) - .5)[:, :, 0] * actor.use[None]
        mean = (a['mean'][:, :, 0] * w[..., None]).sum(1).clamp(-1, 1)
        qs = lambda v: [round(float(q), 1) for q in v.quantile(torch.tensor([.05, .5, .95], device=o.device))]
        return dict(kl_pitch=round(float((w * g[..., T.N_PITCH]).sum(1).mean()), 5), kl_alpha=round(float((w * g[..., T.N_ALPHA]).sum(1).mean()), 5), mean_pitch=qs(15 + 15 * mean[:, T.N_PITCH]), mean_alpha=qs(50 * mean[:, T.N_ALPHA]))


class Clock:
    """Seconds of the parts of an update; the GPU is waited for only here."""

    def __init__(self):
        self.s, self.t = {}, time.time()

    def __call__(self, name):
        torch.cuda.synchronize()
        now = time.time()
        self.s[name], self.t = self.s.get(name, 0.) + now - self.t, now


def memory():
    """GB. outside: everything on the card that is not PyTorch's: PhysX, renderer, CUDA itself, other programs."""
    g, (free, total) = 2 ** 30, torch.cuda.mem_get_info()
    o = dict(in_use=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(), largest_in_use=torch.cuda.max_memory_allocated(), largest_reserved=torch.cuda.max_memory_reserved(), outside=total - free - torch.cuda.memory_reserved())
    return {k: round(v / g, 2) for k, v in o.items()}


def observe(conf, s):
    return SE.observe(SE.truth(s), conf['sense']) if conf.get('sense') else T.observe(s)


def drawn(conf, s, u):
    """The starts of round u for a variant: where the object lies is a matter of the variant, everything else is the same for all."""
    return PL.mixed(s, conf['place'], u) if conf.get('place') else s


def store(x, f):
    """Whole or not at all: a stop while writing leaves the old file."""
    torch.save(x, f.with_suffix('.tmp'))
    f.with_suffix('.tmp').rename(f)


def woven(x, y=None):
    """Lanes of several variants in turn: list of [n, ..] -> [m n, ..]."""
    return torch.stack(x, 1).flatten(0, 1)


class Learner:
    """One variant: nothing in here is shared with another one."""

    def __init__(self, run, variant, inputs):
        self.run, self.variant, self.conf = run, variant, F.VARIANTS[variant]
        self.actor, self.gen, self.u = PO.actor(self.conf['form'], inputs, K.SEED), torch.Generator(device=DEV).manual_seed(M5.SEEDS[0] + K.SEED), 0
        self.opt = torch.optim.Adam(self.actor.parameters(), K.PPO['lr'])
        self.file, self.out = F.CACHE / f'{run}_{variant}_state.pt', F.RESULTS / f'{run}_{variant}'
        if self.file.exists():
            z = torch.load(self.file, map_location=DEV, weights_only=False)
            assert z['variant'] == variant and z['setting'] == setting(), 'made with other settings'
            assert z.get('conf') in (None, plain(self.conf)), 'made with another variant of this name'
            self.actor, _ = PO.load(z)
            self.opt = torch.optim.Adam(self.actor.parameters(), K.PPO['lr'])
            self.opt.load_state_dict(z['opt']), self.gen.set_state(z['gen'].cpu())
            self.u = z['update']
        else:
            assert not (self.out / 'log.jsonl').exists(), f'{self.out} exists already'
            self.out.mkdir(parents=True, exist_ok=True)
            json.dump(dict(variant=variant, **self.conf, **setting(), parameters=sum(p.numel() for p in self.actor.parameters())), open(self.out / 'config.json', 'w'), indent=1)
            self.save(f'{run}_{variant}_u0.pt')

    def save(self, name=None):
        store(PO.save(self.actor, self.opt, self.gen, self.u, self.variant, dict(setting=setting(), conf=plain(self.conf), next_starts=(f'main_starts_{self.u // 25}.pt', self.u % 25))), F.CACHE / name if name else self.file)

    def propose(self, s, o):
        with torch.no_grad():
            k, c, x = self.actor.draw(o, self.gen)
            return dict(k=k, c=c, x=x, plan=T.plans(s, k, x, self.conf['form']), gen=self.gen.get_state())

    def learn(self, o, z, clock):
        """PPO from the stored round z (action, reward, random state after the draw): the same after a stop as without."""
        self.gen.set_state(z['gen'].cpu())
        k, c, x, r = (z[q].to(DEV) for q in ('kind', 'part_of_the_mixture', 'action', 'r'))
        with torch.no_grad():
            old = {h: v.clone() for h, v in self.actor.dist(o).items()}
        adv = A.advantage(r.view(-1, K.GROUP)).reshape(-1)
        clock('advantage')
        l = {h: round(v, 5) for h, v in A.update(self.actor, self.opt, o, k, c, x, adv, gen=self.gen, **{h: v for h, v in K.PPO.items() if h != 'lr'}).items()}
        assert all(bool(torch.isfinite(w).all()) for w in self.actor.parameters()), 'weights not finite'
        l = dict(update_=l) | kl_new(self.actor, old, o)
        clock('ppo')
        self.u += 1
        return l


def plain(x):
    return json.loads(json.dumps(x))


def setting():
    """Everything besides the variant that a training depends on."""
    return dict(shared=F.G2, grip=F.GRIP, spacing=F.SPACING, hold=F.HOLD, W=dict(K.W), PPO=dict(K.PPO), seed=K.SEED, starts=K.STARTS, group=K.GROUP, before=list(F.BEFORE), behind=list(F.BEHIND), evaluation=F.EVALUATION)


def worth_seeing(n, m, u):
    """Lanes whose time series are kept every few updates: failures, usual ones, odd ones (far off the plan)."""
    def pick(j):
        g, out = torch.Generator().manual_seed(u), []
        bad, odd = ~j['held_after'].bool().cpu(), j['contact'].cpu()
        for v in range(m):
            i = torch.arange(v, n * m, m)
            some = lambda w, q: w[torch.randperm(len(w), generator=g)[:q]]
            out += [some(i[bad[i] & (j['beam'].cpu()[i] >= 0)], F.KEEP['failed']), some(i[~bad[i]], F.KEEP['usual']), i[odd[i].argsort(descending=True)[:F.KEEP['odd']]]]
        return torch.cat(out).unique()
    return pick


def spread(q, j):
    """How the motions of a round were distributed: planned grasp, speeds, what the judgements said. Reports only."""
    P, f = q['plan'], q['plan']['fine']
    y, n, d = T.T.to_plan(q['x']), torch.arange(len(f), device=DEV), 180 / 3.141592653589793
    i = ((P['tg'] * 100).round().long() - 1).clamp(0, P['R'][1].shape[1] - 1)
    qs = lambda v, w=f: [round(float(z), 3) for z in v[w].float().quantile(torch.tensor([.05, .25, .5, .75, .95], device=DEV))] if bool(w.any()) else None
    share = lambda v, w=f: round(float(v[w].float().mean()), 4) if bool(w.any()) else None
    got = f & j['held_after'].bool()
    o = dict(pitch_deg=qs(P['grasp'][:, 4] * d), alpha_deg=qs(P['alpha'] * d), alpha_size_deg=qs(P['alpha'].abs() * d), across_number=qs(y[:, T.G0 + 1]), height_number=qs(y[:, T.G0 + 2]), speed_planned=qs(P['R'][1][n, i, :2].norm(dim=-1)), v_hold=qs(j['v_hold'], got), slowest=qs(j['slowest'], got), grasp_and_never_below={str(v): round(float((got & (j['slowest'] >= v) & (j['turn'] <= 90)).float().mean()), 4) for v in F.SPEEDS}, seconds=qs(P['ticks'] * F.DT))
    if 'over_ticks' in j:
        o['pitch_rate_over_the_limit'] = dict(share=share(j['over_ticks'] > 0), ticks=qs(j['over_ticks'], f & (j['over_ticks'] > 0)))
    if 'exit' in j:
        w = LV.slowest(j)
        o['until_the_exit'] = dict(never_below={str(v): round(float((got & (w >= v)).float().mean()), 4) for v in F.SPEEDS}, flow=round(float((LV.flow(j) * f).mean()), 4), slowest=qs(w, got), missing_seconds=qs(LV.short(j), got), **(dict(slowest_real_minus_plan=qs(j['low_real'] - j['low_plan'], got & (j['exit'] >= 0)), slower_than_planned_by_0_02=share(j['low_real'] < j['low_plan'] - .02, got & (j['exit'] >= 0)), largest_dip_below_the_plan=qs(j['dip'], got & (j['exit'] >= 0))) if 'dip' in j else {}), slowest_by_section={k: qs(torch.nan_to_num(j[f'low_{k}'], nan=9.), got & torch.isfinite(j[f'low_{k}'])) for k in ('grasp', 'board', 'way')})
    if 'held_after_also' in j:
        o['judgements'] = dict(strict=round(float(got.float().mean()), 4), forgiving=round(float((f & j['held_after_also'].bool()).float().mean()), 4), only_forgiving=int((f & j['held_after_also'].bool() & ~got).sum()), only_strict=int((got & ~j['held_after_also'].bool()).sum()))
    return o


def ways_of(way, part, x, j, alpha, alone):
    """V8: what the cost of ways was made of in a round, which share every term has in the differences between the motions of one start, alpha at its limit, held until the exit. Reports only. alone: the first version of the measure, for the label of the reports."""
    f = part['not_allowed'] == 0
    qs = lambda v, w=f: [round(float(z), 4) for z in v[w].float().quantile(torch.tensor([.25, .5, .75, .9, .95], device=DEV))] if bool(w.any()) else None
    share = lambda v: round(float(v[f].float().mean()), 4)
    got = f & j['held_after'].bool()
    inside = lambda v: round(float(v.view(-1, K.GROUP).var(1).mean().sqrt()), 4)
    return dict(**{k: dict(mean=round(float(way[k][f].mean()), 4), quantiles=qs(way[k]), over_5_cm=share(way[k] > .05)) for k in ('saved', 'before', 'behind', 'paid_m')}, cost=qs(-part['deep']), short_cut=share(alone['saved'] > SC.CUT), short_cut_whole=share(way['saved'] > SC.CUT), spread_within_a_start={k: inside(v) for k, v in part.items()} | dict(reward=inside(sum(part.values()))),
                alpha_at_the_limit=share(alpha.abs() >= 49 * math.pi / 180), held_to_the_exit=round(float((got & (j['exit'] >= 0) & (j['gap'] <= LV.GAP)).float().mean()), 4), v_beam=qs(j['v_beam'], got), pushed_over_2_mm=share(j['pushed_mm'] > 2), sunk_over_2_mm=share(j['sunk_mm'] > 2))


def by_place(shares, u, fine, j, r):
    """The motions of a round by the place of the object."""
    k = PL.places(K.STARTS, shares, u)[0].repeat_interleave(K.GROUP).to(DEV)
    o, got = {}, fine & j['held_after'].bool()
    for i, e in enumerate(shares):
        m = k == i
        n = lambda x: round(float(x[m].float().mean()), 4) if bool(m.any()) else None
        o[e] = dict(motions=int(m.sum()), not_allowed=n(~fine), grasp=n(got), closed_on_nothing=n(fine & (j['why'] == 3)), lost=n(fine & (j['why'] == 4)), pushed=n(fine & (j['why'] == 2)), table=n(fine & (j['contact'] > 2.)), reward=n(r))
        if 'sunk_mm' in j:
            w = LV.slowest(j)
            o[e] |= dict(sunk_more_than_2_mm=n(fine & (j['sunk_mm'] > 2)), sunk_and_not_held=n(fine & (j['sunk_mm'] > 2) & ~got), moved_before_the_beam=n(fine & (j['pushed_mm'] > 2)), hold_broken_on_the_way=n(got & (j['gap'] > LV.GAP)), **{f'to_the_exit_{v}': n(got & (w >= v)) for v in (.2, .5)})
    return o


def finished(run, variants, until):
    """Every variant has done all updates, was saved, and its log has one line for each."""
    for v in variants:
        z = [torch.load(F.CACHE / f, map_location='cpu', weights_only=False)['update'] for f in (f'{run}_{v}_state.pt', f'{run}_{v}_u{until}.pt')]
        L = [json.loads(x)['update'] for x in open(F.RESULTS / f'{run}_{v}/log.jsonl')]
        assert z == [until, until] and L == list(range(until)), (v, z, L)
    json.dump(dict(run=run, variants=list(variants), updates=until), open(F.CACHE / f'{run}_{until}_finished.json', 'w'))
    print('FINISHED', run, variants, until)


def learn(run, variants, until=25):
    """One round after the other: all variants draw and plan, ONE run of the simulator, rewards, one file with the rounds of all variants, then the update of each variant. A stop at any place loses at most the round or the update that was running."""
    n = K.STARTS * K.GROUP
    pool = {g: torch.load(K.OLD_CACHE / f'main_starts_{g}.pt', weights_only=False) for g in range((until - 1) // 25 + 1)}
    m, first = len(variants), T5.ready(pool[0][0])
    assert all(F.VARIANTS[v].get('ready', True) for v in variants), 'designed only, not to be trained'
    L = [Learner(run, v, observe(F.VARIANTS[v], first).shape[1]) for v in variants]
    assert max(q.u for q in L) - min(q.u for q in L) <= 1, 'the variants are more than one round apart'
    rounds = F.CACHE / f'{run}_rounds'
    rounds.mkdir(exist_ok=True)
    world = None
    with PH.Watch() as look:
        while min(q.u for q in L) < until:
            u, f = min(q.u for q in L), rounds / f'{min(q.u for q in L)}.pt'
            clock, t0, seen = Clock(), time.time(), (len(look.gpu), len(look.cpu))
            s = T5.ready(pool[u // 25][u % 25])
            S_ = [TR.tiled(drawn(l.conf, s, u), K.STARTS) for l in L]
            O_ = [observe(l.conf, x) for l, x in zip(L, S_)]
            if not f.exists():
                assert all(q.u == u for q in L), 'the round of a finished update is missing'
                if world is None:
                    t1, s1 = time.time(), TR.tiled(first, K.STARTS)
                    two = {k: woven([v] * m) if torch.is_tensor(v) and v.dim() and len(v) == n else v for k, v in s1.items()}
                    import subprocess
                    assert subprocess.run(['nvidia-smi'], capture_output=True).returncode == 0, 'driver not usable: PhysX would go on with the CPU'
                    world = World(two)
                    world.leaving = any(l.conf.get('flow') for l in L)
                    print('READY', m * n, 'lanes', round(time.time() - t1), 's', flush=True)
                    clock, t0 = Clock(), time.time()
                Q_ = [q.propose(s, o) for q, s, o in zip(L, S_, O_)]
                clock('plans')
                G_ = [G.costs(q['plan'], s) for q, s in zip(Q_, S_)]
                clock('geometry')
                free = (torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 2 ** 30
                assert free > ROOM, f'STOPPED before round {u}: only {free:.1f} GB of the GPU left; the last saved state is whole'
                T_ = max(q['plan']['R'][0].shape[1] for q in Q_)
                R = [woven([torch.nn.functional.pad(q['plan']['R'][i], (0, 0, 0, T_ - q['plan']['R'][i].shape[1])) for q in Q_]) for i in range(4)]
                two = {k: woven([s[k] for s in S_]) if torch.is_tensor(v) and v.dim() and len(v) == n else v for k, v in S_[0].items()}
                world.series = worth_seeing(n, m, u) if u % F.KEEP['every'] == 0 else None
                J = {k: v.to(DEV) for k, v in world.run(two, R, woven([q['plan']['ticks'] for q in Q_])).items()}
                torch.cuda.synchronize()
                clock.s |= world.seconds
                clock.t = time.time()
                del R
                Z = {}
                for i, (l, q, geo, s, o) in enumerate(zip(L, Q_, G_, S_, O_)):
                    j = {k: v[i::m] for k, v in J.items()}
                    said = Q.Field()(q['plan'], s)[:2] if l.conf['field'] else None
                    way = SC.measure(q['plan'], OL.rectangle(s), s, whole=l.conf.get('whole', False)) if l.conf.get('short') else None
                    r, part = reward(j, q['plan'], geo, l.conf['field'], said, l.conf.get('flow'), way, l.conf.get('short', 0.))
                    assert bool(torch.isfinite(r).all()), 'rewards not finite'
                    cpu = lambda d: {h: v.cpu() for h, v in d.items() if torch.is_tensor(v)}
                    side = M5.side_of(s)
                    lim = T.M.limits(s['v_max'])
                    top = [round(float(((T.M.groups(z).amax(1) / lim[:, h]).amax(1) * q['plan']['fine']).max()), 3) for h, z in enumerate(q['plan']['R'][1:])]
                    assert max(top) < 1.1, top
                    fig = TR.figures(dict(o=o, k=q['k'], c=q['c'], x=q['x'], plan=q['plan'], geo=geo, j=j, r=r, part=part, side=side), l.actor)
                    if l.conf.get('place'):
                        fig['places'] = by_place(l.conf['place'], u, q['plan']['fine'], j, r)
                    fig |= dict(largest_share_of_the_limits=top, distribution=spread(q, j))
                    if l.conf.get('whole'):
                        fig['ways'] = ways_of(way, part, q['x'], j, q['plan']['alpha'], SC.measure(q['plan'], OL.rectangle(s), s))
                    Z[l.variant] = dict(update=u, starts=(f'main_starts_{u // 25}.pt', u % 25), variant=l.variant, form=l.conf['form'], kind=q['k'].cpu(), part_of_the_mixture=q['c'].cpu(), action=q['x'].cpu(), r=r.cpu(), part=cpu(part), judged=cpu(j), geo=cpu(geo), fine=q['plan']['fine'].cpu(), tg=q['plan']['tg'].cpu(), ticks=q['plan']['ticks'].cpu(), grasp=q['plan']['grasp'].cpu(), alpha=q['plan']['alpha'].cpu(), side=side.cpu(), gen=q['gen'], figures=fig)
                clock('rewards')
                store(dict(variants=list(variants), rounds=Z), f)
                if world.kept:
                    store(dict(world.kept, variants=list(variants), update=u), rounds / f'{u}_series.pt')
                clock('saving')
                mem = memory()
                del Q_, G_, J
                if TIDY:
                    del Z, q, geo, s, o, j, r, part, said, way, side, lim, fig, two
                    torch.cuda.empty_cache()
                mem |= {f'after_{k}': v for k, v in memory().items()}
                torch.cuda.reset_peak_memory_stats()
            else:
                mem = {}
                print('ROUND', u, 'was run before the stop', flush=True)
            Z = torch.load(f, map_location='cpu', weights_only=False)
            assert Z['variants'] == list(variants)
            for q, o in zip(L, O_):
                if q.u > u:
                    continue
                z = Z['rounds'][q.variant]
                assert z['update'] == u and z['variant'] == q.variant
                l = dict(update=u, **z['figures']) | q.learn(o, z, clock)
                known = [json.loads(x)['update'] for x in open(q.out / 'log.jsonl')] if (q.out / 'log.jsonl').exists() else []
                if u not in known:
                    open(q.out / 'log.jsonl', 'a').write(json.dumps(l) + '\n')
                if q.u % 5 == 0:
                    q.save(f'{run}_{q.variant}_u{q.u}.pt')
                q.save()                                                     # last: a stop before this repeats the update from the same round
                a = l['all']
                print('UPDATE', q.variant, q.u, 'reward', a['reward'], 'grasp', a['strict_grasp'], 'no stop', a['grasp_no_stop'], 'v', a['v_hold'], 'rear', a['rear'], 'kl', l['update_']['kl'], 'alpha', l['mean_alpha'], 'pitch', l['mean_pitch'], flush=True)
                clock('saving')
            g = torch.tensor(look.gpu[seen[0]:] or [[0., 0.]])
            row = dict(update=u, all=round(time.time() - t0, 1), **{k: round(v, 2) for k, v in clock.s.items()}, gpu_percent=round(float(g[:, 0].mean()), 1), gpu_memory_gb=round(float(g[:, 1].max()) / 1024, 1), cores_percent=[round(float(x), 1) for x in torch.tensor(look.cpu[seen[1]:] or [[0.]]).mean(0)], memory_gb=mem)
            open(rounds / 'seconds.jsonl', 'a').write(json.dumps(row) + '\n')
            print('SECONDS', json.dumps(row), flush=True)
    print('DONE', until, flush=True)
    S.leave()


if __name__ == '__main__':
    assert sys.argv[1] in ('main', 'finished'), 'only a main training, with approval'
    (learn if sys.argv[1] == 'main' else finished)(sys.argv[2], sys.argv[3].split(','), int(sys.argv[4]) if len(sys.argv) > 4 else 25)
