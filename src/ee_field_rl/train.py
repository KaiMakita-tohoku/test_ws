"""PPO on whole motions (actor5.py), physics with the new gripper, reward of g2 (V2: and the field). One actor, one Gaussian, eight motions per start.

  python -m ee_field_rl.train main RUN VARIANT G     part G (0 ..) of a main training: the 25 rounds of starts of main_starts_<G>.pt; goes on from cache/<RUN>_state.pt. ONLY with the user's approval. Not run yet
Rounds without any update of the weights (short check): check.py"""
import json
import sys
import time

import torch

from ee_geometry_rl import config as K
from ee_geometry_rl import geometry as G
from ee_geometry_rl import train as TR
from ee_grasp_field import sim as S

from . import config as F
from . import field as Q
from . import policy as PO
from . import trajectory as T
from .reward import reward

import actor5 as A
import main5 as M5
import train5 as T5

DEV = F.DEV


class World(TR.World):
    """The judged physics of g1 .. g3 with a gripper of ee_grasp_field/sim.py. grip 'old': their gripper."""

    def __init__(self, s, grip=F.GRIP):
        self.N, self.grip = len(s['top']), grip
        self.cfg = S.config(grip, self.N, seed=T5.SIZES)
        self.back = S.backend(grip, self.cfg, {k: s[k] for k in ('half', 'thick', 'd', 'h', 'm')})
        self.series = None

    def run(self, s, R, ticks, field=None, tg=None):
        """field, tg: the numbers of the field from what the gripper really did (reports only, never reward or observation). Besides: when both fingers touch, vertical speed from the beam until then."""
        import judge5
        was, step, touch, more = judge5.judge, self.back.advance, [], {}

        def advance(*a):
            step(*a)
            touch.append((self.back.touch_body[:, 1:] > .05).all(1))

        def judge(O, *a, **k):
            j = was(O | dict(held=bridged(O['held'], F.GAP)), *a, **k)
            b, t2 = j['beam'].to(DEV), torch.stack(touch, 1)
            t = torch.arange(t2.shape[1], device=DEV)[None]
            m = t2 & (t >= b[:, None]) & (b >= 0)[:, None]
            both = torch.where(m.any(1), m.float().argmax(1), -1)
            w = (t >= b[:, None]) & (t <= torch.where(both >= 0, both, b + 9)[:, None]) & (b >= 0)[:, None]
            vz = O['v'].to(DEV)[..., 2]
            more.update(both=both, vz_low=torch.where(w, vz, 9.).amin(1), vz_high=torch.where(w, vz, -9.).amax(1), pitch_beam=O['p'].to(DEV)[torch.arange(len(b), device=DEV), b.clamp_min(0), 4])
            if field is not None:
                q, ok, _ = field.local(O['p'].to(DEV), O['v'].to(DEV), tg, s)
                more.update(field_measured=field.m(field.inputs(q)), field_measured_ok=ok)
            if self.series is not None:
                i = self.series
                more['series'] = {k_: O[k_][i.to(O[k_].device)].cpu() for k_ in ('p', 'v', 'q', 'state', 'obj', 'held', 'pref')}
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


def one_round(world, actor, s, gen, variant, field=None, numbers=None, know=None, form=None):
    """Draw, plan, run, reward. numbers (k, x): given ones. know: scene as the policy believes it to be (sizes with errors)."""
    f, w, sync = form or F.VARIANTS[variant]['form'], F.VARIANTS[variant]['field'], lambda: (torch.cuda.synchronize(), time.time())[1]
    with torch.no_grad():
        t0, b = sync(), know or s
        o = T.observe(b)
        k, c, x = actor.draw(o, gen) if numbers is None else (*numbers[:1], None, numbers[1])
        plan = T.plans(b, k, x, f)
        t1 = sync()
        geo = G.costs(plan, s)
        said = field(plan, b) if field is not None else None
        t2 = sync()
        j = world.run(s, plan['R'], plan['ticks'], field, plan['tg'])
        t3 = sync()
        r, part = reward(j, plan, geo, w, said and said[:2])
    return dict(o=o, k=k, c=c, x=x, plan=plan, geo=geo, j=j, r=r, part=part, said=said, side=M5.side_of(s), seconds=dict(plans=t1 - t0, geometry=t2 - t1, physics=t3 - t2))


def kl_new(actor, a, o):
    """KL old -> new of the pitch and of alpha alone, and where their means are (degrees; 5, 50, 95 % of the starts)."""
    with torch.no_grad():
        b, w = actor.dist(o), a['kind'].exp()
        g = (b['log_std'] - a['log_std'] + ((2 * a['log_std']).exp() + (a['mean'] - b['mean']).square()) / (2 * (2 * b['log_std']).exp()) - .5)[:, :, 0] * actor.use[None]
        mean = (a['mean'][:, :, 0] * w[..., None]).sum(1).clamp(-1, 1)
        qs = lambda v: [round(float(q), 1) for q in v.quantile(torch.tensor([.05, .5, .95], device=o.device))]
        return dict(kl_pitch=round(float((w * g[..., T.N_PITCH]).sum(1).mean()), 5), kl_alpha=round(float((w * g[..., T.N_ALPHA]).sum(1).mean()), 5), mean_pitch=qs(15 + 15 * mean[:, T.N_PITCH]), mean_alpha=qs(50 * mean[:, T.N_ALPHA]))


def learn(run, variant, g):
    out, state = F.RESULTS / run, F.CACHE / f'{run}_state.pt'
    out.mkdir(parents=True, exist_ok=True)
    pool, n = torch.load(K.OLD_CACHE / f'main_starts_{g}.pt', weights_only=False), K.STARTS
    world, field = World(TR.tiled({q: v.to(DEV) for q, v in pool[0].items()}, n)), Q.Field()
    actor, u = PO.actor(F.VARIANTS[variant]['form'], T.observe(T5.ready(pool[0])).shape[1], K.SEED), 0
    opt, gen = torch.optim.Adam(actor.parameters(), K.PPO['lr']), torch.Generator(device=DEV).manual_seed(M5.SEEDS[0] + K.SEED)
    if g == 0:
        assert not (out / 'log.jsonl').exists(), f'{run} exists already'
        json.dump(dict(variant=variant, **F.VARIANTS[variant], gap=F.GAP, shared=F.G2, grip=F.GRIP, W=K.W, PPO=K.PPO, seed=K.SEED, starts=n, group=K.GROUP, before=F.BEFORE, behind=F.BEHIND, bend=Q.BEND, parameters=sum(p.numel() for p in actor.parameters())), open(out / 'config.json', 'w'), indent=1)
    else:
        z = torch.load(state, map_location=DEV, weights_only=False)
        assert z['variant'] == variant and z['update'] == 25 * g
        actor, _ = PO.load(z)
        opt = torch.optim.Adam(actor.parameters(), K.PPO['lr'])
        opt.load_state_dict(z['opt']), gen.set_state(z['gen'].cpu())
        u = z['update']
    (F.CACHE / f'{run}_rounds').mkdir(exist_ok=True)
    keep = lambda f: torch.save(PO.save(actor, opt, gen, u, variant), f)
    keep(F.CACHE / f'{run}_u{u}.pt')
    for number, s0 in enumerate(pool):
        t0, s = time.time(), TR.tiled(T5.ready(s0), n)
        q = one_round(world, actor, s, gen, variant, field)
        l = dict(update=u, **TR.figures(q, actor))
        with torch.no_grad():
            old = {h: v.clone() for h, v in actor.dist(q['o']).items()}
        l['update_'] = {h: round(v, 5) for h, v in A.update(actor, opt, q['o'], q['k'], q['c'], q['x'], A.advantage(q['r'].view(n, K.GROUP)).reshape(-1), gen=gen, **{h: v for h, v in K.PPO.items() if h != 'lr'}).items()}
        l |= kl_new(actor, old, q['o']) | {f'seconds_{h}': round(v, 1) for h, v in q['seconds'].items()} | dict(seconds_all=round(time.time() - t0, 1), memory_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1))
        assert all(bool(torch.isfinite(w).all()) for w in actor.parameters()) and bool(torch.isfinite(q['r']).all()), 'weights or rewards not finite'
        cpu = lambda d: {h: v.cpu() for h, v in d.items() if torch.is_tensor(v)}
        torch.save(dict(update=u, starts=(f'main_starts_{g}.pt', number), variant=variant, form=F.VARIANTS[variant]['form'], kind=q['k'].cpu(), action=q['x'].cpu(), r=q['r'].cpu(), part=cpu(q['part']), judged=cpu(q['j']), geo=cpu(q['geo']), said=[v.cpu() for v in q['said'][:2]], fine=q['plan']['fine'].cpu(), tg=q['plan']['tg'].cpu(), ticks=q['plan']['ticks'].cpu(), side=q['side'].cpu()), F.CACHE / f'{run}_rounds/{u}.pt')
        u += 1
        open(out / 'log.jsonl', 'a').write(json.dumps(l) + '\n')
        print('UPDATE', u, 'reward', l['all']['reward'], 'grasp', l['all']['strict_grasp'], 'no stop', l['all']['grasp_no_stop'], 'kl', l['update_']['kl'], 'alpha', l['mean_alpha'], 'pitch', l['mean_pitch'], l['seconds_all'], 's', flush=True)
        if u % 5 == 0:
            keep(F.CACHE / f'{run}_u{u}.pt')
        keep(state)
    S.leave()


if __name__ == '__main__':
    assert sys.argv[1] == 'main', 'only a main training, with approval'
    learn(sys.argv[2], sys.argv[3], int(sys.argv[4]))
