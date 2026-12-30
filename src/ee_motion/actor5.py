"""Actor and update for ONE action = ONE whole motion (approach, grasp, leaving; motion.py). No simulator here. Rules: knowledge/tasks/ee_learning_design.md, 15 and 16.

  action       kind (0, 1, 2 via states of the approach) x component (1 of 4) x 37 numbers ~ N(mean of the component for this kind, std). Kind and component are choices of their own: log pi = log p(kind) + log p(component | kind) + log N(numbers),
               the probability of what was really drawn. Entropy and KL of this joint choice are exact.
  used(kind)   numbers that do not reach the motion (states that do not exist, pitch while it is fixed) are left out of log pi, entropy and KL; they get no gradient
  to_plan      what is drawn is stored as drawn; angles are wrapped and the rest is cut to -1 .. 1 behind it, as a part of the world: old and new probability always belong to the same stored numbers
  advantage    eight actions of one start, all of them run: reward minus the mean of the OTHER seven (independent of the action itself, therefore no bias)"""
import math

import torch
from torch import nn

import motion as M

DEV, D = 'cuda:0', math.pi / 180
KINDS, PARTS, SIZE, GROUP = 3, 4, M.SIZE, 8
VIA, G0, E0 = M.VIA, 3 * M.VIA, 3 * M.VIA + M.GRASP
PITCHES = (6, VIA + 6, 2 * VIA + 6, G0 + 4, E0 + 3)
ANGLES = (1, VIA + 1, 2 * VIA + 1, G0 + 3, E0 + 2)                          # full turns: -1 and 1 are the same motion
RAYS = 16


def used(pitch=False, dev=DEV):
    """[kinds, SIZE] bool."""
    m = torch.ones(KINDS, SIZE, dtype=torch.bool, device=dev)
    m[0, :2 * VIA] = m[1, VIA:2 * VIA] = False
    if not pitch:
        m[:, list(PITCHES)] = False
    return m


def to_plan(x):
    y = x.clone()
    a = list(ANGLES)
    y[:, a] = torch.remainder(x[:, a] + 1, 2) - 1
    return y.clamp(-1, 1)


def observe(s):
    """What is known at the start, in the frame object -> gripper (nothing says from where to come): own motion, object, exit, limits, and the edge of the board seen from the object in 16 directions (map; not a sensor of the gripper)."""
    o, p, v, a = s['obj'][:, :2], s['p0'], s['v0'], s['a0']
    d = p[:, :2] - o
    b, r = torch.atan2(d[:, 1], d[:, 0]), d.norm(dim=-1)
    turn = lambda q: torch.stack((torch.cos(b) * q[:, 0] + torch.sin(b) * q[:, 1], -torch.sin(b) * q[:, 0] + torch.cos(b) * q[:, 1]), 1)
    y, e = p[:, 3] - b, turn(s['region'] - o)
    w = b[:, None] + 2 * math.pi * torch.arange(RAYS, device=b.device) / RAYS - s['tyaw'][:, None]
    c, sn = torch.cos(s['tyaw']), torch.sin(s['tyaw'])
    q = o - s['centre']
    l = torch.stack((c * q[:, 0] + sn * q[:, 1], -sn * q[:, 0] + c * q[:, 1]), 1)
    u = torch.stack((torch.cos(w), torch.sin(w)), -1)
    ray = ((s['half'][:, None] * torch.where(u >= 0, 1., -1.) - l[:, None]) / torch.where(u.abs() < 1e-6, 1e-6, u)).amin(-1).clamp(0, 2.)
    one = lambda q: q[:, None]
    return torch.cat((one(torch.log(r / 2)), one(r / 3), one(torch.cos(y)), one(torch.sin(y)), turn(v[:, :2]), v[:, 2:3] * 2, v[:, 3:4], turn(a[:, :2]) / 2, a[:, 2:3], a[:, 3:4] / 3, one(p[:, 2] - s['top']) / .3, e / 2, one(torch.log(e.norm(dim=-1) / 1.5)), one(s['v_max'] / 2),
                      one((s['top'] - .775) / .1), one((s['d'] - .04) / .01), one((s['h'] - .08) / .02), torch.log(ray + .05), ray), 1).clamp(-6, 6)


class Mixture(nn.Module):
    """The distribution of the actions, exchangeable (HEADS). What another one (a conditional normalizing flow ..) has to offer, all for a batch of h = features of the start [n, width]:
      dist(h) -> dict of tensors [n, ..] that describe pi( . | start)        draw(d, gen) -> kind [n], component [n] (0 where there is none), x [n, SIZE]      most_likely(d) -> the same, ONE motion for the evaluation (never a mean over components)
      log_prob(d, k, c, x)      entropies(d, a) -> of the choices, of the numbers [n]      kl(old, new, a) -> all, of it the choices [n]
    a = (k, c, x) are the actions drawn from the old policy: a distribution without exact entropy or KL estimates them from there; this one does not need them. Numbers that a kind does not use stay out of everything (`use`)."""

    def __init__(self, width, pitch=False, std=.5, parts=PARTS):
        super().__init__()
        self.parts = parts
        self.kind, self.part, self.mean, self.shift = nn.Linear(width, KINDS), nn.Linear(width, KINDS * parts), nn.Linear(width, parts * SIZE), nn.Linear(width, KINDS * SIZE)
        self.log_std = nn.Parameter(torch.full((parts, SIZE), math.log(std)))
        for l in (self.kind, self.part, self.mean, self.shift):
            nn.init.orthogonal_(l.weight, .01), nn.init.zeros_(l.bias)
        nn.init.normal_(self.mean.bias, 0., .35)                            # components start at different places, drawn, not chosen
        self.register_buffer('use', used(pitch, 'cpu'))

    def dist(self, h):
        n, p = len(h), self.parts
        return dict(kind=torch.log_softmax(self.kind(h), -1), part=torch.log_softmax(self.part(h).view(n, KINDS, p), -1), mean=self.mean(h).view(n, 1, p, SIZE) + self.shift(h).view(n, KINDS, 1, SIZE), log_std=self.log_std.clamp(math.log(.05), math.log(1.))[None, None].expand(n, KINDS, p, SIZE))

    def draw(self, d, gen=None):
        n, dev = len(d['kind']), d['kind'].device
        i = torch.arange(n, device=dev)
        k = torch.multinomial(d['kind'].exp(), 1, generator=gen)[:, 0]
        c = torch.multinomial(d['part'][i, k].exp(), 1, generator=gen)[:, 0]
        return k, c, d['mean'][i, k, c] + d['log_std'][i, k, c].exp() * torch.randn(n, SIZE, device=dev, generator=gen)

    def most_likely(self, d):
        """The most probable (kind, component) and ITS mean."""
        i, z = torch.arange(len(d['kind']), device=d['kind'].device), (d['kind'][..., None] + d['part']).flatten(1).argmax(1)
        k, c = z // self.parts, z % self.parts
        return k, c, d['mean'][i, k, c]

    def log_prob(self, d, k, c, x):
        i = torch.arange(len(k), device=k.device)
        m, s = d['mean'][i, k, c], d['log_std'][i, k, c]
        g = -.5 * ((x - m) / s.exp()).square() - s - .5 * math.log(2 * math.pi)
        return d['kind'][i, k] + d['part'][i, k, c] + (g * self.use[k]).sum(-1)

    def entropies(self, d, a=None):
        g = ((d['log_std'] + .5 * math.log(2 * math.pi * math.e)) * self.use[None, :, None]).sum(-1)          # [n, kinds, parts]
        p, q = d['part'].exp(), d['kind'].exp()
        return -(q * d['kind']).sum(-1) - (q * (p * d['part']).sum(-1)).sum(-1), (q * (p * g).sum(-1)).sum(-1)

    def kl(self, a, b, _=None):
        """KL(a || b) of the joint choice, exact. -> all, of it the choices (kind, component)."""
        v = (2 * a['log_std']).exp()
        g = ((b['log_std'] - a['log_std'] + (v + (a['mean'] - b['mean']).square()) / (2 * (2 * b['log_std']).exp()) - .5) * self.use[None, :, None]).sum(-1)
        p, q = a['part'].exp(), a['kind'].exp()
        choice = (q * (a['kind'] - b['kind'])).sum(-1) + (q * (p * (a['part'] - b['part'])).sum(-1)).sum(-1)
        return choice + (q * (p * g).sum(-1)).sum(-1), choice


HEADS = dict(mixture=Mixture, gaussian=lambda *a, **k: Mixture(*a, parts=1, **k))      # gaussian: one component, only to test the exchange. A flow comes in here


class Actor(nn.Module):
    """Features of the start (the same for all distributions) and a distribution from HEADS."""

    def __init__(self, F, pitch=False, width=256, std=.5, seed=0, head='mixture'):
        super().__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(F, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU())
        self.head = HEADS[head](width, pitch, std)

    use = property(lambda self: self.head.use)

    def dist(self, obs):
        return self.head.dist(self.net(obs))

    def draw(self, obs, gen=None):
        return self.head.draw(self.dist(obs), gen)

    def most_likely(self, obs):
        return self.head.most_likely(self.dist(obs))

    def log_prob(self, d, k, c, x):
        return self.head.log_prob(d, k, c, x)

    def entropy(self, d, a=None):
        return sum(self.head.entropies(d, a))

    def kl(self, a, b, act=None):
        return self.head.kl(a, b, act)

    def load(self, w):
        """Weights, also of the short check (before the distribution was a part of its own)."""
        old = ('kind.', 'part.', 'mean.', 'shift.', 'log_std', 'use')
        self.load_state_dict({('head.' + k if k.startswith(old) else k): v for k, v in w.items()})
        return self


def advantage(R):
    """R [starts, GROUP] -> reward minus the mean of the other ones."""
    return R - (R.sum(1, keepdim=True) - R) / (R.shape[1] - 1)


def update(actor, opt, obs, k, c, x, adv, clip=.2, epochs=20, batch=1024, kl_stop=.05, entropy=1e-3, entropy_choice=None, gen=None):
    """PPO on whole motions. One scale for the whole batch (no shift: the baseline is already taken off). Stops when the KL to the old policy passes kl_stop. entropy_choice: weight of the entropy of kind and component (None: as the numbers)."""
    ec = entropy if entropy_choice is None else entropy_choice
    with torch.no_grad():
        old = {q: v.clone() for q, v in actor.dist(obs).items()}
        lp0 = actor.log_prob(old, k, c, x)
        first = float((actor.log_prob(actor.dist(obs), k, c, x) - lp0).abs().max())
    a, n, w0, steps, stop = adv / adv.std().clamp_min(1e-6), len(obs), [p.detach().clone() for p in actor.parameters()], 0, False

    def kl_now():
        with torch.no_grad():
            d = actor.dist(obs)
            kl, ch = actor.kl(old, d, (k, c, x))
            return d, kl, ch
    for e in range(epochs):
        for i in torch.randperm(n, device=obs.device, generator=gen).split(batch):
            d = actor.dist(obs[i])
            r = (actor.log_prob(d, k[i], c[i], x[i]) - lp0[i]).exp()
            hc, hn = actor.head.entropies(d, (k[i], c[i], x[i]))
            l = -torch.minimum(r * a[i], r.clamp(1 - clip, 1 + clip) * a[i]).mean() - ec * hc.mean() - entropy * hn.mean()
            opt.zero_grad(), l.backward()
            g = nn.utils.clip_grad_norm_(actor.parameters(), 1.)
            opt.step()
            steps += 1
            if float(kl_now()[1].mean()) > kl_stop:
                stop = True
                break
        if stop:
            break
    shrink = 1.
    while float(kl_now()[1].mean()) > 1.5 * kl_stop and shrink > 1e-3:      # one step may jump too far: back along the way until the KL is allowed
        shrink /= 2
        with torch.no_grad():
            for p, q in zip(actor.parameters(), w0):
                p.copy_(q + (p - q) / 2)
    d, kl, ch = kl_now()
    r = (actor.log_prob(d, k, c, x) - lp0).exp().detach()
    return dict(epochs=e + 1, steps=steps, step_shrunk_to=shrink, kl=float(kl.mean()), kl_largest=float(kl.max()), kl_choices=float(ch.mean()), ratio_mean=float(r.mean()), clipped=float(((r - 1).abs() > clip).float().mean()), gradient=float(g), surrogate=float((r * a).mean()), log_prob_error_before=first)


# ------------------------------------------------------------------ every kind keeps learning: eight motions per start, 3 / 3 / 2 of the kinds 0 / 1 / 2 (rules: ee_learning_design.md, 22)
ALLOT = (3, 3, 2)


class InKind(Mixture):
    """pi(component, numbers | start, kind): the kind is GIVEN, its probability is nowhere in here. Exchangeable (CONDITIONAL); what another one has to offer, one row = one motion with its kind k:
      dist(h), draw(d, k, gen) -> component, x     most_likely(d, k) -> the same     log_prob(d, k, c, x)     entropies(d, k, a) -> of the component, of the numbers [n]     kl(old, new, k, a) [n]      a = (c, x), drawn from the old policy, for those that can only estimate"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        del self.kind                                                        # after its random numbers were drawn: from the same seed the rest starts as in the training before

    def dist(self, h):
        n, p = len(h), self.parts
        return dict(part=torch.log_softmax(self.part(h).view(n, KINDS, p), -1), mean=self.mean(h).view(n, 1, p, SIZE) + self.shift(h).view(n, KINDS, 1, SIZE), log_std=self.log_std.clamp(math.log(.05), math.log(1.))[None, None].expand(n, KINDS, p, SIZE))

    def draw(self, d, k, gen=None):
        i = torch.arange(len(k), device=k.device)
        c = torch.multinomial(d['part'][i, k].exp(), 1, generator=gen)[:, 0]
        return c, d['mean'][i, k, c] + d['log_std'][i, k, c].exp() * torch.randn(len(k), SIZE, device=k.device, generator=gen)

    def most_likely(self, d, k):
        i = torch.arange(len(k), device=k.device)
        c = d['part'][i, k].argmax(1)
        return c, d['mean'][i, k, c]

    def centres(self, d, k):
        """The motion in the middle of each component [n, parts, SIZE]."""
        return d['mean'][torch.arange(len(k), device=k.device), k]

    def log_prob(self, d, k, c, x):
        i = torch.arange(len(k), device=k.device)
        m, s = d['mean'][i, k, c], d['log_std'][i, k, c]
        return d['part'][i, k, c] + ((-.5 * ((x - m) / s.exp()).square() - s - .5 * math.log(2 * math.pi)) * self.use[k]).sum(-1)

    def entropies(self, d, k, a=None):
        i = torch.arange(len(k), device=k.device)
        l, g = d['part'][i, k], ((d['log_std'][i, k] + .5 * math.log(2 * math.pi * math.e)) * self.use[k][:, None]).sum(-1)
        return -(l.exp() * l).sum(-1), (l.exp() * g).sum(-1)

    def kl(self, a, b, k, _=None):
        i = torch.arange(len(k), device=k.device)
        a, b = ({q: v[i, k] for q, v in d.items()} for d in (a, b))
        g = ((b['log_std'] - a['log_std'] + ((2 * a['log_std']).exp() + (a['mean'] - b['mean']).square()) / (2 * (2 * b['log_std']).exp()) - .5) * self.use[k][:, None]).sum(-1)
        return (a['part'].exp() * (a['part'] - b['part'] + g)).sum(-1)


class Flow(InKind):
    """x = f(z; start, kind), z from the mixture above: affine coupling layers (RealNVP), the identity at the start, so the first policy IS the mixture. log p(c, x) = log p(c, z) - log |det df/dz|. The component c stays known, f does not see it.
    Numbers that a kind does not use pass unchanged, are no input of any layer and are in no determinant. dist() holds the weights of the layers as well: a copy of it is the whole old policy, whatever is learned afterwards.
    most_likely: f(mean of the most probable component). It is NOT the exact mode of this distribution."""
    LAYERS, WIDE, LIMIT, DRAWS = 6, 64, 1., 8                                # LIMIT: |log scale| of one layer; DRAWS: motions per row for the KL

    def __init__(self, width, *a, **k):
        super().__init__(width, *a, **k)
        L, H, F = self.LAYERS, self.WIDE, SIZE + width + KINDS
        with torch.random.fork_rng(devices=[]):                              # everything else of the policy starts as without the flow
            torch.manual_seed(12345)
            half = torch.zeros(L, SIZE, dtype=torch.bool)                    # what a layer reads; the next one reads the other half. Halves of every state, so that each kind has both
            for l in range(0, L, 2):
                for at, size in ((0, VIA), (VIA, VIA), (2 * VIA, VIA), (G0, M.GRASP), (E0, SIZE - E0)):
                    half[l, at + torch.randperm(size)[:size // 2]] = True
                half[l + 1] = ~half[l]
            self.flow = nn.ParameterList([nn.Parameter(torch.randn(L, H, F) / F ** .5), nn.Parameter(torch.zeros(L, H)), nn.Parameter(torch.zeros(L, 2 * SIZE, H)), nn.Parameter(torch.zeros(L, 2 * SIZE))])
        self.register_buffer('reads', half)
        self.count = 0                                                       # own random numbers: those of the training stay as they are without a flow

    def own(self, dev):
        self.count += 1
        return torch.Generator(device=dev).manual_seed(10_000_019 + self.count)

    def dist(self, h):
        return super().dist(h) | dict(h=h) | {f'flow{i}': p for i, p in enumerate(self.flow)}

    def layer(self, d, l, z, u, K):
        """log scale and shift of layer l: they read only used numbers of one half and are zero for that half and for unused numbers."""
        q = nn.functional.silu(torch.cat((z * (self.reads[l] * u), d['h'], K), 1) @ d['flow0'][l].T + d['flow1'][l]) @ d['flow2'][l].T + d['flow3'][l]
        w = ~self.reads[l] * u
        return self.LIMIT * torch.tanh(q[:, :SIZE] / self.LIMIT) * w, q[:, SIZE:] * w

    def through(self, d, k, z, back=False):
        """-> f(z), log |det df/dz|;  back: f^-1(z), log |det df/dz| at that place."""
        u, K, j = self.use[k].float(), nn.functional.one_hot(k, KINDS).float(), 0.
        for l in (reversed(range(self.LAYERS)) if back else range(self.LAYERS)):
            s, t = self.layer(d, l, z, u, K)
            z, j = (z - t) * torch.exp(-s) if back else z * torch.exp(s) + t, j + s.sum(1)
        return z, j

    def draw(self, d, k, gen=None):
        c, z = super().draw(d, k, gen)
        return c, self.through(d, k, z)[0]

    def most_likely(self, d, k):
        c, z = super().most_likely(d, k)
        return c, self.through(d, k, z)[0]

    def centres(self, d, k):
        n, p = len(k), self.parts
        return self.through(repeat(d, p), k.repeat_interleave(p), super().centres(d, k).flatten(0, 1))[0].view(n, p, SIZE)

    def log_prob(self, d, k, c, x):
        z, j = self.through(d, k, x, back=True)
        return super().log_prob(d, k, c, z) - j

    def entropies(self, d, k, a=None):
        """Of the policy d itself: component exact; numbers = exact entropy of the mixture part + mean of log |det| at places drawn NOW from d (one per component, weighted by its probability; gradient through the draw). Never from old motions."""
        hc, hn = super().entropies(d, k)
        n, p, i = len(k), self.parts, torch.arange(len(k), device=k.device)
        z = (d['mean'][i, k] + d['log_std'][i, k].exp() * torch.randn(n, p, SIZE, device=k.device, generator=self.own(k.device))).flatten(0, 1)
        j = self.through(repeat(d, p), k.repeat_interleave(p), z)[1].view(n, p)
        return hc, hn + (d['part'][i, k].exp() * j).sum(-1)

    def kl(self, a, b, k, _=None):
        """KL(a || b) of (component, numbers) from DRAWS motions per row, drawn once from the old policy a and kept with it: the same places for every step of a round. Mean of r - 1 - log r (r = b / a): the same expectation as -log r, never negative, less noise."""
        m = self.DRAWS
        if 'drawn' not in a:
            with torch.no_grad():
                q, K = repeat(a, m), k.repeat_interleave(m)
                c, x = self.draw(q, K, self.own(k.device))
                a['drawn'] = K, c, x, self.log_prob(q, K, c, x)
        K, c, x, l = a['drawn']
        assert len(K) == m * len(k), 'other rows than before'
        g = self.log_prob(repeat(b, m), K, c, x) - l
        return (g.exp() - 1 - g).view(-1, m).mean(1)


def repeat(d, m):
    """Every row of a distribution m times (the weights of a flow belong to no row)."""
    return {q: v if q.startswith('flow') else v.repeat_interleave(m, 0) for q, v in d.items()}


CONDITIONAL = dict(mixture=InKind, gaussian=lambda *a, **k: InKind(*a, parts=1, **k), flow=Flow)


class SplitActor(nn.Module):
    """Shared features -> (1) motions of each kind, (2) which kind to take. (2) learns the expected reward of each kind; pi(kind | start) = softmax(expected reward / TAU) maximises expected reward + TAU * entropy. It reads the features but does not change them."""
    TAU = .05                                                                # in units of the reward: 0.15 more reward is taken 20 times as often

    def __init__(self, F, pitch=False, width=256, std=.5, seed=0, head='mixture'):
        super().__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(F, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU())
        self.head = CONDITIONAL[head](width, pitch, std)
        self.value = nn.Sequential(nn.Linear(width + F, 128), nn.SiLU(), nn.Linear(128, KINDS))
        nn.init.orthogonal_(self.value[2].weight, .01), nn.init.zeros_(self.value[2].bias)

    use = property(lambda self: self.head.use)

    def motion_parameters(self):
        return [*self.net.parameters(), *self.head.parameters()]

    def dist(self, obs):
        return self.head.dist(self.net(obs))

    def worth(self, obs):
        """Expected reward of each kind [n, kinds]."""
        return self.value(torch.cat((self.net(obs).detach(), obs), 1))

    def draw(self, obs, gen=None, k=None):
        """k None: the policy takes the kind itself."""
        if k is None:
            k = torch.multinomial(torch.softmax(self.worth(obs) / self.TAU, 1), 1, generator=gen)[:, 0]
        return (k, *self.head.draw(self.dist(obs), k, gen))

    def most_likely(self, obs, k=None):
        k = self.worth(obs).argmax(1) if k is None else k
        return (k, *self.head.most_likely(self.dist(obs), k))


def allotted(n, dev=DEV):
    """Kinds of the n * GROUP motions."""
    return torch.repeat_interleave(torch.arange(KINDS, device=dev), torch.tensor(ALLOT, device=dev)).repeat(n)


def advantage_in_kind(R):
    """R [starts, GROUP], ordered as ALLOT -> reward minus the mean of the OTHER motions of the same start and the same kind."""
    return torch.cat([advantage(q) for q in R.split(ALLOT, 1)], 1)


def update_in_kind(actor, opt, obs, k, c, x, adv, clip=.2, epochs=20, batch=1024, kl_stop=.1, entropy=1e-3, entropy_choice=.02, gen=None):
    """PPO for pi(component, numbers | start, kind) only. Each kind: its own scale of the advantage, its own mean of the loss, 1/3 of the whole. Stops as soon as the KL of ANY kind passes kl_stop. opt holds motion_parameters() only."""
    kinds, P = range(KINDS), actor.motion_parameters()
    by = lambda v, k_: torch.stack([v[k_ == h].mean() for h in kinds])
    with torch.no_grad():
        old = {q: v.clone() for q, v in actor.dist(obs).items()}
        lp0 = actor.head.log_prob(old, k, c, x)
    scale = torch.stack([adv[k == h].std() for h in kinds]).clamp_min(1e-6)
    a, n, w0, steps, stop = adv / scale[k], len(obs), [p.detach().clone() for p in P], 0, False

    def kl_now():
        with torch.no_grad():
            d = actor.dist(obs)
            return d, actor.head.kl(old, d, k, (c, x))
    for e in range(epochs):
        for i in torch.randperm(n, device=obs.device, generator=gen).split(batch):
            d = actor.dist(obs[i])
            r = (actor.head.log_prob(d, k[i], c[i], x[i]) - lp0[i]).exp()
            hc, hn = actor.head.entropies(d, k[i], (c[i], x[i]))
            l = by(-torch.minimum(r * a[i], r.clamp(1 - clip, 1 + clip) * a[i]) - entropy_choice * hc - entropy * hn, k[i]).mean()
            opt.zero_grad(), l.backward()
            g = nn.utils.clip_grad_norm_(P, 1.)
            opt.step()
            steps += 1
            if float(by(kl_now()[1], k).max()) > kl_stop:
                stop = True
                break
        if stop:
            break
    shrink = 1.
    while float(by(kl_now()[1], k).max()) > 1.5 * kl_stop and shrink > 1e-3:
        shrink /= 2
        with torch.no_grad():
            for p, q in zip(P, w0):
                p.copy_(q + (p - q) / 2)
    d, kl = kl_now()
    r = (actor.head.log_prob(d, k, c, x) - lp0).exp().detach()
    f = lambda v: [round(float(q), 5) for q in v]
    return dict(epochs=e + 1, steps=steps, step_shrunk_to=shrink, gradient=round(float(g), 4), kl=f(by(kl, k)), kl_largest=f([kl[k == h].max() for h in kinds]), clipped=f(by(((r - 1).abs() > clip).float(), k)), ratio_mean=f(by(r, k)), surrogate=f(by(r * a, k)), scale_of_the_advantage=f(scale))


def update_choice(actor, opt, data, epochs=5, batch=128, gen=None):
    """Expected reward of each kind from the motions that were run: data = list of (obs [starts, F], R [starts, GROUP] ordered as ALLOT). All kinds were run at every start, so nothing has to be corrected for the choice."""
    o, R = (torch.cat(v) for v in zip(*data))
    k = allotted(1, o.device)
    for _ in range(epochs):
        for i in torch.randperm(len(o), device=o.device, generator=gen).split(batch):
            l = (actor.worth(o[i])[:, k] - R[i]).square().mean()
            opt.zero_grad(), l.backward(), opt.step()
    return float(l)


# ------------------------------------------------------------------ a kind that reached its KL limit leaves the loss, the others go on (rules: ee_learning_design.md, 24)
def update_each_kind(actor, opt, obs, k, c, x, adv, clip=.2, epochs=20, batch=1024, kl_stop=.1, kl_never=.15, entropy=1e-3, entropy_choice=.02, gen=None):
    """update_in_kind with one difference: a kind whose KL passes kl_stop leaves the loss for the rest of this round, the others go on to their own limit. The weights are shared, so the KL of ALL kinds is measured after every step; a step that brings any of them above kl_never is taken back (weights and the state of Adam) and ends the round.
    A number of the weights that gets no gradient any more (it belongs to the kinds that left) stands still: without that the momentum of Adam would carry it on."""
    kinds, P = range(KINDS), actor.motion_parameters()
    by = lambda v, k_: torch.stack([v[k_ == h].mean() for h in kinds])
    f = lambda v: [round(float(q), 5) for q in v]
    with torch.no_grad():
        old = {q: v.clone() for q, v in actor.dist(obs).items()}
        lp0 = actor.head.log_prob(old, k, c, x)
    scale = torch.stack([adv[k == h].std() for h in kinds]).clamp_min(1e-6)
    a, n = adv / scale[k], len(obs)
    on, steps, tried, why, g = [True] * KINDS, [0] * KINDS, 0, 'all epochs', 0.
    left, at = [None] * KINDS, [None] * KINDS                                # step and distribution at which a kind left

    def kl_to(ref):
        with torch.no_grad():
            d = actor.dist(obs)
            return d, by(actor.head.kl(ref, d, k, (c, x)), k)

    def save():
        return [p.detach().clone() for p in P], [{q: v.clone() if torch.is_tensor(v) else v for q, v in opt.state.get(p, {}).items()} for p in P]

    def back(z):
        with torch.no_grad():
            for p, w, s in zip(P, *z):
                p.copy_(w)
                if s:
                    opt.state[p].update(s)
                else:
                    opt.state.pop(p, None)
    for e in range(epochs):
        for i in torch.randperm(n, device=obs.device, generator=gen).split(batch):
            d = actor.dist(obs[i])
            r = (actor.head.log_prob(d, k[i], c[i], x[i]) - lp0[i]).exp()
            hc, hn = actor.head.entropies(d, k[i], (c[i], x[i]))
            l = by(-torch.minimum(r * a[i], r.clamp(1 - clip, 1 + clip) * a[i]) - entropy_choice * hc - entropy * hn, k[i])
            l = sum(l[h] for h in kinds if on[h]) / KINDS
            opt.zero_grad(set_to_none=False), l.backward()
            g = float(nn.utils.clip_grad_norm_(P, 1.))
            z = save()
            opt.step()
            if not all(on):
                with torch.no_grad():
                    for p, w, s in zip(P, *z):
                        q = p.grad == 0
                        p.copy_(torch.where(q, w, p))
                        for m in ('exp_avg', 'exp_avg_sq'):
                            if s:
                                opt.state[p][m].copy_(torch.where(q, s[m], opt.state[p][m]))
            tried += 1
            d, kl = kl_to(old)
            if float(kl.max()) > kl_never:
                back(z)
                why = f'kind {int(kl.argmax())} above the limit, ' + ('had left' if not on[int(kl.argmax())] else 'still learning')
                break
            for h in kinds:
                steps[h] += on[h]
                if on[h] and float(kl[h]) > kl_stop:
                    on[h], left[h], at[h] = False, tried, d
            if not any(on):
                why = 'every kind at its own limit'
                break
        else:
            continue
        break
    d, kl = kl_to(old)
    r = (actor.head.log_prob(d, k, c, x) - lp0).exp().detach()
    return dict(epochs=e + 1, steps=max(steps), steps_of_the_kinds=steps, tried=tried, ended_by=why, left_at=left, moved_after_leaving=[None if at[h] is None else round(float(kl_to(at[h])[1][h]), 5) for h in kinds], gradient=round(g, 4), kl=f(kl), kl_largest=f([actor.head.kl(old, d, k, (c, x))[k == h].max() for h in kinds]),
                clipped=f(by(((r - 1).abs() > clip).float(), k)), ratio_mean=f(by(r, k)), surrogate=f(by(r * a, k)), objective=f(by(torch.minimum(r * a, r.clamp(1 - clip, 1 + clip) * a), k)), scale_of_the_advantage=f(scale))
