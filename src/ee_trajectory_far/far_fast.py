"""Same physics, less waiting (measured with far_perf.py).

Fast: the PhysX backend of ee_trajectory_isaac without the detours of Isaac Lab around every physics step. Position, velocity and effort targets go to PhysX in one call each
(all actuators are implicit: Isaac Lab hands the same numbers over group by group), of the contacts only the force matrix is read. Scene, solver, time step, commands and all
quantities read are the same; `python far_fast.py` compares both on the same motions.

evaluate_together: several policies or conditions from the same starts in one simulation, one block of lanes each (sizes, starts and random draws repeated per block)."""
import os
import sys

import torch

from far_config import HERE  # noqa: F401  (sets the module path)
import sim


class Fast(sim.PhysicsBackend):
    tiles = 1

    def _draw(self, N, gen):
        return torch.rand(N // self.tiles, generator=gen).repeat(self.tiles)

    def _direct(self):
        import warp as wp
        assert self.jid == list(range(6)) and len(self.robot.joint_names) == 6
        v, w = self.robot.root_view, wp.array(list(range(self.cfg.num_envs)), dtype=wp.int32, device=str(self.device))
        N = self.cfg.num_envs
        self.buf = [torch.zeros(N, 6, device=self.device) for _ in range(3)]
        arr = [wp.from_torch(x) for x in self.buf]
        self.send = lambda: (v.set_dof_actuation_forces(arr[2], w), v.set_dof_position_targets(arr[0], w), v.set_dof_velocity_targets(arr[1], w))
        self.views = [s.contact_view for s in self.sensors]
        self.forces = lambda: torch.stack([wp.to_torch(x.get_contact_force_matrix(dt=self.dt)).reshape(N, 2, 3) for x in self.views], 1).norm(dim=-1)      # base, finger 1, finger 2 x object, table

    def advance(self, p, v, a, q_cmd):
        if not hasattr(self, 'send'):
            self._direct()
        n, best, (pos, vel, eff) = self.cfg.substeps, None, self.buf
        pos[:, 4:] = q_cmd[:, None]
        eff[:, :3] = a[:, :3] * self.ff
        for k in range(n):
            back = (n - 1 - k) * self.dt
            pos[:, :4], vel[:, :4] = p - v * back + a * back * back / 2, v - a * back
            self.send()
            self.sim.step(render=False)
            F = self.forces()                                               # every physics step: short impacts are missed otherwise
            best = F if best is None else torch.maximum(best, F)
        self.robot.update(n * self.dt), self.object.update(n * self.dt)      # marks the buffers as old
        self._state(F)
        self.touch_body = best[:, :, 0]
        self.touch, self.contact_max = best[:, :, 0].amax(-1), best[:, :, 1].amax(-1)

    def _state(self, F):
        r, o = self.robot.data, self.object.data
        jp, jv = r.joint_pos.torch, r.joint_vel.torch
        self.p, self.v, self.q = jp[:, :4].clone(), jv[:, :4].clone(), jp[:, 4:].clone()
        self.obj_p = o.root_link_pos_w.torch - self.org
        x, y, z, w = o.root_link_quat_w.torch.unbind(-1)
        self.obj_axis = torch.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), -1)
        self.obj_v = o.root_link_lin_vel_w.torch.clone()
        self.F, self.contact = F, F[:, :, 1].amax(-1)


def backend(c, tiles=1):
    if os.environ.get('FAR_SLOW'):
        return sim.PhysicsBackend(c)
    cls = type('Fast', (Fast,), dict(tiles=tiles))
    return cls(c)


CONDITIONS = ('policy', 'drawn', 'none', 'one', 'two')
MORE = ('by_value', 'one_free', 'two_free', 'drawn_kept', 'none')           # diagnosis: kind with the largest Q(s, kind) at the first decision, then kept; one / two forced at the first decision
                                                                            # only, the policy may give them up; drawn as in the training, but kept until passed; no way (again: what repeats)


def evaluate_together(env, actor, seed, conditions=CONDITIONS, critic=None):
    """One checkpoint of D4 under CONDITIONS (far_train4: as learned; as drawn in the training; first decision made for it), one block of lanes each. -> {condition: statistics}"""
    import far_eval as FE
    from far_d4 import NONE, ONE, TWO
    n, T = env.N // env.tiles, len(conditions)
    assert env.tiles == T
    block = torch.arange(T, device=env.device).repeat_interleave(n)
    is_ = {q: torch.zeros_like(block, dtype=torch.bool) for q in (*CONDITIONS, *MORE)}
    is_.update({q: block == i for i, q in enumerate(conditions)})
    drawn = is_['drawn'] | is_['drawn_kept']
    made, stay, first = is_['one'] | is_['two'] | is_['one_free'] | is_['two_free'], is_['one'] | is_['two'] | is_['drawn_kept'] | is_['by_value'], {}
    want = torch.where(is_['one'] | is_['one_free'], float(ONE), float(TWO))
    env.gen.manual_seed(seed), torch.manual_seed(0)

    def fn(e):
        e.decide &= ~is_['none']
        o = e.get_observations()
        d = actor.global_dist(o)
        if not first:
            first.update(first_kind=d.pi.argmax(-1).float(), first_p_none=d.pi[:, NONE].exp(), first_p_one=d.pi[:, ONE].exp(), first_p_two=d.pi[:, TWO].exp())
            if critic is not None:
                first.update({f'first_q_{q}': critic.over_v(o, torch.full((e.N,), k, device=e.device)) for q, k in (('none', NONE), ('one', ONE), ('two', TWO))}, first_v=critic(o)[:, 0])
                best = 1. + torch.stack([first[f'first_q_{q}'] for q in ('none', 'one', 'two')], -1).argmax(-1)
                want.copy_(torch.where(is_['by_value'], best, want))
        g = torch.where(drawn[:, None], d.sample(), d.sample(mode=True))
        start = e.first & ~e.was_held
        g[:, 0] = torch.where((made | is_['by_value']) & start, want, torch.where(stay & e.via_on & ~e.was_held & ~start, 0., g[:, 0]))
        e.set_global(g)
        o = e.after_decision(o)
        a = actor(o, stochastic_output=True)
        e.keep_noise(actor.drawn)
        return e.make_plan(torch.where(drawn[:, None], a, actor(o)))
    with torch.inference_mode():
        K = FE.rollout(env, fn)
    K.update({q: x.cpu() for q, x in first.items()})
    out = {}
    for i, q in enumerate(conditions):
        out[q] = {k: x[i * n:(i + 1) * n].clone() for k, x in K.items() if x.dim() <= 2 or k in ('track', 'table')}
        assert torch.equal(out[q]['i_key'], K['i_key'][:n])                 # the same starts
    return out


NINE = ('policy', 'drawn', 'none', 'one_free', 'two_free', 'value_free')    # stage 9. *_free: only the first decision is made for the policy, the rest is its own; value_free: kind with the largest Q(s, kind)
NOISY = ('none_drawn', 'one_drawn')                                         # as one_free and none, but everything else is drawn as in the training


def evaluate_first(env, actor, critic, seed, conditions, scale=None):
    """As evaluate_together, but only the kind of the first decision is ever set. scale [conditions]: factor on the deviations of the numbers of a way at the first decision, which are drawn then
    even in conditions that otherwise use the mean action (diagnosis before stage 9). Afterwards every condition decides as the policy, 'none' too."""
    import far_eval as FE
    from far_d4 import NONE, ONE, TWO
    n, T = env.N // env.tiles, len(conditions)
    assert env.tiles == T
    dev, block = env.device, torch.arange(env.tiles, device=env.device).repeat_interleave(n)
    pick = lambda f: torch.tensor([bool(f(q)) for q in conditions], device=dev)[block]
    drawn, by_q = pick(lambda q: 'drawn' in q), pick(lambda q: q.startswith('value'))
    want = torch.tensor([float(NONE if q.startswith('none') else ONE if q.startswith('one') else TWO if q.startswith('two') else -1) for q in conditions], device=dev)[block]
    f = None if scale is None else torch.tensor(scale, device=dev)[block][:, None]
    first = {}
    env.gen.manual_seed(seed), torch.manual_seed(0)

    def fn(e):
        o = e.get_observations()
        d = actor.global_dist(o)
        q = torch.stack([critic.over_v(o, torch.full((e.N,), k, device=dev)) for k in (NONE, ONE, TWO)], -1)
        if not first:
            first.update(first_kind=d.pi.argmax(-1).float(), first_p_none=d.pi[:, NONE].exp(), first_p_one=d.pi[:, ONE].exp(), first_p_two=d.pi[:, TWO].exp(), first_q_none=q[:, 0], first_q_one=q[:, 1], first_q_two=q[:, 2], first_v=critic(o)[:, 0])
        mean, g = d.sample(mode=True), d.sample()
        g = torch.where(drawn[:, None], g, mean)
        start = e.first & ~e.was_held & e.decide
        if f is not None:
            g[:, 2:] = torch.where(start[:, None], mean[:, 2:] + f * d.std * torch.randn_like(mean[:, 2:]), g[:, 2:])
        g[:, 0] = torch.where(start & by_q, 1. + q.argmax(-1), torch.where(start & (want > 0), want, g[:, 0]))
        first.setdefault('drawn_kind', torch.where(start, g[:, 0], 0.))
        e.set_global(g)
        o = e.after_decision(o)
        a = actor(o, stochastic_output=True)
        e.keep_noise(actor.drawn)
        return e.make_plan(torch.where(drawn[:, None], a, actor(o)))
    with torch.inference_mode():
        K = FE.rollout(env, fn)
    K.update({q: x.cpu() for q, x in first.items()})
    out = {}
    for i, q in enumerate(conditions):
        out[q] = {k: x[i * n:(i + 1) * n].clone() for k, x in K.items() if x.dim() <= 2 or k in ('track', 'table')}
        assert torch.equal(out[q]['i_key'], K['i_key'][:n])
    return out


def compare(n=2048):
    """The policy of stage 7 (D3-G) and the same scenes: slow, fast, slow, fast in one process. Same starts and the same commands for 6 s (recorded in the first run), so that
    differences come from the backend; slow against slow shows what PhysX itself does not repeat."""
    import far_eval as FE
    import far_train4 as F
    c = F.config(num_envs=n)
    b = FE.backend(c)
    e = F.GlobalEnv(c, F.DEV, b)
    act = F.networks(e, c, 'D3G', HERE / 'results/stage7/D3G/model_2.5M.pt', 1.)[0].actor.eval()
    fn, S, cmds, slow = F.act_fn(act, 'D3G'), [], [], sim.PhysicsBackend
    fast_adv = b.advance

    def run(kind, rec):
        log, i = [], [0]
        f = (lambda *a: slow.advance(b, *a)) if kind == 'slow' else fast_adv

        def adv(*a):
            if rec:
                cmds.append([x.clone() for x in a])
            f(*(a if rec else cmds[i[0]]))
            i[0] += 1
            log.append(torch.cat((b.p, b.v, b.q, b.obj_p, b.obj_axis, b.F.flatten(1), b.touch[:, None], b.contact_max[:, None]), -1).clone())
        b.advance = adv
        e.gen.manual_seed(FE.SEED), torch.manual_seed(0)
        with torch.inference_mode():
            e.last_plan = None
            e.reset(torch.ones(n, dtype=torch.bool, device=F.DEV))
            for _ in range(60):
                e.step_plan(fn(e))
        return torch.stack(log)
    for k, kind in enumerate(('slow', 'fast', 'slow', 'fast')):
        S.append(run(kind, k == 0))
    names = dict(tcp=slice(0, 4), speed=slice(4, 8), fingers=slice(8, 10), object=slice(10, 13), axis=slice(13, 16), forces=slice(16, 22), touch=slice(22, 23), table=slice(23, 24))
    for a, q in ((0, 1), (0, 2), (1, 3), (1, 2)):
        d = (S[a] - S[q]).abs()
        print('COMPARE', a, q, {m: dict(first_tick=float(d[0, :, s].max()), median=float(d[:, :, s].median()), p99=float(d[::10, :, s].flatten()[:4000000].quantile(.99)), largest=float(d[:, :, s].max())) for m, s in names.items()}, flush=True)
    FE.leave()


if __name__ == '__main__':
    compare(*(int(x) for x in sys.argv[1:]))
