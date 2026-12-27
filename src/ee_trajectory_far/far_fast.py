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


def evaluate_together(env, actor, seed):
    """One checkpoint of D4 under CONDITIONS (far_train4: as learned; as drawn in the training; first decision made for it), one block of lanes each. -> {condition: statistics}"""
    import far_eval as FE
    from far_d4 import NONE, ONE, TWO
    n, T = env.N // env.tiles, len(CONDITIONS)
    assert env.tiles == T
    block = torch.arange(T, device=env.device).repeat_interleave(n)
    is_ = {q: block == i for i, q in enumerate(CONDITIONS)}
    made, first = is_['one'] | is_['two'], {}
    want = torch.where(is_['one'], float(ONE), float(TWO))
    env.gen.manual_seed(seed), torch.manual_seed(0)

    def fn(e):
        e.decide &= ~is_['none']
        o = e.get_observations()
        d = actor.global_dist(o)
        if not first:
            first.update(first_kind=d.pi.argmax(-1).float(), first_p_none=d.pi[:, NONE].exp(), first_p_one=d.pi[:, ONE].exp(), first_p_two=d.pi[:, TWO].exp())
        g = torch.where(is_['drawn'][:, None], d.sample(), d.sample(mode=True))
        start = e.first & ~e.was_held
        g[:, 0] = torch.where(made & start, want, torch.where(made & e.via_on & ~e.was_held, 0., g[:, 0]))
        e.set_global(g)
        o = e.after_decision(o)
        a = actor(o, stochastic_output=True)
        e.keep_noise(actor.drawn)
        return e.make_plan(torch.where(is_['drawn'][:, None], a, actor(o)))
    with torch.inference_mode():
        K = FE.rollout(env, fn)
    K.update({q: x.cpu() for q, x in first.items()})
    out = {}
    for i, q in enumerate(CONDITIONS):
        out[q] = {k: x[i * n:(i + 1) * n].clone() for k, x in K.items() if x.dim() <= 2 or k in ('track', 'table')}
        assert torch.equal(out[q]['i_key'], K['i_key'][:n])                 # the same starts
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
