"""Stage 18: S3a, the grasp and the leaving are one motion. The plan through the grasp candidate (place, yaw, speed of the passage, direction and speed of the leaving, the way until there) is no longer dropped when the object is held.
Structure only, no learning. Rewards of S1b, F1, limits, automatic closing, networks and observation unchanged; no look ahead in the reward (S2).

  S1b    as before: with the hold the 10 Hz head plans the leaving anew
  S3a-0  (diagnosis) the rest of the plan goes on unchanged
  S3a-1  the rest goes on, its end may be moved a little by the outputs of the local plan (place 5 cm, height 2 cm, yaw 3 deg, velocity 0.1 m/s, 0.05 m/s upwards; times (rest of the time)^2 below 1 s, always counted from the end that was
         planned before the hold: corrections do not add up). Solved from the present reference state: no jump up to the acceleration
Until the beam nothing changes: at 10 Hz the candidate and its leaving are planned anew (median change of the leaving 6 cm). While closing the plan goes on as before.

  grasped as planned                      the plan goes on (without a correction the curve solved again is the same one)
  hold earlier or later than planned      S3a-1: the rest is solved from the state reached to the planned end; also when the candidate itself is not reached yet
  small errors of the drive               corrected by the same outputs (they see the error)
  object not between the fingers as it should be (opening), drive more than 5 cm off      given up: planned anew by the 10 Hz head
  limits                                  a correction that breaks a limit is left out; a rest that breaks one is given up, then the fallback of the env (previous plan, brake)
  end of the plan (last 0.1 s)            the 10 Hz head goes on from there
Not covered: an object that has moved before the beam is not seen by the policy (it knows the first place only, as before).

Diagnosis after the verdict (structure or policy?): S3a1best = S3a-1 with the grasps of the policy, only direction and speed of the leaving exchanged once, when the first plan through a candidate is made, for those with the least cost of F1
among 24 directions x 4 speeds (nearest to the choice of the policy within 0.01 s). Shows what the structure allows. Never a policy, a teacher or a target.

  python far_eighteen.py record best            # -> motion_V_S3a1best_S1b.pt
  python far_eighteen.py record val | seen      # motions, plans, jumps (physics, no learning) -> ../ee_reachability/cache/motion_{V,E}_<structure>_<policy>.pt
  python ../ee_reachability/stage18.py solve | judge
  python far_eighteen.py film S1b|S3a1 name=lane ..       # EE in Isaac Sim -> results/videos_isaac/stage18

RULE, fixed before the figures were seen (2026-12-29). S3a-1 with the policy S1b (not adapted to the structure), the 512 validation starts of stage 17, seen from the first plan through a candidate:
 (1) reference 0.5 s after the hold, plan against motion: median at most 10 cm
 (2) rank correlation (ties share a rank) of the planned cost of F1 with the cost paid, 2 s, at least 0.7
 (3) direction of the first 0.5 s after the hold: median error at most half of that of S1b, and smaller start by start (95 %)
 (4) C2: jumps between two plans at most 0.1 mm, 0.1 deg, 1 mm/s, 0.1 deg/s, 0.01 m/s2, 1 deg/s2 (place, yaw and their first two derivatives); squared jerk from 0.3 s before the beam to 0.5 s after the hold at most 1.1 x S1b (translation and yaw)
 (5) steps that break a limit: not more than in S1b
Success, whole body and contacts are reported, not judged: the policy has never been trained with this structure."""
import argparse
import math
import sys
import time

import torch

import far_d5 as D5
import far_eval as FE
import far_fifteen as X
import far_flow as W
import far_g as S
import far_seventeen as Q
import far_sixteen as Y
import gripper as G
from far_config import run_info
from far_env import unit
from trajectory import HOLDING, Planner, quintic, rot2, wrap

DEV, CACHE = X.DEV, Q.CACHE
PLACE, HEIGHT, TURN, SPEED, LIFT, OFF = .05, .02, math.radians(3), .1, .05, .05


def leaving(cls, small):
    """small: False S3a-0, True S3a-1."""
    class Leaving(cls):
        def _still_held(self):
            op, d = G.opening(self.back.q.mean(-1)), self.scene['d']
            return (op - d > -self.cfg.open_tol) & (op - d < self.cfg.open_tol_hi) & ((self.back.p[:, :3] - self.ref[0][:, :3]).norm(dim=-1) < OFF)

        def _through_candidate(self, local, a, q):
            was, old = self.commit.clone(), self.last_plan
            out = super()._through_candidate(local, a, q)
            N, dt, z = self.N, self.cfg.dt, torch.zeros(self.N, device=self.device)
            if not hasattr(self, 'leave_T'):
                self.leave_on, self.leave_T, self.leave_p, self.leave_v = z.bool(), z, torch.zeros(N, 4, device=self.device), torch.zeros(N, 4, device=self.device)
            self.gave = z.long()                                            # 1 the object, 2 limits, 3 the end (diagnosis)
            if old is None:
                return out
            held = was & self.hist_ok & (self.grip.state == HOLDING)
            left = old['T1'] + old['T2'] >= 2 * dt - 1e-4
            sound = (old['ratio'] <= 1.001) & ~self.braked
            on = held & left & sound & self._still_held()
            self.gave = torch.where(held & ~on, torch.where(~left, 3, torch.where(~sound, 2, 1)), 0)
            rest = Planner.rest_of(old, dt)
            fresh = on & ~self.leave_on
            if bool(fresh.any()):                                           # the end that was planned before the hold
                p, v, _, _ = (x[:, 0] for x in Planner.sample(rest, (rest['T1'] + rest['T2'])[:, None] - 1e-5))
                self.leave_p, self.leave_v = torch.where(fresh[:, None], p, self.leave_p), torch.where(fresh[:, None], v, self.leave_v)
            self.leave_T = torch.where(fresh, rest['T1'] + rest['T2'], self.leave_T - dt)
            self.leave_on = on
            new = rest
            if small:
                yaw, x, T = self.ref[0][:, 3], a[:, :9].clamp(-1, 1), self.leave_T.clamp_min(.1)
                f = T.clamp(0, 1).square()[:, None]
                p1 = self.leave_p + f * torch.cat((PLACE * rot2(yaw, unit(x[:, :2])), HEIGHT * x[:, 2:3], TURN * x[:, 3:4]), -1)
                v1 = self.leave_v + f * torch.cat((SPEED * rot2(yaw, unit(x[:, 4:6])), LIFT * x[:, 6:7], 0 * x[:, 7:8]), -1)
                p1[:, 3] = yaw + wrap(p1[:, 3] - yaw)
                c2 = quintic(*self.ref, p1, v1, 0 * v1, T)
                r = self.planner.ratio(c2, T)
                ok = on & (r.amax(-1) <= 1.) & (T > .3)                     # the last moments are not solved again (rounding / T^3)
                self.corrected_leave = ok
                mix = dict(c1=torch.zeros_like(c2), c2=c2, T1=z, T2=T, single=on | True, pm=p1, pe=p1, ratio=r.amax(-1), raw_ratio=r.amax(-1), raw_orders=r, orders=r)
                new = {k: torch.where(ok.view(-1, *([1] * (v.dim() - 1))), mix[k], v) if k in mix else v for k, v in rest.items()}
            for k in out:
                if k in new:
                    out[k] = torch.where(on.view(-1, *([1] * (out[k].dim() - 1))), new[k], out[k])
            self.commit, self.eta = self.commit | on, torch.where(on, (out['T1'] - dt).clamp_min(0), self.eta)
            return out

        def step_plan(self, plan):
            first, ref, j = ~self.hist_ok, [x.clone() for x in self.ref], getattr(self, 'jerk_end', None)
            out = super().step_plan(plan)
            s0 = [x[:, 0] for x in Planner.sample(self.last_plan, torch.zeros(self.N, 1, device=self.device))]
            d = [x - y for x, y in zip(s0, ref)] + [s0[3] - j if j is not None else 0 * s0[3]]
            d[0] = torch.cat((d[0][:, :3], wrap(d[0][:, 3:])), -1)
            self.jump = torch.stack([w for x in d for w in (x[:, :3].norm(dim=-1), x[:, 3].abs())], 1) * ~first[:, None]      # place, yaw, their speeds, accelerations, jerks
            self.jerk_end = Planner.sample(self.last_plan, torch.full((self.N, 1), self.cfg.dt, device=self.device))[3][:, 0]
            return out
    return Leaving


def exchanged(cls):
    class Exchanged(cls):
        def _through_candidate(self, local, a, q):
            from trajectory import poly
            N, dev, c = self.N, self.device, self.cfg
            if not hasattr(self, 'other'):
                self.other, self.least, self.own_cost = torch.zeros(N, 2, device=dev), torch.zeros(N, device=dev), torch.zeros(N, device=dev)
            new = ~(self.commit & self.hist_ok) & (self.grip.state == 0)    # until a plan through a candidate exists
            if bool(new.any()):
                h = torch.cat((q[:, 5:6], q[:, 5:6] + torch.arange(1, 24, device=dev) * 2 * math.pi / 24), 1)                 # own direction first
                sp = torch.stack((q[:, 6], *(torch.full((N,), v, device=dev) for v in (.3, .6, .9))), 1)
                h, sp = h[:, :, None].expand(N, 24, 4).reshape(N, 96), sp[:, None].expand(N, 24, 4).reshape(N, 96)
                M, z = N * 96, torch.zeros(N * 96, device=dev)
                r = lambda x: x.repeat_interleave(96, 0)
                vec = lambda s, g: torch.stack((s * torch.cos(g), s * torch.sin(g), z, z), -1)
                p1, v1, v2, T = r(torch.cat((q[:, :3], q[:, 3:4]), -1)), vec(r(q[:, 4]), r(q[:, 3])), vec(sp.flatten(), h.flatten()), z + c.c_exit_time
                p2 = p1 + (v1 + v2) / 2 * T[:, None] + torch.stack((z, z, c.c_lift * (r(a[:, 2]).clamp(-1, 1) + 1) / 2, z), -1)
                c2 = quintic(p1, v1, 0 * v1, p2, v2, 0 * v1, T)
                u = .05 * torch.arange(1, 21, device=dev)
                cost = self.lack(poly(c2, u[None].expand(M, 20))[0].reshape(N, 96 * 20, 4)).reshape(N, 96, 20).sum(-1) * .05
                cost = torch.where(self.planner.ratio(c2, T).amax(-1).view(N, 96) <= 1., cost, 9.)
                away = (vec(sp.flatten(), h.flatten()) - r(vec_(q[:, 6], q[:, 5])))[:, :2].norm(dim=-1).view(N, 96)
                i = torch.where(cost <= cost.amin(1, True) + .01, away, 99.).argmin(1)
                k = torch.arange(N, device=dev)
                self.other = torch.where(new[:, None], torch.stack((wrap(h[k, i]), sp[k, i]), -1), self.other)
                self.least, self.own_cost = torch.where(new, cost.amin(1), self.least), torch.where(new, cost[:, 0], self.own_cost)
            q = torch.cat((q[:, :5], self.other), -1)
            self.cand = torch.where((self.grip.state == 0)[:, None], q, self.cand)
            return super()._through_candidate(local, a, q)
    return Exchanged


def vec_(s, h):
    return torch.stack((s * torch.cos(h), s * torch.sin(h), 0 * s, 0 * s), -1)


STRUCTURES = dict(S1b=None, S3a0=False, S3a1=True, S3a1best=True)


def env_of(c, back, tiles, structure='S3a1', record=False, mix=False, look=None):
    """look: seconds, only to write down what is planned (the potential of S2 is measured by it and taken out of the reward again)."""
    from dataclasses import replace
    base = W.flowing(tiles)
    w, base.w_flow = W.REWARD['S1']
    base.stay = True
    cls = Y.timed(X.room(base, X.WEIGHT), True, True)
    if STRUCTURES[structure] is not None:
        cls = leaving(cls, STRUCTURES[structure])
    if look:
        cls = Q.ahead(cls, look)
    if structure == 'S3a1best':
        cls = exchanged(cls)
    return cls(replace(c, **w, **(dict(mix=(.2, .2)) if mix else {})), DEV, back, record=record)


def record(a):
    """The recorder of stage 17 for other structures; same starts, sizes and seeds."""
    KEEP = ('p', 'v', 'pref', 'ir', 'state', 'obj', 'live', 'a', 'vref', 'aref', 'jref', 'q', 'held')
    val = a.which != 'seen'
    n, seed, sizes = (1024, Q.SEED_CHECK, S.SIZES_VAL) if val else (2048, FE.SEED, 0)
    c = D5.settings(n, 1, sizes)
    back = FE.backend(c)
    for st, name in (('S3a1best', 'S1b'),) if a.which == 'best' else (('S3a0', 'S1b'), ('S3a1', 'S1b'), ('S3a1', 'R3')) if val else (('S3a0', 'S1b'), ('S3a1', 'S1b')):
        t0 = time.time()
        env = env_of(c, back, 1, st, record=True, look=2.)
        fn, start, more = S.blocks(env, [(W.load(env, Q.MODELS[name])['B'], 'mode')], {}), {}, []

        def spy(e, fn=fn, start=start):
            if not start:
                start.update({k: e.scene[k].clone().cpu() for k in ('centre', 'tyaw', 'half', 'top', 'thick', 'obj', 'region', 'edge_n', 'd', 'h', 'v_max')})
            return fn(e)
        step = env.step_plan

        def stepped(plan):
            r = step(plan)
            more.append(dict(jump=env.jump.cpu(), leaving=env.leave_on.cpu().clone(), gave=env.gave.cpu().clone(), **({q: getattr(env, q).cpu().clone() for q in ('least', 'own_cost')} if st == 'S3a1best' else {}), small=getattr(env, 'corrected_leave', env.leave_on & False).cpu().clone()))
            return r
        env.step_plan = stepped
        env.gen.manual_seed(seed), torch.manual_seed(0)
        env.trail = []
        with torch.inference_mode():
            K, rec = FE.rollout(env, spy, keep_frames=True, stop=W.STOP)
        T = {k: torch.stack([f[k].cpu() for _, F_, _ in rec for f in F_], 1) for k in KEEP}
        T['live'] &= ~torch.stack([d.cpu() for _, _, d in rec], 1).repeat_interleave(len(rec[0][1]), 1)
        steps = T['live'].sum(1)
        T = {k: v[:, :int(steps.max())].clone() for k, v in T.items()}
        A = {k: torch.stack([x[k] for x in env.trail], 1) for k in env.trail[0]} | {k: torch.stack([x[k] for x in more], 1) for k in more[0]}
        to = f'{"V" if val else "E"}_{st}_{name}'
        torch.save(dict(name=to, model=str(Q.MODELS[name]), structure=st, run=run_info(), tick=.01, motion=T, ticks=steps, scene=start, stats={k: v for k, v in K.items() if v.dim() <= 2}, ahead=A, seed=seed), CACHE / f'motion_{to}.pt')
        old = torch.load(CACHE / f'motion_{"V" if val else "E"}_{name}.pt', weights_only=False, map_location='cpu')
        assert torch.equal(old['stats']['i_key'], K['i_key']), 'other starts'
        print('RECORDED', to, 'success', round(float((K['true_success'] > 0).float().mean()), 3), 'before', round(float((old['stats']['true_success'] > 0).float().mean()), 3), 'v_hold', round(float(K['v_at_hold'].mean()), 3), 'steps on the leaving plan', round(float(A['leaving'].float().sum(1).mean()), 2), round(time.time() - t0), 's', flush=True)
        del rec, T, K, A, env, old
        torch.cuda.empty_cache()


def film(a):
    """far_film.py with the structure S3a-1 and the policy S1b (not trained with it); lanes of the common starts."""
    import far_film
    if a.which == 'S3a1':
        W.env_of = lambda c, back, tiles, **k: env_of(c, back, tiles, 'S3a1', record=True)
    sys.argv = ['far_film.py', '--run', f'S1b={Q.MODELS["S1b"]}', '--stage7', 'R_B', '--name', f'stage18/{a.which}', '--lanes', *a.lanes]
    far_film.main()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('record', 'film'))
    p.add_argument('which', nargs='?', choices=('val', 'seen', 'best', 'S1b', 'S3a1'), default='val')
    p.add_argument('lanes', nargs='*', help='film: name=episode')
    a = p.parse_args()
    globals()[a.what](a)
    FE.leave()
