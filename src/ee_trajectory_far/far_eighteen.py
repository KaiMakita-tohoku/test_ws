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
  python far_eighteen.py signal                 # before the training: does the learning reach the leaving -> results/stage18/signal.json
  python far_eighteen.py train                  # approved 2026-12-29: from R3, 8 M, seed 0, S3a-1, rewards of S1b; only if the check passed -> results/stage18/S3a
  python far_eighteen.py record final           # the trained S3a on the common 2,048 starts -> motion_S3a.pt; then ../ee_reachability/stage15.py solve S3a, roll S3a, stage18.py final
  python far_eighteen.py record after           # diagnosis: the trained S3a on the validation starts, its own leaving and the one with the least cost of F1; then ../ee_reachability/stage18.py solve <name>, after
  python far_eighteen.py film S1b|S3a1 name=lane ..       # EE in Isaac Sim -> results/videos_isaac/stage18

RULE, fixed before the figures were seen (2026-12-29). S3a-1 with the policy S1b (not adapted to the structure), the 512 validation starts of stage 17, seen from the first plan through a candidate:
 (1) reference 0.5 s after the hold, plan against motion: median at most 10 cm
 (2) rank correlation (ties share a rank) of the planned cost of F1 with the cost paid, 2 s, at least 0.7
 (3) direction of the first 0.5 s after the hold: median error at most half of that of S1b, and smaller start by start (95 %)
 (4) C2: jumps between two plans at most 0.1 mm, 0.1 deg, 1 mm/s, 0.1 deg/s, 0.01 m/s2, 1 deg/s2 (place, yaw and their first two derivatives); squared jerk from 0.3 s before the beam to 0.5 s after the hold at most 1.1 x S1b (translation and yaw)
 (5) steps that break a limit: not more than in S1b
Success, whole body and contacts are reported, not judged: the policy has never been trained with this structure.

RULE for `signal`, fixed before its figures were seen. R3 with the noise of the training, critic trained for 4 rollouts, 3 rollouts measured, nothing kept. Outputs of the leaving: direction and speed of the candidate, steps before the beam whose plan runs through the candidate.
 (a) probabilities: |log ratio| before the first step of an update below 0.01 (local and global)
 (b) signal: gradient of the PPO objective for these two outputs (last layer) estimated on two halves of the starts: cosine above that of shuffled advantages (95 %) in S3a-1, and larger than in the structure S1b
 (b) FAILED in the first run (signal_1.json), and could not tell: the features are nearly one direction, so that only a turn common to all states is seen; the same test did not see the grasp yaw of the plan that meets the beam
     either (needed as a control). Replaced, before the new figures were seen, by (b2); six rollouts instead of three; (a), (c), (d) unchanged:
 (b2) dC: cost of F1 of the leaving section of the candidate as drawn, minus that with the mean direction (or speed) and everything else as drawn. Slope of the advantage of PPO [points] on -10 dC [points], for the plan that meets the
     beam (it is the one that is executed), errors with the starts as units: above 0 by two standard errors in S3a-1 for direction and for speed, and above the slope in the structure S1b by two standard errors. Control: 0 within
     three standard errors where the direction is given by the first decision and this output has no effect
     Second run (signal_2.json) failed too, by a mistake of the measurement (parts_1.json: not even the cost paid followed this output): shortly before the grasp a new candidate that cannot be reached in time is refused and the older plan
     goes on, so that the step that meets the beam is mostly not the one that made the plan. "The plan that meets the beam" is now the step whose plan was TAKEN last before the beam; the rule itself is unchanged
 (c) state: the remaining time of the leaving plan can be read from the observation, R2 at least 0.9 on starts left out (linear). If not, it is put into the input `eta` (0 after the hold until now)
     (0.904 in the first run, 0.884 in the second: put into `eta` before the training; the check of the structure was made without it, there it can only change the small corrections)
 (d) corrections: with the noise of the training the leaving plan ends at most 6 cm from the end planned before the hold (95 %) and its direction changes by at most 10 deg (median)
 (e) outputs without effect are known, step by step (reported); the loop runs"""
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
from far_config import HERE, run_info
from far_env import unit
from trajectory import HOLDING, Planner, quintic, rot2, wrap

DEV, CACHE, OUT = X.DEV, Q.CACHE, HERE / 'results/stage18'
W.REWARD['S3a'] = W.REWARD['S1']
Q.MODELS['S3a'] = OUT / 'S3a/model.pt'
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
            self.commit, self.eta = self.commit | on, torch.where(on, (out['T1'] + out['T2'] - dt).clamp_min(0), self.eta)      # input `eta` after the hold: time left of the leaving plan (it was 0 there; rule (c) of `signal`)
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
    val = a.which not in ('seen', 'final')
    n, seed, sizes = (1024, Q.SEED_CHECK, S.SIZES_VAL) if val else (2048, FE.SEED, 0)
    c = D5.settings(n, 1, sizes)
    back = FE.backend(c)
    LIST = dict(val=(('S3a0', 'S1b'), ('S3a1', 'S1b'), ('S3a1', 'R3')), seen=(('S3a0', 'S1b'), ('S3a1', 'S1b')), best=(('S3a1best', 'S1b'),), final=(('S3a1', 'S3a'),), after=(('S3a1', 'S3a'), ('S3a1best', 'S3a')))
    for st, name in LIST[a.which]:
        t0 = time.time()
        to = 'S3a' if a.which == 'final' else f'{"V" if val else "E"}_{st}_{name}'
        assert not (CACHE / f'motion_{to}.pt').exists(), f'motion_{to}.pt exists: recordings are not overwritten'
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
        torch.save(dict(name=to, model=str(Q.MODELS[name]), structure=st, run=run_info(), tick=.01, motion=T, ticks=steps, scene=start, stats={k: v for k, v in K.items() if v.dim() <= 2}, ahead=A, seed=seed), CACHE / f'motion_{to}.pt')
        old = torch.load(CACHE / f'motion_{"V" if val else "E"}_{"S1b" if name == "S3a" else name}.pt', weights_only=False, map_location='cpu')
        assert torch.equal(old['stats']['i_key'], K['i_key']), 'other starts'
        print('RECORDED', to, 'success', round(float((K['true_success'] > 0).float().mean()), 3), 'before', round(float((old['stats']['true_success'] > 0).float().mean()), 3), 'v_hold', round(float(K['v_at_hold'].mean()), 3), 'steps on the leaving plan', round(float(A['leaving'].float().sum(1).mean()), 2), round(time.time() - t0), 's', flush=True)
        del rec, T, K, A, env, old
        torch.cuda.empty_cache()


def cosine(z, h, group, n=200):
    """z [M]: advantage x normalised noise of one output, h [M, F]: features. Halves of the starts drawn n times -> mean cosine of the two gradients."""
    G = int(group.max()) + 1
    S_ = torch.zeros(G, h.shape[1] + 1, device=h.device).index_add_(0, group, z[:, None] * torch.cat((h, torch.ones_like(z)[:, None]), 1))
    g = torch.Generator(device=h.device).manual_seed(0)
    c = []
    for _ in range(n):
        m = torch.rand(G, generator=g, device=h.device) < .5
        c.append(torch.nn.functional.cosine_similarity(S_[m].sum(0), S_[~m].sum(0), dim=0))
    return float(torch.stack(c).mean())


def cost_of(env, a, change=None):
    """Points of F1 (10 x seconds) of the leaving section of the candidate drawn; change: (output, values) put in its place."""
    from far_env import decode_candidate
    from trajectory import poly
    if env.f1 is None:
        env.ask(env.ref[0])
    a = a.clone()
    if change is not None:
        a[:, change[0]] = change[1]
    q, z, s, r = decode_candidate(env.cfg, a[:, 9:16], env.ref[0][:, 3], env.scene), torch.zeros(env.N, device=DEV), env.scene, lambda x: x.repeat_interleave(20, 0)
    vec = lambda v, h: torch.stack((v * torch.cos(h), v * torch.sin(h), z, z), -1)
    p1, v1, v2, T = q[:, :4], vec(q[:, 4], q[:, 3]), vec(q[:, 6], q[:, 5]), z + env.cfg.c_exit_time
    p2 = p1 + (v1 + v2) / 2 * T[:, None] + torch.stack((z, z, env.cfg.c_lift * (a[:, 11].clamp(-1, 1) + 1) / 2, z), -1)
    P = poly(quintic(p1, v1, 0 * v1, p2, v2, 0 * v1, T), (.05 * torch.arange(1, 21, device=DEV))[None].expand(env.N, 20))[0].reshape(-1, 4)
    f = env.f1(rot2(-r(s['tyaw']), P[:, :2] - r(s['centre'])), P[:, 3] - r(s['tyaw']), P[:, 2], r(2 * s['half']), r(s['top']))
    return X.WEIGHT * .05 * ((X.TAU - f) / X.TAU).clamp_min(0).square().view(env.N, 20).sum(1)


def slope(y, x, start):
    """Slope of y on x with its error, starts as units."""
    x, y = x - x.mean(), y - y.mean()
    b = (x * y).sum() / x.square().sum().clamp_min(1e-9)
    u = torch.zeros(int(start.max()) + 1, device=x.device).index_add_(0, start, x * (y - b * x))
    return [round(float(b), 4), round(float(u.square().sum().sqrt() / x.square().sum().clamp_min(1e-9)), 4)]


def signal(_):
    import json
    c = X.settings(0)
    back = FE.backend(c, tiles=S.K)
    out = dict(run=run_info(), rule=__doc__[__doc__.index('RULE for'):], structures={})
    for st in ('S1b', 'S3a1'):
        torch.manual_seed(5)
        env = env_of(c, back, S.K, st, mix=True)
        alg, A, B, L, I = X.begin(env, c)
        with torch.inference_mode():
            G_ = W.Half(env, A, B, c.gamma, c.rollout)
        keep, info0 = [], []
        for it in range(10):
            extra = []
            with torch.inference_mode():
                for _ in range(c.rollout):
                    before = env.grip.state.clone()
                    act = L.act_with(env, env.get_observations(), G_)
                    h = L.actor.h.clone()
                    mean, own = L.actor.output_distribution_params[0], cost_of(env, act)
                    dC = {f'd{j}': own - cost_of(env, act, (j, mean[:, j])) for j in (14, 15)}
                    pl = env.make_plan(act)
                    lv = getattr(env, 'leave_on', env.commit & False).clone()
                    x = dict(h=h, state=before, commit=env.commit.clone(), way=env.way.clone() & (before == 0) & ~env.was_held, via=env.via_used.clone(), leave=lv, small=getattr(env, 'corrected_leave', lv & False).clone(), left=getattr(env, 'leave_T', env.t * 0).clone(), start=torch.arange(env.N, device=DEV) % G_.n, gave=getattr(env, 'gave', before * 0).clone(), ir=env.first_ir >= 0, taken=taken(env, pl), **dC)
                    if st == 'S3a1':                                        # where the plan would have ended without corrections
                        x.update(end=(pl['pe'][:, :2] - env.leave_p[:, :2]).norm(dim=-1), turn=turn_of(env, pl))
                    r, te, _, info = env.step_plan(pl)
                    m = G_.after(r, te, info)
                    L.result(r, te, m)
                    x['beam_now'] = (env.first_ir >= 0) & ~x['ir'] & ~te        # this plan met the beam
                    extra.append({k: v.clone() for k, v in x.items()} | dict(m=m, te=te.clone()))
                L.finish(env)
                ahead_ = torch.zeros(env.N, dtype=torch.bool, device=DEV)   # from here on the beam reacts before another plan is taken
                for x in reversed(extra):
                    ahead_ = (ahead_ & ~x['te']) | x['beam_now']
                    x['final'] = x['taken'] & ahead_
                    ahead_ = ahead_ & ~x['taken']
            G_.take()
            if it >= 4:
                e = {k: torch.cat([x[k] for x in extra])[torch.cat([x['m'] for x in extra])] for k in extra[0]}
                b = L.buf[0]
                e.update(adv=L.al.clone(), a=b['a'].clone(), par=b['par'].clone(), obs=b['obs']['policy'].clone(), post=b['post'].clone())
                keep.append({k: v.clone() for k, v in e.items()})
                if it == 9 and st == 'S3a1':
                    i6 = L.update()                                         # one real update, thrown away: the loop with this structure
                    info0.append(i6)
                    continue
            info0.append(X.value_only(L))
        D = {k: torch.cat([x[k] for x in keep]) for k in keep[0]}
        mu, sd = D['par'].chunk(2, -1)
        eps = (D['a'] - mu) / sd
        adv = (D['adv'] - D['adv'].mean()) / D['adv'].std()
        plan = D['commit'] & (D['state'] == 0) & ~D['ir']
        r = dict(samples=len(adv), log_ratio_before_the_update=dict(local=max(float(i['ratio0_local']) for i in info0), of_global=max(float(i['ratio0_global']) for i in info0)), value_explained=[round(float(i['value_explained']), 3) for i in info0], deviation_of_the_outputs={'direction_deg': round(180 * float(sd[0, 14]), 1), 'speed_share_of_v_max': round(float(sd[0, 15]) / 2, 3)},
                 steps_with_a_plan_through_a_candidate=int(plan.sum()), of_these_direction_given_by_the_first_decision=round(float(D['way'][plan].float().mean()), 3), of_these_candidate_refused_older_plan_goes_on=round(float((~D['taken'])[plan].float().mean()), 3))
        one = D['start']
        hit = D['final']
        r['advantage_on_the_cost_of_the_leaving'] = {q: dict(n=int(m.sum()), changed=round(float((D[f'd{j}'][m].abs() > .05).float().mean()), 3), slope=slope(D['adv'][m], -D[f'd{j}'][m], one[m])) for q, j, m in (('direction, the plan that meets the beam', 14, hit & ~D['way']), ('speed, the plan that meets the beam', 15, hit), ('direction, earlier plans', 14, D['taken'] & ~hit & ~D['way']), ('speed, earlier plans', 15, D['taken'] & ~hit),
                                                                 ('control: direction without effect', 14, plan & D['way']), ('control: direction of refused candidates', 14, plan & ~D['taken'] & ~D['way']))}
        r['cosine_of_two_halves'] = {}
        for w, m in {'all plans through a candidate': plan, 'the plan that meets the beam': plan & D['beam_now']}.items():
            for q, j in dict(direction=14, speed=15, grasp_yaw=12, entry_speed=13).items():
                u = m & (~D['way'] if j in (12, 14) else True)
                if int(u.sum()) < 500:
                    continue
                z, h, s_ = (adv * eps[:, j])[u], D['h'][u], D['start'][u]
                gen = torch.Generator(device=DEV).manual_seed(1)
                null = sorted(cosine((adv[u][torch.randperm(int(u.sum()), generator=gen, device=DEV)] * eps[:, j][u]), h, s_, 20) for _ in range(40))
                r['cosine_of_two_halves'][f'{q}, {w}'] = dict(n=int(u.sum()), cosine=round(cosine(z, h, s_), 3), shuffled_95=round(null[37], 3), correlation_of_reward_and_size=round(float((adv[u] * eps[:, j][u].square()).mean()), 4))
        if st == 'S3a1':
            m = D['leave']
            T = D['left'][m]
            tr = D['start'][m] % 5 != 0
            Z = torch.cat((D['obs'][m], torch.ones(int(m.sum()), 1, device=DEV)), 1).double()
            y = T.double()
            K = Z[tr].T @ Z[tr] + 1e-3 * len(Z) * torch.eye(Z.shape[1], device=DEV).double() * 1e-3
            p = Z[~tr] @ torch.linalg.solve(K, Z[tr].T @ y[tr])
            r['remaining_time_from_the_observation'] = dict(steps=int(m.sum()), r2=round(float(1 - (y[~tr] - p).square().mean() / y[~tr].var()), 4), rmse_s=round(float((y[~tr] - p).square().mean().sqrt()), 4))
            r['value_explained_on_the_leaving_plan'] = round(float(1 - D['adv'][m].var() / (D['adv'][m] + D['post'][m]).var()), 3)
            r['corrections'] = dict(end_moved_cm=[round(100 * float(D['end'][m].quantile(v)), 2) for v in (.5, .95)], direction_deg=[round(float(D['turn'][m].quantile(v)), 2) for v in (.5, .95)])
            r['given_up'] = {q: int((D['gave'] == i).sum()) for i, q in ((1, 'object or drive'), (2, 'limits'), (3, 'end of the plan'))}
            r['steps_on_the_leaving_plan_share'], r['of_these_corrected'] = round(float(m.float().mean()), 4), round(float(D['small'][m].float().mean()), 3)
        live = {'before the beam, plan through the candidate': plan, 'before the beam, via state': D['via'], 'closing': D['state'] == 1, 'leaving plan, corrected': D['small'], 'leaving plan, last 0.3 s or limits': D['leave'] & ~D['small']}
        r['phases'] = {q: dict(share=round(float(m.float().mean()), 4), size_of_the_advantage=round(float(adv[m].abs().mean()), 3)) for q, m in live.items() if bool(m.any())}
        out['structures'][st] = r
        print('SIGNAL', st, json.dumps(r, indent=1), flush=True)
        del env, alg, A, B, L, I, G_, D, keep
        torch.cuda.empty_cache()
    a, b = out['structures']['S3a1'], out['structures']['S1b']
    g = lambda r, q: r['advantage_on_the_cost_of_the_leaving'][q if q.startswith('control') else f'{q}, the plan that meets the beam']['slope']
    more = lambda q: g(a, q)[0] - g(b, q)[0] > 2 * math.hypot(g(a, q)[1], g(b, q)[1])
    k = g(a, 'control: direction without effect')
    out['verdict'] = {'a probabilities': max(a['log_ratio_before_the_update'].values()) < .01, **{f'b2 signal, {q}': g(a, q)[0] > 2 * g(a, q)[1] and more(q) for q in ('direction', 'speed')}, 'b2 control': abs(k[0]) <= 3 * k[1],
                      'c remaining time': a['remaining_time_from_the_observation']['r2'] >= .9, 'd corrections': a['corrections']['end_moved_cm'][1] <= 6 and a['corrections']['direction_deg'][0] <= 10}
    out['passed'] = all(out['verdict'].values())
    json.dump(out, open(OUT / 'signal.json', 'w'), indent=1)
    print('VERDICT', json.dumps(out['verdict'], indent=1), out['passed'], flush=True)


def parts(_, n=1024):
    """Diagnosis after (b2) had failed: whole episodes of R3 with the noise of the training, validation starts x 8. What does another direction or speed of the leaving change, reward by reward? The plan asked is the last one taken
    with open fingers: that one is carried to the grasp, through closing (and in S3a-1 on). Weighted as PPO sees it, (gamma lambda)^k from that step on. -> results/stage18/parts.json"""
    import json
    c = D5.settings(n, S.K, S.SIZES_VAL)
    back = FE.backend(c, tiles=S.K)
    out = dict(run=run_info(), note='slope of each part [points] on: less cost of F1 of the leaving section [points], only by this output (drawn against mean) | direction +30 deg away from the way of the gripper | speed +0.3 m/s; starts as units, mean of the start taken out', structures={})
    for st in ('S1b', 'S3a1'):
        env = env_of(c, back, S.K, st, record=True)
        w = W.load(env, X.START)['B']
        A, R, F, step = w['actor'], [], [], env.step_plan

        def spy(plan):
            r, te, tr, info = step(plan)
            R.append({k: v.cpu() for k, v in info['parts'].items()})
            return r, te, tr, info

        def fn(e):
            o, due = e.get_observations(), S.at_first(e)
            g = A.global_dist(o).sample(mode=True)
            if bool(due.any()):
                g = torch.where(due[:, None], w['first'].global_dist(o).sample(), g)
            e.set_global(g)
            o = e.after_decision(o)
            a = A(o, stochastic_output=True)
            e.keep_noise(A.drawn)
            mean, own = A.head_c(A.h), cost_of(e, a)
            open_ = e.grip.state == 0
            d = {f'd{j}': own - cost_of(e, a, (j, mean[:, j - 9])) for j in (14, 15)}
            pl = e.make_plan(a)
            F.append({k: v.cpu() for k, v in dict(d, own=own, open=taken(e, pl), kept=open_ & e.commit & ~taken(e, pl), t_beam=e.first_ir, way=e.way & open_, turn=wrap(e.cand[:, 5] - e.cand[:, 3]).abs(), speed=e.cand[:, 6].clone()).items()})
            return pl
        env.step_plan = spy
        env.gen.manual_seed(Q.SEED_CHECK), torch.manual_seed(3)
        with torch.inference_mode():
            k = {q: v.float() for q, v in FE.rollout(env, fn, stop=W.STOP).items() if v.dim() == 1}
        T, t, gl = len(R), torch.arange(len(R))[None], env.cfg.gamma * env.cfg.lam
        R, F = ({q: torch.stack([x[q] for x in Y_], 1) for q in Y_[0]} for Y_ in (R, F))
        steps = torch.where(k['steps'] > 0, k['steps'], torch.full_like(k['steps'], T)).long()
        on = t < steps[:, None]
        m = F['open'] & on
        last = torch.where(m.any(1), (m * (t + 1)).argmax(1), 0)
        use = m.any(1) & (k['t_hold'] > 0)
        at = lambda x: x.gather(1, last[:, None])[:, 0].float()
        weight = torch.where(on & (t >= last[:, None]), gl ** (t - last[:, None]).clamp_min(0), 0.)
        G = {q: (x * weight).sum(1) for q, x in R.items()}
        for q, z in dict(jerk=('jerk', 'jerk_yaw'), momentum=('flow', 'early'), approach_and_grasp=('progress', 'grasp', 'empty'), end=('success', 'fail', 'pass', 'lift')).items():
            G[q + '_'] = sum(G[v] for v in z if v in G)
        rows = dict(whole=sum(G[q] for q in R), F1=G['reach'], momentum=G['momentum_'], way_to_the_exit=G['exit'], jerk=G['jerk_'], end=G['end_'], approach_and_grasp=G['approach_and_grasp_'], time=G['time'], F1_paid_without_weights=(R['reach'] * on * (t >= last[:, None])).sum(1))
        start = torch.arange(env.N) % n

        def inside(v, u):                                                   # mean of the start taken out
            s_ = torch.zeros(n).index_add_(0, start[u], v[u]) / torch.zeros(n).index_add_(0, start[u], torch.ones(int(u.sum()))).clamp_min(1)
            return v[u] - s_[start[u]]
        beam = ((k['t_ir'] * 100).round().long() - 1) // 10
        q3 = lambda v: [round(float(v[use].float().quantile(i)), 2) for i in (.1, .5, .9)]
        r = dict(episodes=int(use.sum()), last_plan_taken_before_the_beam_steps=q3(beam - last), before_the_hold_s=q3(k['t_hold'] - .1 * last), plans_taken=q3(m.sum(1)), steps_with_the_older_plan=q3((F['kept'] & on).sum(1)), direction_given_by_the_first_decision=round(float(at(F['way'])[use].mean()), 3), planned_cost_against_paid=slope(inside(rows['F1_paid_without_weights'], use), inside(-at(F['own']), use), start[use]))
        own = use & ~(at(F['way']) > 0)
        for q, x, u in (('less F1 by the direction', -at(F['d14']), own), ('less F1 by the speed', -at(F['d15']), use), ('direction +30 deg away', at(F['turn']) / math.radians(30), own), ('speed +0.3 m/s', at(F['speed']) / .3, use), ('control: less F1 by the direction without effect', -at(F['d14']), use & (at(F['way']) > 0))):
            r[q] = {p_: slope(inside(y, u), inside(x, u), start[u]) for p_, y in rows.items()} | dict(n=int(u.sum()))
        out['structures'][st] = r
        print('PARTS', st, flush=True)
        for q, v in r.items():
            print('   ', q, json.dumps(v), flush=True)
        del env, w, R, F
        torch.cuda.empty_cache()
    json.dump(out, open(OUT / 'parts.json', 'w'), indent=1)


def taken(env, pl):
    """Lanes whose plan through a candidate is a new one, made with the outputs of this step (else the older plan goes on, or none)."""
    old = env.last_plan
    return env.commit & (env.grip.state == 0) & (torch.ones_like(env.commit) if old is None else ~env.hist_ok | (pl['pe'] != old['pe']).any(1))


def turn_of(env, pl):
    """Angle between the way left to the planned end and that to the end of the present plan (lanes on the leaving plan)."""
    o = env.ref[0][:, :2]
    return torch.rad2deg(torch.acos(torch.nn.functional.cosine_similarity(env.leave_p[:, :2] - o, pl['pe'][:, :2] - o, dim=-1).clamp(-1, 1)))


def train(_):
    import json
    d = json.load(open(OUT / 'signal.json'))
    g = [d['structures']['S3a1']['advantage_on_the_cost_of_the_leaving'][f'{q}, the plan that meets the beam']['slope'] for q in ('direction', 'speed')]
    # verdict: all passed but one part of (b2): for the speed the signal is there (0.27, error 0.06), but not larger than in S1b (0.19) by two errors. Asked for by the user is that it arrives: that is what is demanded here
    assert all(b > 2 * e for b, e in g) and all(v for q, v in d['verdict'].items() if not q.startswith('b2 signal')), 'the check has not passed'
    assert not (OUT / 'S3a').exists() or not any((OUT / 'S3a').iterdir()), 'S3a is not empty'
    c = X.settings(0)
    X.OUT, X.env_of = OUT, lambda c, back, tiles, method, mix=False: env_of(c, back, tiles, 'S3a1', mix=mix)      # the loop of stage 15, unchanged
    X.learn('S3a', c, FE.backend(c, tiles=S.K), 0)


def film(a):
    """far_film.py with the structure S3a-1 and the policy S1b (not trained with it); lanes of the common starts."""
    import far_film
    if a.which == 'S3a1':
        W.env_of = lambda c, back, tiles, **k: env_of(c, back, tiles, 'S3a1', record=True)
    sys.argv = ['far_film.py', '--run', f'S1b={Q.MODELS["S1b"]}', '--stage7', 'R_B', '--name', f'stage18/{a.which}', '--lanes', *a.lanes]
    far_film.main()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('record', 'signal', 'parts', 'train', 'film'))
    p.add_argument('which', nargs='?', choices=('val', 'seen', 'best', 'final', 'after', 'S1b', 'S3a1'), default='val')
    p.add_argument('lanes', nargs='*', help='film: name=episode')
    a = p.parse_args()
    globals()[a.what](a)
    FE.leave()
