"""Stage 19: length and owner of the leaving. No training of a policy (only tests whose networks are thrown away). Rewards, F1, limits, automatic closing as in stage 18. Plan, rules, results: knowledge/tasks/ee_stage19_plan.md.

  python far_nineteen.py old                    # signal of S3a again with the corrected calculation -> results/stage19/{signal_S3a,parts_S3a}.json
  python far_nineteen.py record                 # lengths: policy S3a, own leaving and that with the least cost -> ../ee_reachability/cache/motion_L_*.pt; then ../ee_reachability/stage19.py solve | judge
  python far_nineteen.py signal                 # one owner of the leaving: does it learn -> results/stage19/signal.json

Length: seconds of plan left at the real confirmation of the hold (not behind the candidate: 0.27 s of the section are used up by then). Longer plans go straight on with the leaving velocity behind the present section of 1 s:
that section stays as it is. `free`: until the TCP is 35 cm outside of the outline, at most 3 s."""
import argparse
import json
import math
import sys
import time
from dataclasses import replace

import torch

import far_d5 as D5
import far_eighteen as E
import far_eval as FE
import far_fifteen as X
import far_flow as W
import far_g as S
import far_leave as V
import far_seventeen as Q
import far_sixteen as Y
from far_config import HERE, run_info
from far_env import unit
from trajectory import CLOSING, HOLDING, OPEN, Planner, logmap, poly, quintic, rot2, wrap

DEV, CACHE, OUT = X.DEV, Q.CACHE, HERE / 'results/stage19'
NOW, USED = .73, .27                                                        # the present length after the hold; what is used up of the section until then
W.REWARD['S3c'] = W.REWARD['S1']


def held(cls, length=NOW, small=True):
    """The plan through the candidate and its leaving, whole: replaces far_env._through_candidate and far_eighteen.leaving. length: seconds after the hold | 'free'."""
    class Held(cls):
        most = 3. - NOW

        def leave(self, q, a):
            """Heading, speed and height of the leaving: here the outputs of the candidate (or of the way of the global decision), as until stage 18."""
            return q[:, 5], q[:, 6], V.height(self.cfg, a[:, 2])

        def more(self, sec):
            """Seconds straight on behind the section."""
            return V.until_free(self, sec, self.most) if length == 'free' else torch.full_like(sec['T2'], max(0., length - NOW))

        def _go_on(self, plan):
            """The candidate is passed: section, then straight on, as the two parts of the plan."""
            m = (plan['T1'] <= 1e-6) & (self.straight_s > 1e-3)
            if not bool(m.any()):
                return plan
            T, x = plan['T2'], self.straight_s
            p, v, _, _ = (y[:, 0] for y in Planner.sample(plan, (T - 1e-6)[:, None]))
            v = v * torch.tensor([1., 1., 0., 0.], device=self.device)      # level, without turning (as planned)
            c2 = torch.stack((plan['pe'], v, *([0 * v] * 4)), -1)
            new = dict(c1=plan['c2'], c2=c2, T1=T, T2=x, single=~m, pm=plan['pe'], pe=plan['pe'] + v * x[:, None])
            self.straight_s = torch.where(m, 0., self.straight_s)
            return {k: torch.where(m.view(-1, *([1] * (y.dim() - 1))), new[k], y) if k in new else y for k, y in plan.items()}

        def end(self):
            """Pose, velocity and time of the end of the present plan, seen from the state after the step."""
            L = self.last_plan
            T = L['T1'] + L['T2']
            p, v, _, _ = (y[:, 0] for y in Planner.sample(L, (T - 1e-5)[:, None]))
            return p + v * self.straight_s[:, None], v, (T + self.straight_s - self.cfg.dt).clamp_min(0)

        def _through_candidate(self, local, a, q):
            c, N, dt, z, st, old = self.cfg, self.N, self.cfg.dt, torch.zeros(self.N, device=self.device), self.grip.state, self.last_plan
            if not hasattr(self, 'straight_s'):
                self.straight_s, self.leave_on, self.seg_T, self.seg_p, self.seg_v, self.after = z, z.bool(), z, torch.zeros(N, 4, device=self.device), torch.zeros(N, 4, device=self.device), z
            was, cl, pick = self.commit.clone(), st == CLOSING, lambda m, x, y: torch.where(m.view(-1, *([1] * (x.dim() - 1))), x, y)
            straight0 = torch.where(self.hist_ok, self.straight_s, 0.)
            # ---- a new plan through the candidate
            zero4, yaw0 = torch.zeros(N, 4, device=self.device), self.ref[0][:, 3]
            yaw = yaw0 + wrap(q[:, 3] - yaw0)
            p1, v1 = torch.cat((q[:, :3], yaw[:, None]), -1), V.level(q[:, 4], yaw)
            head, speed, up = self.leave(q, a)
            self.cand = torch.cat((q[:, :5], head[:, None], speed[:, None]), -1)
            go_on = was & self.hist_ok & (st == OPEN) & (self.eta > 1e-3)
            cap = torch.where(go_on, self.eta + c.c_slack, c.c_time[1])
            T1q = torch.minimum(logmap(a[:, 8], c.c_time), cap)
            T1, r1, u1 = self.planner.stretch(tuple(self.ref), (p1, v1, zero4), T1q, cap)
            sec = V.section(self.planner, p1, v1, head, speed, up, z + c.c_exit_time)
            raw, used = torch.maximum(r1, sec['raw']), torch.maximum(u1, sec['used'])
            new = dict(c1=quintic(*self.ref, p1, v1, zero4, T1), c2=sec['c2'], T1=T1, T2=sec['T2'], single=torch.zeros_like(go_on), pm=p1, pe=sec['p2'], raw_ratio=raw.amax(-1), ratio=used.amax(-1), raw_orders=raw, orders=used,
                       corrected=(T1 > T1q + 1e-4) | (sec['T2'] > c.c_exit_time + 1e-4), correction=T1 - T1q + sec['T2'] - c.c_exit_time)
            use = (st == OPEN) & (a[:, 16] > 0) & (used.amax(-1) <= 1.001) & self.may()
            out = {k: pick(use, new[k], local[k]) for k in local}
            self.stretched = use & (sec['T2'] > c.c_exit_time + 1e-4)
            self.straight_s = torch.where(use, self.more(sec), straight0)
            run, stay = use, use & False
            self.gave, self.corrected_leave = z.long(), use & False
            if old is not None:
                left = old['T1'] + old['T2'] + straight0 >= 2 * dt - 1e-4
                sound = was & self.hist_ok & (old['ratio'] <= 1.001) & left
                stay = sound & (cl | (go_on & (a[:, 16] > 0) & ~use))
                on = sound & (st == HOLDING) & ~self.braked & self._still_held()
                self.gave = torch.where(was & self.hist_ok & (st == HOLDING) & ~on, torch.where(~left, 3, torch.where((old['ratio'] > 1.001) | self.braked, 2, 1)), 0)
                rest = Planner.rest_of(old, dt)
                eta = torch.where(stay, (rest['T1'] - dt).clamp_min(0), z)
                keep = stay | on
                self.straight_s = torch.where(keep, straight0, self.straight_s)
                rest = self._go_on(rest)
                split = ~rest['single'] & (rest['T1'] > 1e-6) & (self.straight_s <= 1e-3) & (rest['T2'] > 1e-3) & self.passed_candidate(keep, rest)
                if small and bool(on.any()):
                    rest = self._corrected(on, rest, split, a)
                self.leave_on = on
                for k in ('c1', 'c2', 'T1', 'T2', 'single', 'pe', 'pm', 'ratio'):
                    out[k] = pick(keep, rest[k], out[k])
                run = use | keep
            else:
                eta, on = z, use & False
                self.leave_on = on
            self.how = torch.where(use, 1, torch.where(stay & (st == OPEN), 2, torch.where((st == OPEN) & (a[:, 16] > 0), 3, 0)))      # 1 new plan taken, 2 refused: the older one goes on, 3 refused: none
            self.was_open, self.asked = st == OPEN, (st == OPEN) & (a[:, 16] > 0)
            self.refused, self.gave_up = self.asked & ~run, go_on & ~run
            left = out['T1'] + out['T2'] + self.straight_s - dt
            self.commit, self.eta = run, torch.where(on, left.clamp_min(0), torch.where(use, (T1 - dt).clamp_min(0), eta))
            self.straight_s = torch.where(run, self.straight_s, 0.)
            return out

        def may(self):
            return True

        def _still_held(self):
            op, d = E.G.opening(self.back.q.mean(-1)), self.scene['d']
            return (op - d > -self.cfg.open_tol) & (op - d < self.cfg.open_tol_hi) & ((self.back.p[:, :3] - self.ref[0][:, :3]).norm(dim=-1) < E.OFF)

        def passed_candidate(self, keep, rest):
            """Lanes whose plan is section + straight on (not candidate + section)."""
            return (rest['c2'][:, :, 2:].abs().amax((1, 2)) == 0) & keep

        def _corrected(self, on, rest, split, a):
            """The end of the part of the leaving that is under way may be moved a little (far_eighteen, same amounts), counted from where it was planned at the hold; the rest follows."""
            dt, z, cfg = self.cfg.dt, torch.zeros(self.N, device=self.device), self.cfg
            T = torch.where(split, rest['T1'], rest['T1'] + rest['T2'])     # until the end of the section, or of the straight part
            p, v, _, _ = (x[:, 0] for x in Planner.sample(rest, (T - 1e-5)[:, None]))
            fresh = on & (~self.leave_on | (T > self.seg_T - dt + .05))     # the hold, or the straight part begins
            self.seg_p, self.seg_v = torch.where(fresh[:, None], p, self.seg_p), torch.where(fresh[:, None], v, self.seg_v)
            self.seg_T = torch.where(fresh, T, self.seg_T - dt)
            yaw, x, T = self.ref[0][:, 3], a[:, :9].clamp(-1, 1), self.seg_T.clamp_min(.1)
            f = T.clamp(0, 1).square()[:, None]
            p1 = self.seg_p + f * torch.cat((E.PLACE * rot2(yaw, unit(x[:, :2])), E.HEIGHT * x[:, 2:3], E.TURN * x[:, 3:4]), -1)
            v1 = self.seg_v + f * torch.cat((E.SPEED * rot2(yaw, unit(x[:, 4:6])), E.LIFT * x[:, 6:7], 0 * x[:, 7:8]), -1)
            p1[:, 3] = yaw + wrap(p1[:, 3] - yaw)
            c = quintic(*self.ref, p1, v1, 0 * v1, T)
            r = self.planner.ratio(c, T)
            ok = on & (r.amax(-1) <= 1.) & (T > .3)
            self.corrected_leave = ok
            flat = v1 * torch.tensor([1., 1., 0., 0.], device=self.device)
            two = ok & split                                                # section corrected: the straight part begins at its new end. Its vertical speed has to be 0 there
            if bool(two.any()):
                v0 = torch.where(two[:, None], flat, v1)
                c = torch.where(two[:, None, None], quintic(*self.ref, p1, v0, 0 * v1, T), c)
            straight = torch.stack((p1, flat, *([0 * v1] * 4)), -1)
            w = lambda m, x, y: torch.where(m.view(-1, *([1] * (x.dim() - 1))), x, y)
            new = dict(c1=w(two, c, 0 * c), c2=w(two, straight, c), T1=torch.where(two, T, z), T2=torch.where(two, rest['T2'], T), single=~two, pm=p1, pe=w(two, p1 + flat * rest['T2'][:, None], p1), ratio=r.amax(-1))
            return {k: w(ok, new[k], y) if k in new else y for k, y in rest.items()}

        def step_plan(self, plan):
            first, ref, j = ~self.hist_ok, [x.clone() for x in self.ref], getattr(self, 'jerk_end', None)
            out = super().step_plan(plan)
            s0 = [x[:, 0] for x in Planner.sample(self.last_plan, torch.zeros(self.N, 1, device=self.device))]
            d = [x - y for x, y in zip(s0, ref)] + [s0[3] - j if j is not None else 0 * s0[3]]
            d[0] = torch.cat((d[0][:, :3], wrap(d[0][:, 3:])), -1)
            self.jump = torch.stack([w for x in d for w in (x[:, :3].norm(dim=-1), x[:, 3].abs())], 1) * ~first[:, None]
            self.jerk_end = Planner.sample(self.last_plan, torch.full((self.N, 1), self.cfg.dt, device=self.device))[3][:, 0]
            return out
    return Held


def best(cls):
    """Diagnosis: once, before the first plan through a candidate, the leaving with the least cost over its whole length (24 headings x 4 speeds; nearest to the choice of the policy within 0.1 points). Never a policy, a teacher or a target."""
    class Best(cls):
        def leave(self, q, a):
            head, speed, up = super().leave(q, a)
            N, dev = self.N, self.device
            if not hasattr(self, 'other'):
                self.other, self.least, self.own_cost = torch.zeros(N, 2, device=dev), torch.zeros(N, device=dev), torch.zeros(N, device=dev)
            new = ~(self.commit & self.hist_ok) & (self.grip.state == OPEN)
            if bool(new.any()):
                r = lambda x: x.repeat_interleave(96, 0)
                h = torch.cat((head[:, None], head[:, None] + torch.arange(1, 24, device=dev) * 2 * math.pi / 24), 1)[:, :, None].expand(N, 24, 4).reshape(-1)
                v = torch.stack((speed, *(torch.full((N,), x, device=dev) for x in (.3, .6, .9))), 1)[:, None].expand(N, 24, 4).reshape(-1)
                sec = V.section(self.planner, r(q[:, :4]), V.level(r(q[:, 4]), r(q[:, 3])), h, v, r(up), torch.full((N * 96,), self.cfg.c_exit_time, device=dev))
                c = torch.where(sec['used'].amax(-1) <= 1.001, V.cost(self, sec, self.more(sec)), 90.).view(N, 96)
                away = (V.level(v, h) - r(V.level(speed, head)))[:, :2].norm(dim=-1).view(N, 96)
                i, k = torch.where(c <= c.amin(1, True) + .1, away, 99.).argmin(1), torch.arange(N, device=dev)
                self.other = torch.where(new[:, None], torch.stack((wrap(h.view(N, 96)[k, i]), v.view(N, 96)[k, i]), -1), self.other)
                self.least, self.own_cost = torch.where(new, c.amin(1), self.least), torch.where(new, c[:, 0], self.own_cost)
            return self.other[:, 0], self.other[:, 1], up
    return Best


def look(cls):
    """Writes down what is planned (far_seventeen.ahead) with the straight part behind the section."""
    class Look(Q.ahead(cls, 2.)):
        def rest(self, longest):
            P, on = super().rest(longest)
            u, L = Q.GAP * torch.arange(1, P.shape[1] + 1, device=self.device), self.last_plan
            over = (self.cfg.dt + u[None] - (L['T1'] + L['T2'])[:, None]).clamp_min(0) * (self.straight_s > 0)[:, None]
            v = Planner.sample(L, (L['T1'] + L['T2'] - 1e-5)[:, None])[1][:, 0]
            return P + over[..., None] * v[:, None], on | ((u[None] <= (self.plan_end + self.straight_s)[:, None] + 1e-4) & (self.straight_s > 0)[:, None])
    return Look


def base_of(tiles):
    base = W.flowing(tiles)
    w, base.w_flow = W.REWARD['S1']
    base.stay = True
    return Y.timed(X.room(base, X.WEIGHT), True, True), w


def env_of(c, back, tiles, length=NOW, chosen=False, record=False, mix=False, watch=False):
    cls, w = base_of(tiles)
    cls = held(cls, length)
    if chosen:
        cls = best(cls)
    if watch:
        cls = look(cls)
    return cls(replace(c, **w, **(dict(mix=(.2, .2)) if mix else {})), DEV, back, record=record)


# ------------------------------------------------------------------ signal of S3a again
def old(_):
    keep = E.OUT
    E.OUT = OUT
    E.signal(None)
    (OUT / 'signal.json').rename(OUT / 'signal_S3a.json')
    E.OUT = keep


def old_parts(_):
    E.OUT = OUT
    E.parts(None)
    (OUT / 'parts.json').rename(OUT / 'parts_S3a.json')


# ------------------------------------------------------------------ lengths
LENGTHS = {'0.73': .73, '1.5': 1.5, '2.0': 2., 'free': 'free'}
RUNS = [(k, True) for k in LENGTHS] + [(k, False) for k in ('1.5', '2.0', 'free')]


def record(_):
    KEEP = ('p', 'v', 'pref', 'ir', 'state', 'obj', 'live', 'a', 'vref', 'aref', 'jref', 'q', 'held')
    c = D5.settings(1024, 1, S.SIZES_VAL)
    back = FE.backend(c)
    for name, chosen in RUNS:
        t0, to = time.time(), f'L_{name}{"_best" if chosen else ""}'
        assert not (CACHE / f'motion_{to}.pt').exists(), f'{to} exists: recordings are not overwritten'
        env = env_of(c, back, 1, LENGTHS[name], chosen, record=True, watch=True)
        fn, start, more = S.blocks(env, [(W.load(env, E.OUT / 'S3a/model.pt')['B'], 'mode')], {}), {}, []

        def spy(e, fn=fn, start=start):
            if not start:
                start.update({k: e.scene[k].clone().cpu() for k in ('centre', 'tyaw', 'half', 'top', 'thick', 'obj', 'region', 'edge_n', 'd', 'h', 'v_max')})
            return fn(e)
        step = env.step_plan

        def stepped(plan):
            r = step(plan)
            p, v, T = env.end()
            more.append({k: x.cpu().clone() for k, x in dict(jump=env.jump, leaving=env.leave_on, gave=env.gave, small=env.corrected_leave, how=env.how, end_p=p, end_v=v, end_T=T, stretched=env.stretched, **({q: getattr(env, q) for q in ('least', 'own_cost')} if chosen else {})).items()})
            return r
        env.step_plan = stepped
        env.gen.manual_seed(Q.SEED_CHECK), torch.manual_seed(0)
        env.trail = []
        with torch.inference_mode():
            K, rec = FE.rollout(env, spy, keep_frames=True, stop=W.STOP)
        T = {k: torch.stack([f[k].cpu() for _, F_, _ in rec for f in F_], 1) for k in KEEP}
        T['live'] &= ~torch.stack([d.cpu() for _, _, d in rec], 1).repeat_interleave(len(rec[0][1]), 1)
        steps = T['live'].sum(1)
        T = {k: v[:, :int(steps.max())].clone() for k, v in T.items()}
        A = {k: torch.stack([x[k] for x in env.trail], 1) for k in env.trail[0]} | {k: torch.stack([x[k] for x in more], 1) for k in more[0]}
        ref = torch.load(CACHE / 'motion_V_S3a1_S3a.pt', weights_only=False, map_location='cpu')
        assert torch.equal(ref['stats']['i_key'], K['i_key']), 'other starts'
        torch.save(dict(name=to, model='stage18/S3a', length=name, run=run_info(), tick=.01, motion=T, ticks=steps, scene=start, stats={k: v for k, v in K.items() if v.dim() <= 2}, ahead=A), CACHE / f'motion_{to}.pt')
        print('RECORDED', to, 'success', round(float((K['true_success'] > 0).float().mean()), 3), 'time', round(float(K['time'].mean()), 2), round(time.time() - t0), 's', flush=True)
        del rec, T, K, A, env
        torch.cuda.empty_cache()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('old', 'old_parts', 'record', 'signal'))
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    globals()[a.what](a)
    FE.leave()
