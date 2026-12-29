"""Stage 17: S2 = S1b of stage 16 plus a look ahead: the cost of F1 along the plan that the policy has just made is told at once, as a potential. Weights, F1, limits, networks, updates as in S1b. Begins with R3, 8 M, seed 0.

  C_pred(s) = sum over the rest of the plan, at most H seconds, of c dt  (c: the same cost, the same points in time as the executed cost: every 0.05 s)
  phi(s) = - 10 C_pred(s);   added reward  gamma phi(s') - phi(s);  phi = 0 at the start (no plan yet) and after every end (success, failure, time over). Discounted sum 0 in every episode: the cost of F1 is not charged twice.
  s contains the plan: the observation has five points of it, the time to the candidate and the candidate itself. After a rollout is cut the critic goes on, nothing is closed there.
Only what the policy has planned is counted, nothing is made up for the time behind it: no cost is assumed where the plan ends. Straight continuation behind the last via state (a filler that is never executed) is no plan.

  python far_seventeen.py record val            # R3, S1b on 1,024 validation starts: motions and all plans (physics, no learning)
  python far_seventeen.py record seen           # S1, S1b on the common 2,048 starts, for lane 312
  python far_seventeen.py signal                # R3 with the noise of the training: sum 0, what the added reward tells, load
  python ../ee_reachability/ahead.py solve | judge      # whole-body labels; verdict -> results/stage17/before.json
  python far_seventeen.py train                 # only if the check passed -> results/stage17/S2

RULE of the check, fixed before its figures were seen (2026-12-29). Moment: the first plan of the episode that runs through a grasp candidate (no hindsight). Event: contact of the whole body with the table after the hold, in the continuous whole-body motion
(C2). R3 and S1b together, episodes with a hold, 512 validation starts. H (0.5, 1, 1.5, 2 s) and the threshold are chosen on even starts (largest AUC; of those within 0.01 the shortest; threshold: largest F-measure), judged on odd ones:
 (1) there is a prediction   in 80 % of the episodes this plan is made 0.5 s before the hold or earlier and reaches 0.5 s beyond the real hold or further
 (2) it is what happens      TCP 0.5 s after the hold, plan against motion: median at most 10 cm; rank correlation of C_pred with the cost really paid over the same H at least 0.7
 (3) it tells the contacts   AUC at least 0.80, and above that of the cost at the present pose (bootstrap over starts, 95 %)
 (4) usable                  recall at least 0.6 with precision at least 0.5
 (5) lane 312                S1b above the threshold at that moment, and above S1 (common starts, seen before; example, not chosen by us)
 (6) reward                  discounted sum in every ended episode below 0.001; from the step of that plan on (weight (gamma lambda)^k, inside the starts) S2 punishes the cost after the hold more than S1b does, by more than two standard errors;
                             a faster hold is still rewarded from the beam on
 (7) load                    at most 10 % of the time of a training step
Failed (1) - (4): the plans do not carry the leaving; no training, stage S3."""
import argparse
import json
import sys
import time

import torch

import far_d5 as D5
import far_eval as FE
import far_fifteen as X
import far_flow as W
import far_g as S
import far_sixteen as Y
from far_config import HERE, run_info
from trajectory import Planner, quintic, rot2

DEV, OUT, CACHE = X.DEV, HERE / 'results/stage17', HERE.parent / 'ee_reachability/cache'
W.REWARD['S2'] = W.REWARD['S1']
HORIZONS, GAP = (.5, 1., 1.5, 2.), .05
SEED_CHECK = S.SEED_VAL + 2                                                 # validation starts not used before
MODELS = dict(R3=X.START, S1=HERE / 'results/stage15/S1/model.pt', S1b=HERE / 'results/stage16/S1b/model.pt')


def ahead(cls, horizon_):
    class Ahead(cls):
        horizon, trail = horizon_, None                        # trail: a list, everything predicted is written into it (diagnosis)

        def reset(self, m):
            super().reset(m)
            z = torch.zeros(self.N, device=self.device)
            self.phi, self.plan_end = (torch.where(m, 0., getattr(self, k, z)) for k in ('phi', 'plan_end'))

        def lack(self, P):
            """Cost of F1 per second at poses P [N, K, 4], as in far_fifteen."""
            N, K = P.shape[:2]
            s, r = self.scene, lambda x: x.repeat_interleave(K, 0)
            if self.f1 is None:
                self.ask(P[:, 0])
            q = P.reshape(N * K, 4)
            f = self.f1(rot2(-r(s['tyaw']), q[:, :2] - r(s['centre'])), q[:, 3] - r(s['tyaw']), q[:, 2], r(2 * s['half']), r(s['top']))
            return ((X.TAU - f) / X.TAU).clamp_min(0).square().view(N, K)

        def rest(self, longest):
            """After a step: poses of the rest of the executed plan every 0.05 s [N, K, 4], and which of them are planned."""
            u = GAP * torch.arange(1, round(longest / GAP) + 1, device=self.device)
            P = Planner.sample(self.last_plan, (self.cfg.dt + u)[None].expand(self.N, len(u)))[0]
            return P, u[None] <= self.plan_end[:, None] + 1e-4

        def _through_candidate(self, local, a, q):
            if self.trail is not None:                                      # the leaving section that belongs to the candidate, taken or not (diagnosis, never a reward)
                z, yaw = torch.zeros(self.N, device=self.device), q[:, 3]
                vec = lambda s, h: torch.stack((s * torch.cos(h), s * torch.sin(h), z, z), -1)
                p1, v1, v2, T = torch.cat((q[:, :3], yaw[:, None]), -1), vec(q[:, 4], yaw), vec(q[:, 6], q[:, 5]), z + self.cfg.c_exit_time
                p2 = p1 + (v1 + v2) / 2 * T[:, None] + torch.stack((z, z, self.cfg.c_lift * (a[:, 2].clamp(-1, 1) + 1) / 2, z), -1)
                self.cand_leave = dict(c2=quintic(p1, v1, 0 * v1, p2, v2, 0 * v1, T))
            return super()._through_candidate(local, a, q)

        def step_plan(self, plan):
            filler = self.via_used & ~self.via_lost & (self.via_i + 1 >= self.via_n) if hasattr(self, 'via_lost') else self.via_on & False
            second = self.via_used & (self.via_i + 1 < self.via_n) if hasattr(self, 'via_used') else self.via_on & False
            t2, end0, a = self.via_T[:, 1].clone(), self.plan_end.clone(), self.phi
            r, te, tr, info = super().step_plan(plan)
            L, dt = self.last_plan, self.cfg.dt
            tail = torch.where(filler & ~L['single'], 0., torch.where(second & ~L['single'], torch.minimum(L['T2'], t2), L['T2']))
            self.plan_end = torch.where(self.kept, end0 - dt, L['T1'] + tail - dt).clamp_min(0)
            if self.trail is not None:
                P, on = self.rest(HORIZONS[-1])
                c = self.lack(P)
                q = dict(c=c, on=on, P=P[:, 1::2], now=self.lack(self.ref[0][:, None])[:, 0], commit=self.commit.clone(), state=self.grip.state.clone(), t=self.t.clone(), te=te.clone())
                if hasattr(self, 'cand_leave'):
                    from trajectory import poly
                    u = GAP * torch.arange(1, 21, device=self.device)
                    q['leave'] = (self.lack(poly(self.cand_leave['c2'], u[None].expand(self.N, 20))[0]) * GAP).sum(1)
                self.trail.append({k: x.cpu() for k, x in q.items()})
            P, on = self.rest(self.horizon)
            new = -self.w_reach * (self.lack(P) * on).sum(1) * GAP
            self.phi = torch.where(te, 0., new)
            x = (self.cfg.gamma * self.phi - a)
            info['parts']['ahead'] = x
            return r + x, te, tr, info
    return Ahead


def env_of(c, back, tiles, method='S2', record=False, mix=False, horizon=None):
    from dataclasses import replace
    base = W.flowing(tiles)
    w, base.w_flow = W.REWARD['S1']
    base.stay = True
    h = horizon or json.load(open(OUT / 'before.json'))['horizon_s']
    return ahead(Y.timed(X.room(base, X.WEIGHT), True, True), h)(replace(c, **w, **(dict(mix=(.2, .2)) if mix else {})), DEV, back, record=record)


# ------------------------------------------------------------------ recording
def record(a):
    from pathlib import Path
    KEEP = ('p', 'v', 'pref', 'ir', 'state', 'obj', 'live', 'a', 'vref', 'aref', 'jref', 'q', 'held')
    val = a.which == 'val'
    n, seed, names, sizes = (1024, SEED_CHECK, ('R3', 'S1b'), S.SIZES_VAL) if val else (2048, FE.SEED, ('S1', 'S1b'), 0)
    c = D5.settings(n, 1, sizes)
    back = FE.backend(c)
    for name in names:
        t0 = time.time()
        env = env_of(c, back, 1, record=True, horizon=2.)
        fn, start = S.blocks(env, [(W.load(env, MODELS[name])['B'], 'mode')], {}), {}

        def spy(e, fn=fn, start=start):
            if not start:
                start.update({k: e.scene[k].clone().cpu() for k in ('centre', 'tyaw', 'half', 'top', 'thick', 'obj', 'region', 'edge_n', 'd', 'h', 'v_max')})
            return fn(e)
        env.gen.manual_seed(seed), torch.manual_seed(0)
        env.trail = []
        with torch.inference_mode():
            K, rec = FE.rollout(env, spy, keep_frames=True, stop=W.STOP)
        T = {k: torch.stack([f[k].cpu() for _, F_, _ in rec for f in F_], 1) for k in KEEP}
        T['live'] &= ~torch.stack([d.cpu() for _, _, d in rec], 1).repeat_interleave(len(rec[0][1]), 1)
        steps = T['live'].sum(1)
        T = {k: v[:, :int(steps.max())].clone() for k, v in T.items()}
        K = {k: v for k, v in K.items() if v.dim() <= 2}
        A = {k: torch.stack([x[k] for x in env.trail], 1) for k in env.trail[0]}
        to = f'{"V" if val else "E"}_{name}'
        torch.save(dict(name=to, model=str(MODELS[name]), run=run_info(), tick=.01, motion=T, ticks=steps, scene=start, stats=K, ahead=A, seed=seed), CACHE / f'motion_{to}.pt')
        said = ''
        if not val:
            old = torch.load(CACHE / f'motion_{name}.pt', weights_only=False, map_location='cpu')
            m, L = T['live'][312], min(T['p'].shape[1], old['motion']['p'].shape[1])
            same = torch.equal(old['stats']['i_key'], K['i_key'])
            d = ((T['p'][:, :L, :3] - old['motion']['p'][:, :L, :3]).norm(dim=-1) * T['live'][:, :L] * old['motion']['live'][:, :L]).amax(1)
            said = f'starts as before {same}, lanes within 1 mm of the saved motion {float((d < .001).float().mean()):.4f}, lane 312: {1000 * float(d[312]):.2f} mm'
        print('RECORDED', to, 'success', round(float((K['true_success'] > 0).float().mean()), 3), 'v_hold', round(float(K['v_at_hold'].mean()), 3), said, round(time.time() - t0), 's', flush=True)
        del rec, T, K, A, env
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ the added reward, before the training
def signal(_, n=1024):
    """R3 with the noise of the training, validation starts x 8. All horizons from the same episodes."""
    import far_speed as V
    c = D5.settings(n, S.K, S.SIZES_VAL)
    env = env_of(c, FE.backend(c, tiles=S.K), S.K, record=True, horizon=2.)
    w = W.load(env, X.START)['B']
    A, R, B, step, T0 = w['actor'], [], [], env.step_plan, [0., 0.]

    def spy(plan):
        torch.cuda.synchronize()
        t0 = time.time()
        r, te, tr, info = step(plan)
        torch.cuda.synchronize()
        t1 = time.time()
        P, on = env.rest(2.)
        z = (env.lack(P) * on).cumsum(1)[:, [round(h / GAP) - 1 for h in HORIZONS]] * GAP * ~te[:, None]
        float(z.sum())
        T0[0], T0[1] = T0[0] + t1 - t0, T0[1] + time.time() - t1
        R.append({k: v.cpu() for k, v in info['parts'].items()} | dict(whole=r.cpu(), commit=env.commit.cpu().clone(), held=env.was_held.cpu().clone()))
        B.append(z.cpu())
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
        return e.make_plan(a)
    env.step_plan = spy
    env.gen.manual_seed(SEED_CHECK), torch.manual_seed(2)
    with torch.inference_mode():
        k = {q: v.float() for q, v in FE.rollout(env, fn, stop=W.STOP).items() if v.dim() == 1}
    T, t, g, l = len(R), torch.arange(len(R))[None], env.cfg.gamma, env.cfg.lam
    R, B = {q: torch.stack([x[q] for x in R], 1) for q in R[0]}, torch.stack(B, 1)                                      # [N, T], [N, T, H]
    steps = torch.where(k['steps'] > 0, k['steps'], torch.full_like(k['steps'], T)).long()
    on = (t < steps[:, None]).float()
    base = (R['whole'] - R['ahead']) * on
    phi = -X.WEIGHT * B * on[..., None]
    add = g * phi - torch.cat((0 * phi[:, :1], phi[:, :-1]), 1) * on[..., None]
    ended, ok = k['reason'] > 0, (k['true_success'] > 0) & (k['reason'] == 1) & (k['t_hold'] > 0)
    first = torch.where((R['commit'] * on > 0).any(1), (R['commit'] * on).argmax(1), T)
    beam, hold = ((k['t_ir'] * 100).round().long() - 1) // 10, ((k['t_hold'] * 100).round().long() - 1) // 10
    after = -(R['reach'] * on * (t > hold[:, None])).sum(1)                 # points of F1 paid after the hold
    by = lambda x: x.view(S.K, n).T
    use = by(ok & (first <= beam))
    out = dict(run=run_info(), episodes=env.N, success=round(float((k['true_success'] > 0).float().mean()), 4), ended_within_18_s=int(ended.sum()), used=int(use.sum()), cost_after_hold_points=[round(float(after[ok].mean()), 2), round(float(after[ok].std()), 2)],
               env_and_check=dict(largest_difference_of_the_env=float(((R['ahead'] * on) - add[..., -1]).abs().max())), load=dict(step_s=round(T0[0] / T, 4), prediction_2_s_ms=round(1000 * T0[1] / T, 2), training_step_s=round(735 / (7864320 / 8192), 4)), horizons={})
    out['load']['share_of_a_training_step'] = round(T0[1] / T / out['load']['training_step_s'], 4)
    for i, h in enumerate(HORIZONS):
        x = add[..., i]
        r = dict(largest_sum=float((x * g ** t).sum(1).abs()[ended].max()), spread_of_one_reward=round(float(x[on > 0].std()), 3), spread_without=round(float(base[on > 0].std()), 3))
        for name, k0, of in (('cost after the hold, from the first plan through a candidate', first, by(after)), ('speed at the hold +0.1 m/s, from the beam', beam, by(k['v_at_hold']) * 10), ('speed at the hold +0.1 m/s, from the first plan through a candidate', first, by(k['v_at_hold']) * 10)):
            q = torch.where(t >= k0[:, None], (g * l) ** (t - k0[:, None]).clamp_min(0), 0.)
            a, b = by((base * q).sum(1)), by((x * q).sum(1))
            r[name] = dict(S1b=[round(v, 4) for v in V.slope(a, of, use)], S2=[round(v, 4) for v in V.slope(a + b, of, use)], S2_minus_S1b=[round(v, 4) for v in V.slope(b, of, use)])
        out['horizons'][h] = r
        print('SIGNAL', h, json.dumps(r, indent=1), flush=True)
    print(out['load'], out['env_and_check'], flush=True)
    json.dump(out, open(OUT / 'signal.json', 'w'), indent=1)


def train(_):
    assert json.load(open(OUT / 'before.json'))['passed'], 'the check has not passed'
    assert not (OUT / 'S2').exists() or not any((OUT / 'S2').iterdir()), 'S2 is not empty'
    c = X.settings(0)
    X.OUT, X.env_of = OUT, env_of                                           # the loop of stage 15, unchanged
    X.learn('S2', c, FE.backend(c, tiles=S.K), 0)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('record', 'signal', 'train'))
    p.add_argument('which', nargs='?', choices=('val', 'seen'), default='val')
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    globals()[a.what](a)
    FE.leave()
