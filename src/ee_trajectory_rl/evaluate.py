"""Evaluation, non-learned baselines, reward check, videos and time-series plots.

  python evaluate.py --runs results/E3_C ... --out results/compare      # policies and N0/N1 on fixed seeds
  python evaluate.py --reward-check --out results/reward_check           # reward terms of scripted motions
  python evaluate.py --video results/E3_C --out results/E3_C/videos      # successes and failures
  python evaluate.py --zip --out results/colab                           # code, settings, notebook as one ZIP
Baselines (no learning, same environment, limits and episode rules; they use the true goal = Oracle goal, but
no table information):
  N0 minimum-jerk quintic from the start state to the goal (terminal velocity of the goal mode, zero
     acceleration), duration = the shortest of a grid that keeps 98 % of the limits at 150 samples (none: the
     least violating); executed open loop. Violations that remain are counted, not corrected.
  N1 the same, re-planned every policy period from the current state (online).
"""
import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trajectory as traj  # noqa: E402
from config import Config  # noqa: E402
from env import REASONS, VEL_MODES, Env, traj_wrap  # noqa: E402


# ------------------------------------------------------------------ minimum jerk
from trajectory import min_feasible_T, poly_eval, quintic_free  # noqa: E402


def goal_state(env):
    return env.goal_state()


def jerk_cost_shifted(cfg, c, tau, T, t_end):
    """Integral over [0, t_end] of the normalised jerk^2 of the quintic c evaluated at tau + t (zero after T)."""
    w = torch.tensor([1 / cfg.j_lin_ref ** 2] * 3 + [1 / cfg.j_yaw_ref ** 2], device=c.device)
    al, be, ga = 6 * c[..., 3], 24 * c[..., 4], 60 * c[..., 5]
    tau_ = tau[:, None]
    al, be = al + be * tau_ + ga * tau_ ** 2, be + 2 * ga * tau_
    L = (torch.minimum(t_end, T - tau).clamp_min(0))[:, None]
    I = al * al * L + al * be * L ** 2 + (be * be + 2 * al * ga) * L ** 3 / 3 + be * ga * L ** 4 / 2 + ga * ga * L ** 5 / 5
    return (I * w).sum(-1)


class MinJerk:
    """N0 (online=False) and N1 (online=True); plan(env) -> plan dict for env.execute."""

    def __init__(self, online, target=None, slow=1.0):
        self.online, self.target, self.slow = online, target, slow
        self.c = self.T = self.t0 = None

    def plan(self, env):
        cfg, K = env.cfg, env.K
        now = env.steps.float() * cfg.replan
        pT, vT, aT = self.target(env) if self.target else goal_state(env)
        fresh = env.steps == 0 if self.c is not None else torch.ones_like(env.steps, dtype=torch.bool)
        if self.online:
            fresh = torch.ones_like(fresh)
        if fresh.any():
            T = min_feasible_T(cfg, env.p, env.v, env.a, pT, vT, aT) * self.slow
            c = quintic_free(env.p, env.v, env.a, pT, vT, aT, T)
            if self.c is None:
                self.c, self.T, self.t0 = c, T, now.clone()
            else:
                self.c = torch.where(fresh[:, None, None], c, self.c)
                self.T = torch.where(fresh, T, self.T)
                self.t0 = torch.where(fresh, now, self.t0)
        tau = now - self.t0
        t = tau[:, None] + torch.arange(1, K + 1, device=env.device)[None] * cfg.sample_dt
        tc = torch.minimum(t, self.T[:, None])
        P, V, A, J = poly_eval(self.c, tc)
        after = (t > self.T[:, None])[..., None]
        PT, VT, _, _ = poly_eval(self.c, self.T[:, None])
        P = torch.where(after, PT + VT * (t - self.T[:, None])[..., None], P)
        V = torch.where(after, VT.expand_as(V), V)
        A, J = torch.where(after, 0., A), torch.where(after, 0., J)
        lim = traj.limit_table(cfg)
        viol = torch.zeros(env.N, dtype=torch.bool, device=env.device)
        for x, o in ((V, 1), (A, 2), (J, 3)):
            viol |= (traj.group_norms(x) > torch.tensor(lim[o], device=env.device) * (1 + 1e-4)).any(-1).any(-1)
        c, T0 = self.c, self.T
        return dict(p=P, v=V, a=A, j=J, lam=torch.ones(env.N, device=env.device), fallback=torch.zeros_like(viol),
                    raw_violation=viol, violation=viol, jerk_cost=lambda te: jerk_cost_shifted(cfg, c, tau, T0, te))


# ------------------------------------------------------------------ evaluation
def policy_actor(model):
    return lambda env, obs: env.step(model.act(obs, deterministic=True)[0])


def baseline_actor(b):
    return lambda env, obs: env.execute(b.plan(env))


EPISODE_ATTRS = ('pass_mode', 'depart_mode', 'edge_start', 'vel_mode', 'start_ok', 'has_table')


@torch.no_grad()
def evaluate(cfg, actor, device, episodes, seed, **override):
    """actor(env, obs) -> env step result. One episode per lane; returns summary and per-episode values."""
    ecfg = replace(cfg, num_envs=episodes, rehearsal=0.0, **override).check()
    env = Env(ecfg, device, seed=seed, record=True)
    obs = env.observe()
    done = torch.zeros(episodes, dtype=torch.bool, device=device)
    rec = {}
    names = env.metric_names
    attrs = {k: getattr(env, k).clone() for k in EPISODE_ATTRS}
    for _ in range(ecfg.max_steps + 1):
        goal, gvel, pm = env.goal.clone(), env.goal_vel.clone(), env.pass_mode.clone()
        obs, _, term, trunc, info = actor(env, obs)
        new = (term | trunc) & ~done
        if new.any():
            m = info['metrics']
            g = lambda n: m[:, names.index(n)]
            rp = g('replans').clamp_min(1)
            smp = g('samples').clamp_min(1)
            pn = g('pred_n').clamp_min(1)
            row = dict(reason=info['reason'], time=info['steps'].float() * ecfg.replan,
                       pos_error=(info['p'][:, :3] - goal[:, :3]).norm(dim=-1),
                       yaw_error=traj_wrap(info['p'][:, 3] - goal[:, 3]).abs(),
                       terminal_speed_error=torch.where(pm, g('pass_speed_error'), info['v'][:, :3].norm(dim=-1)),
                       pass_dir_error=g('pass_dir_error'), passed=g('passed'),
                       path=g('path'), max_tcp_depth=g('max_tcp_depth'), max_depth=g('max_depth'),
                       max_excess=g('max_excess'), excess_time=g('excess_time'), excess_integral=g('excess_integral'),
                       exceeded=(g('max_excess') > 0).float(), depart_max_excess=g('depart_max_excess'),
                       jerk_sq_integral=g('jerk_sq'),
                       jerk_rms_lin=(g('jerk_sum_lin') / smp).sqrt(), jerk_max_lin=g('jerk_max_lin'),
                       jerk_rms_yaw=(g('jerk_sum_yaw') / smp).sqrt(), jerk_max_yaw=g('jerk_max_yaw'),
                       v_max=g('v_max'), a_max=g('a_max'), curvature_mean=g('curv_sum') / g('curv_n').clamp_min(1),
                       curvature_max=g('curv_max'), curvature_change=g('curv_change') / g('curv_n').clamp_min(1),
                       overlap_pos=g('overlap_pos') / rp, overlap_yaw=g('overlap_yaw') / rp,
                       overlap_vel=g('overlap_vel') / rp, overlap_acc=g('overlap_acc') / rp,
                       jerk_jump=g('jerk_jump') / rp, lam_mean=g('lam_sum') / rp, correction_rate=g('corrected') / rp,
                       fallback_rate=g('fallback') / rp, raw_violation_rate=g('raw_violation') / rp,
                       violation_rate=g('violation') / rp, pred_max_excess=g('pred_max_excess'),
                       pred_interference=g('pred_interference'), pred_jerk=g('pred_jerk') / pn,
                       pred_progress=g('pred_progress') / pn)
            for k, x in row.items():
                rec.setdefault(k, torch.zeros(episodes, dtype=x.dtype, device=device))
                rec[k] = torch.where(new, x, rec[k])
            done |= new
        if done.all():
            break
    reason = rec.pop('reason')
    ok = reason == 1
    s = {f'{r}_rate': float((reason == i).float().mean()) for i, r in enumerate(REASONS) if i}
    for k, x in rec.items():
        s[k] = float(x.mean())
        s[k + '_success'] = float(x[ok].mean()) if ok.any() else math.nan
    s['excess_episode_rate'] = s.pop('exceeded')
    s.pop('exceeded_success', None)
    s['pred_interference_rate'] = s.pop('pred_interference')
    pm = attrs['pass_mode']
    s['terminal_speed_error_pass'] = float(rec['terminal_speed_error'][pm].mean()) if pm.any() else math.nan
    s['start_ok_rate'] = float(attrs['start_ok'].float().mean())
    s['episodes'] = episodes
    # breakdown by the initial-velocity mode (S1) and by the goal mode
    by = {}
    vm = attrs['vel_mode']
    for i, name in enumerate(VEL_MODES):
        sel = vm == i
        if sel.any():
            by[f'vel_{name}'] = dict(n=int(sel.sum()), success=float(ok[sel].float().mean()),
                                     excess=float((rec['max_excess'][sel] > 0).float().mean()),
                                     collision=float((reason[sel] == 2).float().mean()))
    for name, sel in (('stop', ~pm), ('pass', pm)):
        if sel.any():
            by[f'goal_{name}'] = dict(n=int(sel.sum()), success=float(ok[sel].float().mean()),
                                      excess=float((rec['max_excess'][sel] > 0).float().mean()),
                                      collision=float((reason[sel] == 2).float().mean()))
    s['by'] = by
    per = {k: x.tolist() for k, x in rec.items()}
    per['outcome'] = [REASONS[i] for i in reason.tolist()]
    per.update({k: v.tolist() for k, v in attrs.items()})
    return dict(summary=s, episodes=per)


def load_policy(run, device, ckpt='model.pt'):
    from ppo import ActorCritic
    cfg = Config.load(Path(run) / 'config.json')
    env = Env(replace(cfg, num_envs=2), device)
    model = ActorCritic(env.obs_dim, cfg.action_dim, cfg.hidden, cfg.init_log_std).to(device)
    model.load_state_dict(torch.load(Path(run) / ckpt, map_location=device)['model'])
    model.eval()
    return cfg, model


# ------------------------------------------------------------------ reward check
TERMS = ('progress', 'goal', 'penetration', 'jerk', 'time', 'failure')


def scripted_motions():
    """name -> (scene overrides, planner). Stop scenes: stage 3a, static start, stop goals; pass scenes: pass goals."""
    stop = dict(stage='3a', init_vel=False, init_acc=False, pass_share=0.0)
    pas = dict(stage='3a', init_vel=False, init_acc=False, pass_share=1.0)
    approach = lambda env: torch.cat((torch.cos(env.goal[:, 3:4]), torch.sin(env.goal[:, 3:4]), torch.zeros_like(env.goal[:, :2])), -1)
    side = lambda env: torch.cat((-torch.sin(env.goal[:, 3:4]), torch.cos(env.goal[:, 3:4]), torch.zeros_like(env.goal[:, :2])), -1)
    gs = goal_state
    return {
        'smooth approach (N1)': (stop, MinJerk(online=True)),
        'slow smooth approach (N1, 2x duration)': (stop, MinJerk(online=True, slow=2.0)),
        'fast jerky approach (high-gain tracking at the limits)': (stop, Aggressive()),
        'sharp turn (side point 0.3 m, switch at 1.5 s)': (stop, MinJerk(True, lambda e: (gs(e)[0] + 0.3 * side(e) * (e.steps < 15).float()[:, None],) + gs(e)[1:])),
        'slow zigzag (0.15 m/s, +-0.15 m sine, 4 s period)': (stop, SlowZigzag(side)),
        'excessive penetration (goal +0.15 m deeper)': (stop, MinJerk(True, lambda e: (gs(e)[0] + 0.15 * approach(e),) + gs(e)[1:])),
        'staying still': (stop, Still()),
        'through the table top (goal 0.1 m below the top)': (stop, MinJerk(True, lambda e: (torch.cat((gs(e)[0][:, :2], (e.t_height - 0.1)[:, None], gs(e)[0][:, 3:]), -1),) + gs(e)[1:])),
        'smooth pass-through (N1 with the goal velocity)': (pas, MinJerk(online=True)),
        'stopping at a pass-through goal': (pas, MinJerk(True, lambda e: (gs(e)[0], torch.zeros_like(gs(e)[1]), gs(e)[2]))),
        'stopping 0.14 m before a pass goal': (pas, MinJerk(True, lambda e: (gs(e)[0] - 0.14 * _vdir(e), torch.zeros_like(gs(e)[1]), gs(e)[2]))),
        'passing 0.1 m beside a pass goal': (pas, MinJerk(True, lambda e: (gs(e)[0] + 0.1 * _vside(e),) + gs(e)[1:])),
        'position only, yaw kept': (stop, MinJerk(True, lambda e: (torch.cat((gs(e)[0][:, :3], e.p[:, 3:]), -1),) + gs(e)[1:])),
        'extra full turn of yaw': (stop, MinJerk(True, _extra_turn)),
    }


def _vdir(e):
    """Unit goal-velocity direction as a 4-vector (zero yaw part)."""
    d = e.goal_vel / e.goal_vel.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return torch.cat((d, torch.zeros_like(d[:, :1])), -1)


def _vside(e):
    """Horizontal unit vector perpendicular to the goal velocity (4-vector)."""
    d = _vdir(e)
    s = torch.stack((-d[:, 1], d[:, 0], torch.zeros_like(d[:, 0]), torch.zeros_like(d[:, 0])), -1)
    return s / s.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def _extra_turn(e):
    """Goal pose with the yaw target one full turn beyond the goal (fixed at the first call of an episode)."""
    p, v, a = goal_state(e)
    if getattr(e, '_turn_target', None) is None or e.steps.max() == 0:
        e._turn_target = p[:, 3] + 2 * math.pi * torch.sign(torch.remainder(p[:, 3] - e.p[:, 3] + math.pi, 2 * math.pi) - math.pi + 1e-9)
    return torch.cat((p[:, :3], e._turn_target[:, None]), -1), v, a


@torch.no_grad()
def reward_terms(device, episodes=256, seed=123, **override):
    """Per scripted motion: unweighted reward terms per episode, summed plainly and discounted with the PPO gamma,
    and the outcome. Totals for any weights are linear in these (no new rollouts per weight)."""
    out = {}
    for name, (scene, b) in scripted_motions().items():
        cfg = Config(method='B', num_envs=episodes, rehearsal=0.0, **{**scene, **override})
        env = Env(cfg, device, seed=seed, record=True)
        base = dict(progress=cfg.w_progress, goal=cfg.w_goal, penetration=cfg.w_in, jerk=cfg.w_jerk, time=cfg.w_time,
                    failure=cfg.w_failure)
        und = {k: torch.zeros(episodes, device=device) for k in TERMS}
        dis = {k: torch.zeros(episodes, device=device) for k in TERMS}
        done = torch.zeros(episodes, dtype=torch.bool, device=device)
        reason = torch.zeros(episodes, dtype=torch.long, device=device)
        jmax = torch.zeros(episodes, device=device)
        for t in range(cfg.max_steps + 1):
            pl = b.plan(env)
            _, r, term, trunc, info = env.execute(pl)
            live = (~done).float()
            jmax = torch.where(done, jmax, torch.maximum(jmax, pl['j'][:, :env.M, :3].norm(dim=-1).amax(-1)))
            for k in TERMS:
                x = info['parts'][k] / base[k] * live                 # unweighted, signed as in the reward
                und[k] += x
                dis[k] += x * cfg.gamma ** t
            new = (term | trunc) & ~done
            reason = torch.where(new, info['reason'], reason)
            done |= new
            if done.all():
                break
        out[name] = dict(und=und, dis=dis, reason=reason, jmax=jmax, base=base)
    return out


def weight_table(terms, w_jerk_list=(0.1, 0.3, 1.0, 3.0, 10.0), w_time_list=(0.1, 0.3, 1.0, 3.0)):
    """Mean totals per motion for every (w_jerk, w_time); success motions compared on the episodes where all of
    them succeed (same scenes), failure motions on all episodes. Checks: still lowest of the stop motions that
    do not fail, smooth >= sharp turn, zigzag, fast jerky and slow smooth, smooth pass > stopping at a pass goal."""
    names = list(terms)
    succ_names = [n for n in names if n.startswith(('smooth approach', 'slow smooth', 'fast jerky', 'sharp', 'slow zigzag'))]
    common = torch.stack([terms[n]['reason'] == 1 for n in succ_names]).all(0)
    pcommon = (terms['smooth pass-through (N1 with the goal velocity)']['reason'] == 1)
    rows = []
    for wj in w_jerk_list:
        for wt in w_time_list:
            row = dict(w_jerk=wj, w_time=wt)
            for kind in ('und', 'dis'):
                tot = {}
                for n in names:
                    t = terms[n]
                    w = dict(t['base'], jerk=wj, time=wt)
                    x = sum(w[k] * t[kind][k] for k in TERMS)
                    sel = common if n in succ_names else (pcommon if 'pass' in n else torch.ones_like(common))
                    tot[n] = float(x[sel].mean()) if sel.any() else math.nan
                smooth = tot['smooth approach (N1)']
                checks = {
                    'still_below_all_successes': tot['staying still'] < min(tot[n] for n in succ_names),
                    'smooth_ge_sharp': smooth >= tot['sharp turn (side point 0.3 m, switch at 1.5 s)'],
                    'smooth_ge_zigzag': smooth >= tot['slow zigzag (0.15 m/s, +-0.15 m sine, 4 s period)'],
                    'smooth_ge_fast_jerky': smooth >= tot['fast jerky approach (high-gain tracking at the limits)'],
                    'smooth_ge_slow_smooth': smooth >= tot['slow smooth approach (N1, 2x duration)'],
                    'pass_gt_stop_at_pass_goal': tot['smooth pass-through (N1 with the goal velocity)'] > tot['stopping at a pass-through goal'],
                    'still_negative': tot['staying still'] < 0,
                    'still_above_through_table': tot['staying still'] > tot['through the table top (goal 0.1 m below the top)'],
                    'yaw_kept_below_successes': tot['position only, yaw kept'] < min(tot[n] for n in succ_names),
                    'yaw_kept_above_still': tot['position only, yaw kept'] > tot['staying still'],
                    'smooth_gt_extra_turn': smooth > tot['extra full turn of yaw'],
                    'pass_gt_stop_before_pass_goal': tot['smooth pass-through (N1 with the goal velocity)'] > tot['stopping 0.14 m before a pass goal'],
                    'pass_gt_pass_beside': tot['smooth pass-through (N1 with the goal velocity)'] > tot['passing 0.1 m beside a pass goal'],
                    'stop_at_pass_goal_gt_still': tot['stopping at a pass-through goal'] > tot['staying still'],
                }
                row[kind] = dict(totals=tot, checks=checks, all_ok=all(checks.values()))
            rows.append(row)
    return rows, int(common.sum()), int(pcommon.sum())


def reward_check(device, episodes=256, seed=123, **override):
    terms = reward_terms(device, episodes, seed, **override)
    rows, nc, npc = weight_table(terms)
    summary = {n: dict(success_rate=float((t['reason'] == 1).float().mean()),
                       table_collision_rate=float((t['reason'] == 2).float().mean()),
                       timeout_rate=float((t['reason'] == 4).float().mean()), jerk_max_lin=float(t['jmax'].mean()),
                       terms_und={k: float(v.mean()) for k, v in t['und'].items()},
                       terms_dis={k: float(v.mean()) for k, v in t['dis'].items()})
               for n, t in terms.items()}
    return dict(episodes=episodes, common_success_episodes=nc, pass_success_episodes=npc, motions=summary, grid=rows)


class Aggressive:
    """High-gain tracking of the goal with velocity, acceleration and jerk saturated at 98 % of the limits
    (fast, jerk switching at the limits); simulated per sample, exactly integrated within each sample."""

    def __init__(self, kp=3.0, kv=6.0, ka=30.0):
        self.kp, self.kv, self.ka = kp, kv, ka

    def plan(self, env):
        cfg = env.cfg
        lim = {o: tuple(0.98 * x for x in l) for o, l in traj.limit_table(cfg).items()}
        pT, vT, _ = goal_state(env)
        p, v, a, dt = env.p, env.v, env.a, cfg.sample_dt
        out = {k: [] for k in 'pvaj'}
        for _ in range(env.K):
            vd = traj.clip_groups(self.kp * (pT - p) + vT, lim[1])
            ad = traj.clip_groups(self.kv * (vd - v), lim[2])
            j = traj.clip_groups(self.ka * (ad - a), lim[3])
            p, v, a = p + v * dt + a * dt * dt / 2 + j * dt ** 3 / 6, v + a * dt + j * dt * dt / 2, a + j * dt
            for k, x in zip('pvaj', (p, v, a, j)):
                out[k].append(x)
        P, V, A, J = (torch.stack(out[k], 1) for k in 'pvaj')
        f = torch.zeros(env.N, dtype=torch.bool, device=env.device)
        viol = torch.zeros_like(f)
        for x, o in ((V, 1), (A, 2), (J, 3)):
            viol |= (traj.group_norms(x) > torch.tensor(traj.limit_table(cfg)[o], device=env.device) * (1 + 1e-4)).any(-1).any(-1)
        Jc = J
        return dict(p=P, v=V, a=A, j=J, lam=torch.ones(env.N, device=env.device), fallback=f, raw_violation=viol,
                    violation=viol, jerk_cost=lambda te: ((Jc ** 2 * env.wj).sum(-1) * (torch.arange(env.K, device=env.device)[None] * cfg.sample_dt < te[:, None]).float()).sum(-1) * cfg.sample_dt)


class Still:
    def plan(self, env):
        K, N = env.K, env.N
        P = env.p[:, None].expand(-1, K, -1)
        z = torch.zeros(N, K, 4, device=env.device)
        f = torch.zeros(N, dtype=torch.bool, device=env.device)
        return dict(p=P, v=z, a=z, j=z, lam=torch.ones(N, device=env.device), fallback=f, raw_violation=f,
                    violation=f, jerk_cost=lambda te: torch.zeros(N, device=env.device))


class SlowZigzag:
    """Open-loop path: straight line start -> goal with a minimum-jerk time law at 0.15 m/s on average plus a
    lateral sine (amplitude 0.15 m, period 4 s) faded in and out by sin^3(pi tau) (C2); stays at the goal afterwards.
    Derivatives by central differences of the closed-form position (float64, h = 1 ms)."""

    def __init__(self, side, speed=0.15, amp=0.15, period=4.0):
        self.side, self.speed, self.amp, self.period = side, speed, amp, period

    def _pos(self, t):
        tau = (t / self.D[:, None]).clamp(0, 1)
        S = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
        lat = self.amp * torch.sin(math.pi * tau) ** 3 * torch.sin(2 * math.pi * t / self.period)   # C2 at both ends
        return self.p0[:, None] + (self.pT - self.p0)[:, None] * S[..., None] + self.dir[:, None] * lat[..., None]

    def plan(self, env):
        cfg, K = env.cfg, env.K
        new = env.steps == 0
        if not hasattr(self, 'p0'):
            self.p0, self.pT = env.p.double().clone(), goal_state(env)[0].double()
            self.dir = self.side(env).double()
            self.D = ((self.pT - self.p0)[:, :3].norm(dim=-1) / self.speed).clamp_min(2.0)
        else:
            w = lambda x, y: torch.where(new.view(-1, *([1] * (x.dim() - 1))), x, y)
            self.p0, self.pT = w(env.p.double(), self.p0), w(goal_state(env)[0].double(), self.pT)
            self.dir = w(self.side(env).double(), self.dir)
            self.D = w(((self.pT - self.p0)[:, :3].norm(dim=-1) / self.speed).clamp_min(2.0), self.D)
        now = env.steps.double() * cfg.replan
        t = now[:, None] + torch.arange(1, K + 1, device=env.device, dtype=torch.float64)[None] * cfg.sample_dt
        h = 1e-3
        Pm2, Pm1, P0, P1, P2 = (self._pos(t + k * h) for k in (-2, -1, 0, 1, 2))
        V = (P1 - Pm1) / (2 * h)
        A = (P1 - 2 * P0 + Pm1) / h ** 2
        J = (P2 - 2 * P1 + 2 * Pm1 - Pm2) / (2 * h ** 3)
        P, V, A, J = (x.float() for x in (P0, V, A, J))
        f = torch.zeros(env.N, dtype=torch.bool, device=env.device)
        wj = torch.tensor([1 / cfg.j_lin_ref ** 2] * 3 + [1 / cfg.j_yaw_ref ** 2], device=env.device)
        Jc = J
        return dict(p=P, v=V, a=A, j=J, lam=torch.ones(env.N, device=env.device), fallback=f, raw_violation=f,
                    violation=f, jerk_cost=lambda te: ((Jc ** 2 * wj).sum(-1) * (torch.arange(K, device=env.device)[None] * cfg.sample_dt < te[:, None]).float()).sum(-1) * cfg.sample_dt)


# ------------------------------------------------------------------ diagnosis of the limit handling
@torch.no_grad()
def diagnose(cfg, model, device, episodes=1024, seed=60_000, **override):
    """Per policy step of a deterministic policy (model None: uniform random actions): lam, the limit that binds
    (lam of each order x group alone), for B the output that binds (lam with only p, v or a from the actor),
    lam by the current horizontal speed and by the initial-velocity mode, and the lam histogram."""
    ecfg = replace(cfg, num_envs=episodes, rehearsal=0.0, **override).check()
    env = Env(ecfg, device, seed=seed)
    obs = env.observe()
    done = torch.zeros(episodes, dtype=torch.bool, device=device)
    g = torch.Generator(device=device).manual_seed(seed)
    rows = []
    for _ in range(ecfg.max_steps):
        act = model.act(obs, deterministic=True)[0] if model is not None else \
            torch.rand(episodes, ecfg.action_dim, generator=g, device=device) * 2 - 1
        live = ~done
        d = env.planner.diagnose(act, env.p, env.v, env.a, env.a_prev, env.reference())
        speed, mode = env.v[:, :2].norm(dim=-1), env.vel_mode.clone()
        obs, _, term, trunc, info = env.step(act)
        rows.append(dict(live=live, lam=info['plan']['lam'], speed=speed, mode=mode, **d))
        done |= term | trunc
        if done.all():
            break
    cat = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
    live = cat.pop('live')
    cat = {k: v[live] for k, v in cat.items()}
    lam = cat['lam']
    corr = lam < 1 - 1e-6
    lim_keys = [k for k in cat if k.startswith('lam_') and not k.startswith('lam_only')]
    binding = torch.stack([cat[k] for k in lim_keys], -1).argmin(-1)
    out = dict(steps=int(lam.numel()), lam_mean=float(lam.mean()), corrected_rate=float(corr.float().mean()),
               binding_limit_share={k[4:]: float((binding[corr] == i).float().mean()) for i, k in enumerate(lim_keys)},
               lam_alone_mean={k[4:]: float(cat[k].mean()) for k in lim_keys},
               lam_histogram=torch.histc(lam, 10, 0, 1).div(lam.numel()).tolist())
    if ecfg.method == 'B':
        out['lam_only_output_mean'] = {k[9:]: float(cat[k].mean()) for k in cat if k.startswith('lam_only')}
    bins = (0, 0.1, 0.2, 0.3, 0.4, 0.51)
    out['lam_by_speed'] = {f'{lo:.1f}-{hi:.1f}': float(lam[(cat['speed'] >= lo) & (cat['speed'] < hi)].mean())
                           for lo, hi in zip(bins[:-1], bins[1:]) if ((cat['speed'] >= lo) & (cat['speed'] < hi)).any()}
    out['lam_by_vel_mode'] = {('none' if i < 0 else VEL_MODES[i]): float(lam[cat['mode'] == i].mean())
                              for i in range(-1, len(VEL_MODES)) if (cat['mode'] == i).any()}
    return out


# ------------------------------------------------------------------ single episode, video, plots
@torch.no_grad()
def rollout(cfg, actor, device, seed, **override):
    ecfg = replace(cfg, num_envs=1, rehearsal=0.0, **override).check()
    env = Env(ecfg, device, seed=seed, record=True)
    np_ = lambda x: x.detach().cpu().numpy()
    scene = dict(centre=np_(env.t_centre[0]), yaw=float(env.t_yaw[0]), half=np_(env.t_half[0]),
                 height=float(env.t_height[0]), has_table=bool(env.has_table[0]), goal=np_(env.goal[0]),
                 obj=np_(env.object_corners()[0]), d_allow=float(env.d_allow[0]), edge_n=np_(env.edge_n[0]),
                 pass_mode=bool(env.pass_mode[0]), depart_mode=bool(env.depart_mode[0]), goal_vel=np_(env.goal_vel[0]),
                 vel_mode=int(env.vel_mode[0]), edge_start=bool(env.edge_start[0]))
    obs, frames = env.observe(), []
    for k in range(ecfg.max_steps):
        p0 = np_(env.p[0])
        obs, r, term, trunc, info = actor(env, obs)
        pl = info['plan']
        M = env.M
        frames.append(dict(t=k * ecfg.replan, p0=p0, plan=np_(pl['p'][0]), executed=np_(pl['p'][0, :M]),
                           v=np_(pl['v'][0, :M]), a=np_(pl['a'][0, :M]), j=np_(pl['j'][0, :M]),
                           depth=np_(info['depth'][0]), tcp_depth=np_(info['tcp_depth'][0]),
                           excess=np_(info['excess'][0]), lam=float(pl['lam'][0]),
                           parts={kk: float(x[0]) for kk, x in info['parts'].items()}, reward=float(r[0]),
                           end=int(info['end'][0]), reason=REASONS[int(info['reason'][0])],
                           departing=bool(info['departing'][0]),
                           points=np_(env.points(torch.tensor(p0[None, :3], device=device), torch.tensor(p0[None, 3], device=device))[0])))
        if bool((term | trunc)[0]):
            break
    return dict(scene=scene, frames=frames, outcome=frames[-1]['reason'], cfg=ecfg, seed=seed)


def _rect(sc, shrink=0.0):
    import numpy as np
    hx, hy = sc['half'] - shrink
    c, s = math.cos(sc['yaw']), math.sin(sc['yaw'])
    loc = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy], [-hx, -hy]])
    return loc @ np.array([[c, s], [-s, c]]) + sc['centre']


def write_video(ep, path, dpi=80):
    """Top view and side view (along the approach direction) per replanning step."""
    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    sc, frames, cfg = ep['scene'], ep['frames'], ep['cfg']
    g = sc['goal']
    u = np.array([math.cos(g[3]), math.sin(g[3])])                 # approach direction (side view axis)
    allp = np.concatenate([f['executed'][:, :3] for f in frames] + [g[None, :3]])
    lo, hi = allp.min(0) - 0.3, allp.max(0) + 0.3
    span = max(hi[:2] - lo[:2])
    mid = (lo[:2] + hi[:2]) / 2
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.6))
    writer = imageio.get_writer(str(path), fps=round(1 / cfg.replan), macro_block_size=1)
    path_xyz = np.concatenate([f['executed'] for f in frames])
    try:
        for i, f in enumerate(frames):
            ax.clear(), bx.clear()
            if sc['has_table']:
                r = _rect(sc)
                ax.fill(r[:, 0], r[:, 1], color='tan', alpha=.4, label='table top')
                if sc['d_allow'] < min(sc['half']):
                    ra = _rect(sc, sc['d_allow'])
                    ax.plot(ra[:, 0], ra[:, 1], '--', color='peru', lw=1, label='allowed depth limit (SDF)')
                s_ = (r[:, :2] - g[:2]) @ u
                bx.fill_between([s_.min(), s_.max()], [sc['height']] * 2, [sc['height'] - 0.04] * 2, color='tan', alpha=.6, label='table top')
                bx.axhline(sc['height'], color='peru', lw=.5)
            o = sc['obj']
            ax.fill(o[[0, 1, 2, 3, 0], 0], o[[0, 1, 2, 3, 0], 1], color='firebrick', alpha=.8, label='object')
            so = (o[:, :2] - g[:2]) @ u
            bx.fill_between([so.min(), so.max()], [o[:, 2].min()] * 2, [o[:, 2].max()] * 2, color='firebrick', alpha=.8)
            ax.plot(*g[:2], 'g+', ms=12, mew=2, label='goal')
            if sc['pass_mode']:
                gv = sc['goal_vel']
                ax.annotate('', xy=(g[0] + gv[0], g[1] + gv[1]), xytext=(g[0], g[1]),
                            arrowprops=dict(arrowstyle='->', color='green', lw=1.5))
            bx.plot(0, g[2], 'g+', ms=12, mew=2)
            done = np.concatenate([fr['executed'][:fr['end'] + 1] for fr in frames[:i + 1]])
            ax.plot(done[:, 0], done[:, 1], color='navy', lw=1.5, label='executed')
            bx.plot((done[:, :2] - g[:2]) @ u, done[:, 2], color='navy', lw=1.5)
            ax.plot(f['plan'][:, 0], f['plan'][:, 1], color='darkorange', lw=1.2, label='predicted (this replan)')
            bx.plot((f['plan'][:, :2] - g[:2]) @ u, f['plan'][:, 2], color='darkorange', lw=1.2)
            pts = f['points']
            ax.scatter(pts[:, 0], pts[:, 1], s=3, color='royalblue', label='gripper outline points')
            bx.scatter((pts[:, :2] - g[:2]) @ u, pts[:, 2], s=3, color='royalblue')
            e = min(f['end'], len(f['v']) - 1)
            txt = (f"t={f['t']:.1f}s  |v|={np.linalg.norm(f['v'][e, :3]):.2f}  |a|={np.linalg.norm(f['a'][e, :3]):.2f}  "
                   f"|j|={np.linalg.norm(f['j'][e, :3]):.1f}  depth={f['depth'][e]*100:.1f}cm "
                   f"(allowed {sc['d_allow']*100:.1f})  {f['reason'] if i == len(frames) - 1 else ('departing' if f['departing'] else 'running')}\n"
                   f"goal: {'pass %.1f m/s' % np.linalg.norm(sc['goal_vel']) if sc['pass_mode'] else 'stop'}"
                   f"{' + departure' if sc['depart_mode'] else ''}  start: {'near edge' if sc['edge_start'] else 'normal'}"
                   f", initial velocity {VEL_MODES[sc['vel_mode']] if sc['vel_mode'] >= 0 else 'none'}")
            fig.suptitle(txt, fontsize=10)
            ax.set(xlim=(mid[0] - span / 2, mid[0] + span / 2), ylim=(mid[1] - span / 2, mid[1] + span / 2), aspect='equal',
                   title='top view', xlabel='x [m]', ylabel='y [m]')
            ax.legend(loc='upper right', fontsize=6)
            bx.set(title='side view (along the approach direction, goal at 0)', xlabel='s [m]', ylabel='z [m]')
            fig.canvas.draw()
            img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
            for _ in range(5 if i == len(frames) - 1 else 1):
                writer.append_data(img)
    finally:
        writer.close()
        plt.close(fig)


def plot_series(ep, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fr, cfg = ep['frames'], ep['cfg']
    dt = cfg.sample_dt
    t = np.concatenate([f['t'] + dt * np.arange(1, f['end'] + 2) for f in fr])
    cat = lambda k: np.concatenate([f[k][:f['end'] + 1] for f in fr])
    P, V, A, J, D = cat('executed'), cat('v'), cat('a'), cat('j'), cat('depth')
    tr = np.array([f['t'] for f in fr])
    fig, axs = plt.subplots(4, 2, figsize=(13, 12), sharex=True)
    for ax, X, title in ((axs[0, 0], P, 'position / yaw'), (axs[0, 1], V, 'velocity'), (axs[1, 0], A, 'acceleration'),
                         (axs[1, 1], J, 'jerk')):
        for i, n in enumerate(('x', 'y', 'z', 'yaw')):
            ax.plot(t, X[:, i], label=n)
        ax.set_title(title)
        ax.legend(fontsize=7)
    axs[2, 0].plot(t, D * 100, label='gripper depth')
    axs[2, 0].plot(t, cat('tcp_depth') * 100, label='TCP depth')
    if ep['scene']['has_table']:
        axs[2, 0].axhline(ep['scene']['d_allow'] * 100, color='r', ls='--', label='allowed')
    axs[2, 0].set_title('penetration depth [cm]')
    axs[2, 0].legend(fontsize=7)
    for k in fr[0]['parts']:
        axs[2, 1].plot(tr, [f['parts'][k] for f in fr], label=k)
    axs[2, 1].set_title('reward terms per step')
    axs[2, 1].legend(fontsize=7)
    axs[3, 0].plot(tr, [f['lam'] for f in fr], 'o-', ms=2)
    axs[3, 0].set_title('blend factor lam (1 = actor output used as it is)')
    ch = [0.] + [float(np.linalg.norm(fr[i]['plan'][:-cfg.executed, :3] - fr[i - 1]['plan'][cfg.executed:, :3], axis=-1).mean())
                 if len(fr[i]['plan']) == cfg.samples and len(fr[i - 1]['plan']) == cfg.samples else 0. for i in range(1, len(fr))]
    axs[3, 1].plot(tr, ch, 'o-', ms=2)
    axs[3, 1].set_title('predicted trajectory change at each replanning [m]')
    for ax in axs.flat:
        for x in tr:
            ax.axvline(x, color='gray', lw=.2, alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def make_videos(cfg, actor, device, out, tries=400, seed=70_000, **override):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    want = {'success': 2, 'table_collision': 1, 'out_of_bounds': 1, 'timeout': 1}
    excess_seen = 0
    index = []
    for s in range(seed, seed + tries):
        ep = rollout(cfg, actor, device, s, **override)
        tag = ep['outcome']
        exceeded = max(float(f['excess'].max()) for f in ep['frames']) > 0
        if tag == 'success' and exceeded and excess_seen < 1:
            tag, excess_seen = 'success_exceeded', excess_seen + 1
        elif want.get(tag, 0) > 0:
            want[tag] -= 1
        else:
            continue
        write_video(ep, out / f'{tag}_{s}.mp4')
        plot_series(ep, out / f'{tag}_{s}.png')
        index.append(dict(seed=s, outcome=tag, steps=len(ep['frames'])))
        if not any(want.values()) and excess_seen:
            break
    (out / 'videos.json').write_text(json.dumps(index, indent=1))
    return index


# ------------------------------------------------------------------ ZIP for Colab
CODE_FILES = ('config.py', 'trajectory.py', 'sensors.py', 'env.py', 'ppo.py', 'train.py', 'evaluate.py', 'README.md',
              'AGENTS.md', 'ee_trajectory.ipynb', 'tests/test_core.py')


def make_zip(out, runs=()):
    """Everything needed to run (robot values are in config.py) plus, optionally, trained runs."""
    import zipfile
    root = Path(__file__).resolve().parent
    path = Path(out) / 'ee_trajectory_rl.zip'
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in CODE_FILES:
            z.write(root / f, f'ee_trajectory_rl/{f}')
        for run in runs:
            for f in Path(run).glob('*'):
                if f.is_file() and f.suffix in ('.json', '.jsonl', '.pt'):
                    z.write(f, f'ee_trajectory_rl/results/{Path(run).name}/{f.name}')
    return path


def print_reward_check(res):
    print(f"common success episodes {res['common_success_episodes']}/{res['episodes']}, pass {res['pass_success_episodes']}")
    for n, m in res['motions'].items():
        print(f"{n:58s} success {m['success_rate']:.2f} collision {m['table_collision_rate']:.2f} jmax {m['jerk_max_lin']:.1f}",
              {k: round(v, 2) for k, v in m['terms_und'].items()})
    for kind in ('und', 'dis'):
        print('all checks passed (' + kind + '):', [(r['w_jerk'], r['w_time']) for r in res['grid'] if r[kind]['all_ok']])


# ------------------------------------------------------------------ CLI
CONDITIONS = {
    'S0_stop': dict(stage='4', init_vel=False, init_acc=False, pass_share=0.0, edge_start_share=0.0, depart=False),
    'S1_init_vel': dict(stage='4', init_vel=True, init_acc=False, pass_share=0.0, edge_start_share=0.0, depart=False),
    'S2_pass': dict(stage='4', init_vel=False, init_acc=False, pass_share=1.0, edge_start_share=0.0, depart=False),
    'S3_edge': dict(stage='4', init_vel=True, init_acc=False, pass_share=0.5, edge_start_share=1.0, depart=False),
    'S4_depart': dict(stage='4', init_vel=True, init_acc=False, pass_share=1.0, edge_start_share=0.5, depart=True),
    'stage2d_no_table': dict(stage='2d'),
    'stage4_full': dict(stage='4'),
    'stage4_unseen_size': dict(stage='4', table_width_range=(1.5, 2.0), table_depth_range=(1.2, 1.5)),
    'stage4_unseen_height': dict(stage='4', table_height_range=(0.9, 1.0)),
    'stage4_edge_depth': dict(stage='4', depth_mode='edge'),
}
KEYS = ('success_rate', 'table_collision_rate', 'out_of_bounds_rate', 'timeout_rate', 'time_success', 'pos_error',
        'yaw_error', 'terminal_speed_error_pass', 'pass_dir_error_success', 'depart_max_excess', 'path', 'max_tcp_depth', 'max_depth', 'max_excess', 'excess_time',
        'excess_integral', 'excess_episode_rate', 'jerk_rms_lin', 'jerk_max_lin', 'jerk_rms_yaw', 'jerk_max_yaw',
        'jerk_sq_integral', 'v_max', 'a_max', 'curvature_mean', 'curvature_max', 'curvature_change', 'overlap_pos',
        'overlap_yaw', 'overlap_vel', 'overlap_acc', 'jerk_jump', 'lam_mean', 'correction_rate', 'fallback_rate',
        'raw_violation_rate', 'violation_rate', 'pred_max_excess', 'pred_interference_rate', 'pred_jerk', 'start_ok_rate')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='*', default=[])
    p.add_argument('--out', required=True)
    p.add_argument('--episodes', type=int, default=1024)
    p.add_argument('--seed', type=int, default=50_000)
    p.add_argument('--reward-check', action='store_true')
    p.add_argument('--video')
    p.add_argument('--stage', default=None)
    p.add_argument('--zip', action='store_true', help='write ee_trajectory_rl.zip (with --runs: include them)')
    p.add_argument('--diagnose', nargs='*', help='runs whose limit handling is diagnosed (with --stage)')
    a = p.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.zip:
        print(make_zip(out, a.runs))
        return
    if a.diagnose is not None:
        res = {}
        for run in a.diagnose:
            cfg, model = load_policy(run, dev)
            ov = {'stage': a.stage} if a.stage else {}
            res[Path(run).name] = dict(policy=diagnose(cfg, model, dev, a.episodes, **ov),
                                       random_actions=diagnose(cfg, None, dev, a.episodes, **ov))
            print(Path(run).name, json.dumps(res[Path(run).name]['policy'], indent=None)[:900], flush=True)
        (out / 'diagnosis.json').write_text(json.dumps(res, indent=1))
        return
    if a.reward_check:
        res = reward_check(dev)
        (out / 'reward_check.json').write_text(json.dumps(res, indent=1))
        print_reward_check(res)
        return
    if a.video:
        cfg, model = load_policy(a.video, dev)
        ov = {'stage': a.stage} if a.stage else {}
        print(make_videos(cfg, policy_actor(model), dev, out, **ov))
        return
    methods = {}
    for run in a.runs:
        cfg, model = load_policy(run, dev)
        methods[Path(run).name] = (cfg, policy_actor(model))
    base = Config()
    methods['N0_min_jerk'] = (base, None)
    methods['N1_online_min_jerk'] = (base, None)
    methods['B3_reference_only'] = (replace(base, method='B', b_mode='residual'),
                                    lambda env, obs: env.step(torch.zeros(env.N, env.cfg.action_dim, device=env.device)))
    res, by = {}, {}
    for name, (cfg, act) in methods.items():
        res[name], by[name] = {}, {}
        for cond, ov in CONDITIONS.items():
            if act is None:
                b = MinJerk(online=name.startswith('N1'))
                actor = baseline_actor(b)
            else:
                actor = act
            t0 = time.perf_counter()
            ev = evaluate(cfg, actor, dev, a.episodes, a.seed, **ov)
            res[name][cond] = {k: ev['summary'].get(k, math.nan) for k in KEYS}
            by[name][cond] = ev['summary']['by']
            s = ev['summary']
            print(f"{name:22s} {cond:22s} success {s['success_rate']:.3f} collision {s['table_collision_rate']:.3f} "
                  f"excess {s['excess_episode_rate']:.3f} jerk_rms {s['jerk_rms_lin']:.2f} ({time.perf_counter() - t0:.0f}s)", flush=True)
    (out / 'comparison.json').write_text(json.dumps(dict(episodes=a.episodes, seed=a.seed, conditions=CONDITIONS, results=res, breakdown=by), indent=1, default=str))
    lines = [f'# Comparison ({a.episodes} episodes per cell, evaluation seed {a.seed})', '',
             '| method | ' + ' | '.join(CONDITIONS) + ' |', '|---' * (len(CONDITIONS) + 1) + '|']
    for name, r in res.items():
        lines.append(f'| {name} | ' + ' | '.join(f"{r[c]['success_rate']:.3f} / {r[c]['excess_episode_rate']:.3f} / {r[c]['table_collision_rate']:.3f}" for c in CONDITIONS) + ' |')
    lines += ['', 'cells: success / excess-episode rate / table collision', '', '## stage4_full details', '',
              '| method | ' + ' | '.join(KEYS) + ' |', '|---' * (len(KEYS) + 1) + '|']
    for name, r in res.items():
        lines.append(f'| {name} | ' + ' | '.join(f"{r['stage4_full'][k]:.3f}" for k in KEYS) + ' |')
    (out / 'comparison.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:len(res) + 4]))


if __name__ == '__main__':
    main()
