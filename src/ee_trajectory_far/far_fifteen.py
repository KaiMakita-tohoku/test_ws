"""Stage 15: the cost of the intrusion depth is replaced by the lack of whole-body poses (F1 of ee_reachability). Plan and rules: knowledge/tasks/ee_stage15_plan.md. Both begin with R3 of stage 14, 8 M each, same seed.

  S0  reward of R3
  S1  the same without the two costs of the intrusion, with  - 10 [max(0, (0.10 - f) / 0.10)]^2 per second;  f: share of whole-body poses that fit at the reference pose of the TCP, from the outline and height of the table in the map

  python far_fifteen.py train [--seed 1]         # S0, then S1, in one process -> results/stage15/{S0,S1} (seed 0), {S0_1,S1_1} ..
A seed changes the sizes of tables and objects in the simulator, the starts and the noise; all seeds begin with the same R3: they show how the continued training repeats, not a training from the beginning.
The first 4 rollouts of both change only the critic. Evaluated is the last model with the wide first decision (as R3): nothing is chosen. The evaluation itself is in ee_reachability (record.py, nine.py, fifteen.py)."""
import argparse
import copy
import json
import math
import sys
import time
from dataclasses import replace

import torch

import far_eval as FE
import far_flow as W
import far_four as Q4
import far_g as S
import far_train4 as F
from far_config import HERE, run_info

sys.path.append(str(HERE.parent / 'ee_reachability'))
from reward_fit import F1  # noqa: E402

DEV = F.DEV
OUT, START = HERE / 'results/stage15', HERE / 'results/stage14/R3/model.pt'
TAU, WEIGHT = .10, 10.
W.REWARD.update(S0=({}, 8.), S1=(dict(w_in_t=0., w_in_d=0.), 8.))
SIZES, SEED = 16, 170001                                                    # seed 0 of this stage; seed s: + s, + 1000 s
BUDGET, ROLLOUT, LANES, WARM = 8_000_000, 24, 8192, 4
MOMENTS = (5, 10)                                                           # ticks of a step of 0.1 s at which f is asked
KNOWN = dict(top=(.60, .95), long=(.4, 2.), wide=(.4, 1.6), above=(-.04, .55))      # what F1 was fitted on


def room(env_cls, weight):
    """Env with f along the executed reference; weight 0: only measured."""
    class Room(env_cls):
        w_reach = weight
        f1 = None

        def _tick(self, p, now_ir, got):
            self.ran.append(self.t > self.t_seen)                           # lanes whose episode went on in this tick
            self.t_seen = self.t
            hs, on = self.back.v[:, :2].norm(dim=-1), self.ran[-1]               # speed of the TCP at the beam and at the hold (log only)
            way = (self.i_way if hasattr(self, 'i_way') else 0 * self.episode_length_buf)
            for i, m in enumerate((now_ir & on, got & on)):
                self.speeds[i].index_add_(0, way[m], torch.stack((torch.ones_like(hs), hs), 1)[m])
            super()._tick(p, now_ir, got)

        def ask(self, P):
            """P [N, 4] -> f, whether it is known: False where no pose exists at this height or the place lies outside of what F1 was fitted on."""
            from trajectory import rot2
            if self.f1 is None:
                type(self).f1 = F1()
            s = self.scene
            l, z, size, top = rot2(-s['tyaw'], P[:, :2] - s['centre']), P[:, 2], 2 * s['half'], s['top']
            f = self.f1(l, P[:, 3] - s['tyaw'], z, size, top)
            near = (l.abs() - size / 2).clamp_min(0).norm(dim=-1) <= self.f1.reach
            inside = lambda x, q: (x >= KNOWN[q][0] - 1e-4) & (x <= KNOWN[q][1] + 1e-4)
            fitted = inside(top, 'top') & inside(z - top, 'above') & inside(size[:, 0], 'long') & inside(size[:, 1], 'wide')
            return f, (self.f1.height(z) >= .999) & (fitted | ~near)

        def step_plan(self, plan):
            self.ran, self.t_seen = [], self.t.clone()
            if not hasattr(self, 'speeds'):
                self.speeds, self.i_way = torch.zeros(2, 3, 2, device=self.device), torch.zeros(self.N, dtype=torch.long, device=self.device)
            new = self.episode_length_buf == 0
            if bool(new.any()):                                             # start in front, beside, behind
                s, d = self.scene, self.ref[0][:, :2] - self.scene['obj'][:, :2]
                a = torch.nn.functional.cosine_similarity(d, s['edge_n'], dim=-1)
                self.i_way = torch.where(new, (a < math.cos(math.pi / 4)).long() + (a < -math.cos(math.pi / 4)).long(), self.i_way)
            r, te, tr, info = super().step_plan(plan)
            u = torch.tensor(MOMENTS, device=self.device) * self.cfg.tick
            P = self.planner.sample(self.last_plan, u[None].expand(self.N, len(u)))[0]
            cost, open_, low = 0., 0., 0.
            for j, k in enumerate(MOMENTS):
                f, known = self.ask(P[:, j])
                c = ((TAU - f) / TAU).clamp_min(0).square() * self.ran[k - 1] * self.cfg.dt / len(MOMENTS)
                cost, open_, low = cost + c, open_ + c * ~known, low + ((f < TAU) & self.ran[k - 1]).float() / len(MOMENTS)
            info['parts']['reach'] = -self.w_reach * cost
            info['reach'] = dict(cost=cost, cost_unknown=open_, low=low)    # seconds of full lack; of it where f is 0 for want of data; share of the time below the threshold
            return r - self.w_reach * cost, te, tr, info
    return Room


def env_of(c, back, tiles, method, record=False, mix=False):
    w, f = W.REWARD[method]
    base = W.flowing(tiles)
    base.w_flow, base.stay = f, True
    cls = room(base, WEIGHT if method == 'S1' else 0.)
    return cls(replace(c, **w, **(dict(mix=(.2, .2)) if mix else {})), DEV, back, record=record)


def value_only(L):
    """One update of which only the critic keeps the result: the actor, its normaliser, its Adam state and the learning rate are put back."""
    a, lr = copy.deepcopy(L.actor.state_dict()), L.lr
    old = {p: copy.deepcopy(L.opt.state[p]) for p in L.actor.parameters() if p in L.opt.state}
    x = L.update()
    L.actor.load_state_dict(a)
    for p in L.actor.parameters():
        if p in old:
            L.opt.state[p] = old[p]
        else:
            L.opt.state.pop(p, None)
    L.lr = lr
    for g in L.opt.param_groups:
        g['lr'] = lr
    return x


def begin(env, c):
    alg, A, ck = S.load(env, START)
    B = W.widened(A)
    B.load_state_dict(ck['wide'])
    L = W.Rest(alg, env.cfg, ck['learner']['lr'])
    L.opt.load_state_dict(ck['learner']['opt']), L.opt_q.load_state_dict(ck['learner']['opt_q'])
    I = {q: W.Better(n, c.clip, c.entropy, Q4.KLS[q], Q4.OLD[q]) for q, n in (('A', A), ('B', B))}
    for x in I.values():
        x.lr = 5e-5
    return alg, A, B, L, I


def settings(seed=0):
    return F.config(**{**F.STAGE9, 'seed': SIZES + seed, 'num_envs': LANES, 'rollout': ROLLOUT})


def train(a):
    c = settings(a.seed)
    for m in (folder('S0', a.seed), folder('S1', a.seed)):
        assert not (OUT / m).exists() or not any((OUT / m).iterdir()), f'{m} is not empty'
    back = FE.backend(c, tiles=S.K)
    for m in ('S0', 'S1'):
        learn(m, c, back, a.seed)
        torch.cuda.empty_cache()


def folder(method, seed):
    return f'{method}_{seed}' if seed else method


def learn(method, c, back, seed=0):
    """far_four.learn with the first WARM rollouts for the critic only and the figures of F1."""
    out, H, K, start_seed = OUT / folder(method, seed), W.HALF, S.K, SEED + 1000 * seed
    out.mkdir(parents=True, exist_ok=True)
    env = env_of(c, back, K, method, mix=True)
    alg, A, B, L, I = begin(env, c)
    env.cfg.save(out / 'config.json')
    json.dump(dict(**run_info(), method=method, reward=W.REWARD[method], reach=dict(tau=TAU, weight=env.w_reach), start=str(START), critic_only=WARM, first_every=Q4.EVERY, kl=Q4.KLS, left_out_above=Q4.OLD, least=Q4.LEAST, mix=[.2, .2], sizes=SIZES + seed, seed=start_seed, run_seed=seed), open(out / 'run.json', 'w'), indent=1)
    json.dump(dict(budget=BUDGET), open(out / 'settings.json', 'w'))
    log = open(out / 'log.jsonl', 'w')
    n, it, used, stop, per, t0, wait, skipped, poor, slow = 0, 0, 0, 'budget', c.rollout * c.num_envs, time.time(), [], 0, 0, 0

    def save(name):
        torch.save(dict(alg=dict(actor_state_dict=alg.actor.state_dict(), critic_state_dict=alg.critic.state_dict()), first=A.state_dict(), wide=B.state_dict(), learner=dict(opt=L.opt.state_dict(), opt_q=L.opt_q.state_dict(), lr=L.lr), method=method, transitions=n), out / name)
    env.gen.manual_seed(start_seed), torch.manual_seed(start_seed)
    with torch.inference_mode():
        G = W.Half(env, A, B, c.gamma, c.rollout)
    while n + per <= BUDGET:
        t1, acc, cnt, flow, reach, held = time.time(), {}, torch.zeros(len(S.REASONS), dtype=torch.long, device=DEV), torch.zeros(2, device=DEV), torch.zeros(4, device=DEV), torch.zeros(2, device=DEV)
        start = torch.zeros(3, device=DEV)
        if hasattr(env, 'speeds'):
            env.speeds = torch.zeros(2, 3, 2, device=DEV)
        with torch.inference_mode():
            for _ in range(c.rollout):
                new = env.episode_length_buf == 0
                if bool(new.any()):                                         # starts at heights without poses / below the threshold
                    f, known = env.ask(env.ref[0])
                    start += torch.stack((new.sum(), (new & ~known).sum(), (new & (f < TAU)).sum()))
                act = L.act_with(env, env.get_observations(), G)
                r, te, _, info = env.step_plan(env.make_plan(act))
                ran = G.active.clone()
                won = ran & (info['reason'] == 1)
                flow += torch.stack((won.sum(), (env.flow * won).sum()))
                q = info['reach']
                reach += torch.stack(((q['cost'] * ran).sum(), (q['cost_unknown'] * ran).sum(), (q['low'] * ran).sum(), (q['cost'] * ran * env.was_held).sum()))
                h = ran & env.was_held
                held += torch.stack((h.sum(), (h & (env.ref[1][:, :2].norm(dim=-1) < .05)).sum()))
                m = G.after(r, te, info)
                L.result(r, te, m)
                cnt += torch.bincount(info['reason'][ran & te], minlength=len(S.REASONS))
                for k, x in info['parts'].items():
                    acc['r_' + k] = acc.get('r_' + k, 0) + float((x * m).sum() / m.sum().clamp_min(1)) / c.rollout
            L.finish(env)
        torch.cuda.synchronize()
        t2 = time.time()
        assert len(L.al) == G.used - used
        steps, it = G.used - used, it + 1
        rest, used = {k: float(v) for k, v in (value_only(L) if it <= WARM else L.update()).items()}, G.used
        D, mine = G.take(), {}
        if D is not None:
            wait.append(D)
            mine = dict(finished=len(D['G']), A_returned=float(D['G'][:, :H].mean()), B_returned=float(D['G'][:, H:].mean()), A_true=float(D['true'][:, :H].float().mean()), B_true=float(D['true'][:, H:].float().mean()))
        if it % Q4.EVERY == 0 and it > WARM and wait:
            D = {k: torch.cat([x[k] for x in wait]).clone() for k in wait[0]}
            part = {q: {k: v[:, s] for k, v in D.items()} for q, s in (('A', slice(0, H)), ('B', slice(H, K)))}
            e = {q: Q4.effective(I[q], part[q]) for q in I}
            mine.update(groups=len(D['G']), **{f'{q}_effective_samples': x[0] for q, x in e.items()}, **{f'{q}_left_out': x[1] for q, x in e.items()})
            if min(x[0] for x in e.values()) < Q4.LEAST:
                skipped += 1
            else:
                for q in I:
                    mine.update({f'{q}_{k}': v for k, v in I[q](part[q]).items() if k not in ('returned', 'true')})
                wait = []
        torch.cuda.synchronize()
        n, cnt, flow, reach, held, start = n + per, cnt.tolist(), flow.tolist(), reach.tolist(), held.tolist(), start.tolist()
        tot, sec = max(sum(cnt[1:]), 1), time.time() - t1
        sp = env.speeds.sum(1).tolist()
        speed = dict(v_ir=sp[0][1] / max(sp[0][0], 1), v_hold=sp[1][1] / max(sp[1][0], 1), **{f'v_hold_{w}': float(env.speeds[1, i, 1] / env.speeds[1, i, 0].clamp_min(1)) for i, w in enumerate(('front', 'side', 'behind'))})
        row = dict(transitions=n, transitions_used=G.used, level='L4', seconds=round(time.time() - t0, 1), episodes=tot, **{q: cnt[j] / tot for j, q in enumerate(S.REASONS) if j}, true_success=mine.get('A_true', 0.), episode_discounted=mine.get('A_returned', 0.), v_flow=flow[1] / max(flow[0], 1),
                   reach_cost_per_episode=reach[0] / tot, reach_cost_without_data_share=reach[1] / max(reach[0], 1e-9), reach_low_time_share=reach[2] / steps, reach_cost_after_hold_per_episode=reach[3] / tot, held_and_slow=held[1] / max(held[0], 1), starts=start[0], starts_without_data=start[1] / max(start[0], 1), starts_below_threshold=start[2] / max(start[0], 1),
                   **speed, critic_only=it <= WARM, updates_first=I['A'].updates, skipped_first=skipped, updates_rest=max(0, it - WARM), throughput=per / sec, collect_s=t2 - t1, update_s=time.time() - t2, vram_mb=torch.cuda.memory_reserved() / 2 ** 20, gpu_used_mb=(torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 2 ** 20, **acc, **mine, **{'rest_' + k: v for k, v in rest.items()}, lr=L.lr)
        log.write(json.dumps(row) + '\n'), log.flush()
        print(method, n, {q: round(row[q], 3) for q in ('success', 'v_flow', 'v_hold', 'v_hold_behind', 'reach_cost_per_episode', 'reach_cost_after_hold_per_episode', 'reach_cost_without_data_share', 'held_and_slow', 'A_returned', 'B_returned', 'groups', 'A_kl', 'B_kl', 'rest_kl', 'rest_value_explained', 'throughput') if q in row}, flush=True)
        poor = poor + 1 if tot > 1000 and row['success'] < .90 and it > 4 else 0
        slow = slow + 1 if row['held_and_slow'] > .10 and it > 4 else 0
        if poor == 2 or slow == 2:
            stop = f"success of the proxies {row['success']:.3f}, slow while holding {row['held_and_slow']:.3f}, two rollouts"
            break
        if it == 20:
            save('model_half.pt')
    save('model.pt')
    json.dump(dict(transitions=n, transitions_used=G.used, seconds=round(time.time() - t0), stopped_by=stop, updates_first={q: I[q].updates for q in I}, skipped_first=skipped, groups_not_used=sum(len(x['G']) for x in wait), updates_rest=max(0, it - WARM), updates_critic_only=min(it, WARM)), open(out / 'end.json', 'w'))
    print('finished', method, open(out / 'end.json').read(), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('train',))
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    globals()[a.what](a)
    FE.leave()
