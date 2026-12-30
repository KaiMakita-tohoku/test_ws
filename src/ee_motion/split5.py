"""Every kind of motion keeps learning (rules: knowledge/tasks/ee_learning_design.md, 22): eight motions per start, 3 / 3 / 2 with 0 / 1 / 2 via states; PPO within each kind, the choice of the kind learned apart from it. 49 updates of 4,096 motions, seed 0, new weights, the SAME starts (files) as the updates 1 .. 49 of main5.py; reward, physics and plans of train5.py.

  bash split5.sh LOGDIR             everything below in order
  python split5.py train G          -> results/actor/split/log.jsonl, cache/split_state.pt, cache/split_u<n>.pt every 5 updates, cache/split_batch_<n>.pt (every motion with its reward: to look at the choice of the kind afterwards)
  python split5.py cands N          -> cand_K<N>_{mode,E1,split,k0,k1,k2,draw}.pt on the 128 fixed starts, variety_<N>.json    (then candidates.py phys / solve)
  python split5.py old N            -> cand_O<N>_{split,k1,k2}.pt: the joint policy of main5.py after N updates, made to use the other kinds (its k0 is its mode)
  python split5.py judge N          -> results/actor/split/eval_<N>.json; exit code 3: strict grasp of the policy's own motion below 85 %
  python split5.py summary          -> results/actor/split/summary.json, figures/actor_split.png

mode: ONE motion, the kind with the largest expected reward, its most probable component, the mean of that. E1: eight drawn from the policy (kind too), E1 of stage 1 takes one. split: 3 / 3 / 2 drawn of the kinds, E1 takes one. k0, k1, k2: the most probable motion of each kind."""
import json
import math
import os
import sys
import time

import torch

import actor5 as A
import candidates as C
import evaluator5 as V
import main5 as M5
import train5 as T5
from pose import HERE

DEV, SET, SIDES = A.DEV, M5.SET, M5.SIDES
END, OUT, KEEP = (25, 49), HERE / 'results/actor/split', 4                   # KEEP: rounds of motions the expected rewards are fitted to
SETS = ('mode', 'E1', 'split', 'k0', 'k1', 'k2', 'draw')


def train(g):
    from reach5 import F1Pitch
    g, n, state = int(g), T5.STARTS, HERE / 'cache/split_state.pt'
    pool = torch.load(HERE / f'cache/main_starts_{g}.pt', weights_only=False)
    row, k = torch.arange(n, device=DEV).repeat_interleave(A.GROUP), A.allotted(n)
    tiled = lambda s: {q: v[row] if torch.is_tensor(v) and v.dim() and len(v) == n else v for q, v in s.items()}
    t_all = time.time()
    world = T5.World(tiled({q: v.to(DEV) for q, v in pool[0].items()}))
    f1, e2 = F1Pitch(), V.Evaluator('E2')
    actor = A.SplitActor(A.observe(T5.ready(pool[0])).shape[1], seed=0).to(DEV)
    opt, optv = torch.optim.Adam(actor.motion_parameters(), SET['lr']), torch.optim.Adam(actor.value.parameters(), 1e-3)
    gen, weight, data = torch.Generator(device=DEV).manual_seed(M5.SEEDS[0]), T5.W['whole'], []
    F = actor.net[0].in_features
    save = lambda u: torch.save(dict(net=actor.state_dict(), F=F, head='mixture', update=u, motions=u * n * A.GROUP), HERE / f'cache/split_u{u}.pt')
    if g == 0:
        assert not state.exists() and not OUT.exists(), 'there is such a training already'
        OUT.mkdir(parents=True)
        save(0)
        json.dump(dict(SET, seed=0, updates=END, starts=n, allotted=A.ALLOT, reward=T5.W, not_allowed=T5.WORST, starts_from='cache/main_starts_0.pt, main_starts_1.pt', head='mixture', components=A.PARTS, pitch='fixed at 0', kl_stop_for='the largest of the three kinds', temperature_of_the_choice=actor.TAU, choice=dict(lr=1e-3, epochs=5, batch_starts=128, rounds_kept=KEEP), parameters=sum(p.numel() for p in actor.parameters())), open(OUT / 'config.json', 'w'), indent=1)
        u = 0
    else:
        z = torch.load(state, map_location=DEV, weights_only=False)
        actor.load_state_dict(z['net']), opt.load_state_dict(z['opt']), optv.load_state_dict(z['optv']), gen.set_state(z['gen'].cpu())
        u, weight, data = z['update'], z['weight'], z['data']
        assert u == END[g - 1], (u, g)
    T5.W['whole'] = weight
    log = open(OUT / 'log.jsonl', 'a')
    for s0 in pool:
        t0, s = time.time(), tiled(T5.ready(s0))
        o, sd = A.observe(s), M5.side_of(s)
        with torch.no_grad():
            _, c, x = actor.draw(o, gen, k)
            R, ticks, fine = T5.plans(s, k, x)
            t1 = time.time()
            j = world.run(s, R, ticks)
            t2 = time.time()
            p = T5.whole_probability(e2, f1, s, R, ticks)
            r, part = T5.reward(j, ticks * .01, p, fine)
            d, w = actor.dist(o), actor.worth(o[::A.GROUP])
            hc, hn = actor.head.entropies(d, k)
        got, flow = fine & j['held_after'], (j['slowest'] >= .2) & (j['turn'] <= 90)
        m = lambda v, q=None: round(float(v.float().mean() if q is None else v[q].float().mean()), 4) if q is None or bool(q.any()) else None
        b = r.view(n, A.GROUP)
        of = lambda v: torch.stack([q.float().mean(1) for q in v.view(n, A.GROUP).split(A.ALLOT, 1)], 1)      # [starts, kinds]
        rk, best, prob, start = of(r), w.argmax(1), torch.softmax(w / actor.TAU, 1), torch.arange(n, device=DEV)
        good, side0 = of(p * (got & flow)), sd[::A.GROUP]
        kinds = {}
        for h in range(3):
            i = k == h
            kinds[h] = dict(reward=m(r, i), parts={q: m(v, i) for q, v in part.items()}, strict_grasp=m(got, i), grasp_no_stop=m(got & flow, i), v_hold=m(j['v_hold'], i & got), whole_probability=m(p, i & fine), good_expected=m(p * (got & flow), i), jerk=m(j['jerk'], i & fine), seconds=m(ticks * .01, i & fine), fine=m(fine, i),
                            components=[m(c == q, i) for q in range(A.PARTS)], entropy_component=m(hc, i), entropy_numbers=m(hn, i), by_side={q: dict(strict_grasp=m(got, i & (sd == e)), grasp_no_stop=m(got & flow, i & (sd == e)), whole_probability=m(p, i & fine & (sd == e)), reward=m(r, i & (sd == e))) for e, q in enumerate(SIDES)})
        # what the choice is worth on starts it has not learned from: reward of the kind it takes, against each kind for all starts
        choice = dict(reward_of_the_chosen_kind=m(rk[start, best]), reward_with_the_probabilities=m((prob * rk).sum(1)), reward_of_each_kind_for_all=[m(rk[:, h]) for h in range(3)], good_expected_of_the_chosen_kind=m(good[start, best]), chosen=[m(best == h) for h in range(3)], probability=[m(prob[:, h]) for h in range(3)],
                      expected_error=round(float((w - rk).mean().abs()), 4), correlation_of_the_differences=round(float(torch.corrcoef(torch.stack(((w - w.mean(1, keepdim=True)).flatten(), (rk - rk.mean(1, keepdim=True)).flatten())))[0, 1]), 3), chosen_by_side={q: [m(best == h, side0 == e) for h in range(3)] for e, q in enumerate(SIDES)})
        q = dict(update=u, part=g, motions=len(r), whole_weight=weight, reward_of_all_that_were_run=m(r), by_kind=kinds, choice=choice, std=dict(mean=m(actor.head.log_std.exp()), least=round(float(actor.head.log_std.exp().min()), 3)))
        torch.save(dict(obs=o[::A.GROUP].cpu(), part=c.to(torch.uint8).cpu(), x=x.cpu(), r=r.cpu(), got=got.cpu(), flow=flow.cpu(), p=p.cpu(), side=side0.cpu()), HERE / f'cache/split_batch_{u}.pt')
        q['update_'] = A.update_in_kind(actor, opt, o, k, c, x, A.advantage_in_kind(b).reshape(-1), clip=SET['clip'], kl_stop=SET['kl_stop'], entropy=SET['entropy'], entropy_choice=SET['entropy_choice'], gen=gen)
        data = data[-(KEEP - 1):] + [(o[::A.GROUP], b)]
        q['choice']['loss'] = round(A.update_choice(actor, optv, data, gen=gen), 4)
        assert all(bool(torch.isfinite(v).all()) for v in actor.parameters()), 'weights not finite'
        u += 1
        t3 = time.time()
        q |= dict(seconds_plans=round(t1 - t0, 1), seconds_physics=round(t2 - t1, 1), seconds_rest=round(t3 - t2, 1), memory_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1))
        log.write(json.dumps(q) + '\n'), log.flush()
        print('UPDATE', u, 'reward', choice['reward_of_the_chosen_kind'], choice['reward_of_each_kind_for_all'], 'chosen', choice['chosen'], 'grasp', [v['strict_grasp'] for v in kinds.values()], 'no stop', [v['grasp_no_stop'] for v in kinds.values()], 'whole', [v['whole_probability'] for v in kinds.values()], 'kl', q['update_']['kl'], 'steps', q['update_']['steps'], flush=True)
        if u % 5 == 0 or u == END[g]:
            save(u)
        torch.save(dict(net=actor.state_dict(), opt=opt.state_dict(), optv=optv.state_dict(), gen=gen.get_state(), update=u, weight=weight, data=data), state)
    print('PART', g, 'done', round(time.time() - t_all), 's', flush=True)
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ evaluation
def policy(u):
    d = torch.load(HERE / f'cache/split_u{u}.pt', map_location=DEV, weights_only=False)
    a = A.SplitActor(d['F'], head=d['head']).to(DEV)
    a.load_state_dict(d['net'])
    return a


class Old:
    """The joint policy of main5.py, with the kind given from outside."""

    def __init__(self, u):
        self.a = M5.policy(u)

    def draw(self, obs, gen=None, k=None):
        return (k, *A.InKind.draw(self.a.head, self.a.dist(obs), k, gen))

    def most_likely(self, obs, k=None):
        return (k, *A.InKind.most_likely(self.a.head, self.a.dist(obs), k))


def best_of_eight(actor, s, gen, k, f1, e1):
    """Eight per start (k None: kinds from the policy), quick checks, E1 takes the best; all eight refused: a failure. As main5.cands."""
    from stage1 import inputs, paths
    n = len(s['top'])
    q = C.tile(s, torch.arange(n, device=DEV).repeat_interleave(8))
    k, c, x = actor.draw(A.observe(q), gen, k)
    rank = torch.full((8 * n,), -1., device=DEV)
    for h in range(3):
        b = (k == h).nonzero()[:, 0]
        if len(b):
            z = C.tile(q, b) if len(b) < len(k) else q
            m, cnt, _ = paths(z, h, A.to_plan(x[b]))
            rank[b] = torch.where(C.look(m, z, h, f1)['ok'], e1(*inputs(m, cnt, z, f1))['rank']['joint'], -1.)
    best = torch.arange(n, device=DEV) * 8 + rank.view(n, 8).argmax(1)
    return k[best], c[best], x[best], rank.view(n, 8).amax(1) >= 0


def write(name, s, k, c, x, some, f1, e2):
    n = len(k)
    R, ticks, fine = T5.plans(s, k, x)
    on = torch.arange(R[0].shape[1], device=DEV)[None] < ticks[:, None]
    tg = torch.where(on, (R[0][..., :2] - s['obj'][:, None, :2]).norm(dim=-1), 99.).argmin(1) * .01 + .01
    ok = fine if some is None else fine & some
    torch.save(dict(name=name, motion={h: v.cpu() for h, v in zip(('pref', 'vref', 'aref', 'jref'), R)}, ticks=ticks.cpu(), t_grasp=tg.cpu(), scene={h: v.cpu() for h, v in s.items() if torch.is_tensor(v) and v.dim() and len(v) == n}, action=x.cpu(), kind=k.cpu(), part=c.cpu(), some=ok.cpu(), p_whole=T5.whole_probability(e2, f1, s, R, ticks).cpu(), starts=n), HERE / f'cache/cand_{name}.pt')
    print('CAND', name, 'counted', round(float(ok.float().mean()), 3), 'kinds', torch.bincount(k, minlength=3).tolist(), flush=True)


def cands(u, old=False):
    from reach5 import F1Pitch
    actor, f1, e1, e2, name = Old(int(u)) if old else policy(int(u)), F1Pitch(), V.Evaluator('E1'), V.Evaluator('E2'), ('O' if old else 'K') + str(u)
    s = T5.ready(torch.load(HERE / 'cache/starts_T.pt', weights_only=False))
    n, o = len(s['top']), A.observe(s)
    gen = lambda i: torch.Generator(device=DEV).manual_seed(i)
    with torch.no_grad():
        sets = {f'k{h}': (*actor.most_likely(o, torch.full((n,), h, device=DEV)), None) for h in ((1, 2) if old else (0, 1, 2))}
        sets['split'] = best_of_eight(actor, s, gen(6), A.allotted(n), f1, e1)
        if not old:
            sets |= dict(mode=(*actor.most_likely(o), None), draw=(*actor.draw(o, gen(5)), None), E1=best_of_eight(actor, s, gen(5), None, f1, e1))
        for q, v in sets.items():
            write(f'{name}_{q}', s, *v, f1, e2)
        json.dump(variety(actor, s, o, old), open(OUT / f'variety_{name}.json', 'w'), indent=1)


def variety(actor, s, o, old=False):
    """Per kind: how probable the components are, how much their means differ, on which side the approach goes around the object, headings of the grasp and of the leaving (from the direction object -> start), all from the motions themselves. Then the three kinds against each other."""
    n, head, few, out = len(s['top']), (actor.a if old else actor).head, 8, {}
    d = (actor.a if old else actor).dist(o)
    i, r, sd = torch.arange(n, device=DEV), lambda v, m: v.repeat_interleave(m, 0), M5.side_of(s)
    bear = torch.atan2(*(s['p0'][:, :2] - s['obj'][:, :2]).flip(1).unbind(1))
    deg = lambda a: torch.rad2deg(torch.atan2(torch.sin(a), torch.cos(a)))
    f = lambda v: round(float(v.float().mean()), 3)

    def spread(k, x, m):
        z = C.tile(s, r(i, m))
        _, h, l, w, ok = M5.shapes(z, k, x)
        h, l, w = deg(h - r(bear, m)), deg(l - r(bear, m)), torch.rad2deg(w)
        hist = lambda a: [round(float(((a[ok] >= e) & (a[ok] < e + 45)).float().mean()), 3) for e in range(-180, 180, 45)]
        left, right = (w > 30) & ok, (w < -30) & ok
        return dict(around_left=f(left[ok]), around_right=f(right[ok]), straight=f(~(left | right)[ok]), starts_with_both_sides=f(left.view(n, m).any(1) & right.view(n, m).any(1)), grasp_heading_45_deg_from_minus_180=hist(h), leaving_45_deg_from_minus_180=hist(l), median_way_around_deg=round(float(w[ok].abs().median()), 1), fine=f(ok))
    gen, modes = torch.Generator(device=DEV).manual_seed(9), []
    for h in range(3):
        k = torch.full((n,), h, device=DEV)
        P, mean = d['part'][:, h].exp(), d['mean'][:, h].reshape(n * A.PARTS, -1)
        c, x = A.InKind.draw(head, {q: r(v, few) for q, v in d.items()}, r(k, few), gen)
        modes.append(A.InKind.most_likely(head, d, k)[1])
        out[f'kind {h}'] = dict(component_probability=[f(P[:, q]) for q in range(A.PARTS)], share_of_the_most_probable_component=f(P.amax(1)), means_of_the_four_components=M5.different(s, r(k, A.PARTS), mean, A.PARTS), eight_drawn=M5.different(s, r(k, few), x, few), eight_drawn_ways=spread(r(k, few), x, few), most_probable_ways=spread(k, modes[-1], 1))
    kk, x = torch.arange(3, device=DEV).repeat(n), torch.stack(modes, 1).flatten(0, 1)
    out['most probable motions of the three kinds'] = M5.different(s, kk, x, 3)
    z = sd == 2
    out['the same, start behind'] = M5.different(C.tile(s, z.nonzero()[:, 0]), kk[:3 * int(z.sum())], torch.stack(modes, 1)[z].flatten(0, 1), 3)
    return out


def table(name):
    """main5.table with the two ways to count wrong promises of E2: share of the promised ones that are not found, and (false positive rate) share of the not found ones that were promised."""
    r, o = M5.table(name)
    c = torch.load(HERE / f'cache/cand_{name}.pt', weights_only=False)
    if 'whole' in o:
        m, p, y = c['some'], c['p_whole'], o['whole'] > 0
        g = lambda q: dict(promised=int((q & (p >= .5)).sum()), of_these_not_found=int((q & (p >= .5) & ~y).sum()), not_found=int((q & ~y).sum()), false_positive_rate=round(float((p >= .5)[q & ~y].float().mean()), 3) if (q & ~y).any() else None)
        sd = M5.side_of(c['scene'])
        r['E2_wrong_promises_at_05'] = dict(all=g(m), **{q: g(m & (sd == i)) for i, q in enumerate(SIDES)})
    return r, o


KEYS = ('strict_grasp', 'no_stop_of_the_gripper', 'whole', 'whole_and_base_does_not_stop', 'good')


def sides(o, sd):
    return {q: {k: V.ci(o[k][sd == i]) for k in KEYS if k in o} for i, q in enumerate(SIDES)}


def choice(O, sd):
    """Is it the motions or the choice? The chosen kind against every kind for all starts, against the best of the three motions of each start (nobody can choose that well without the search)."""
    K, out = torch.stack([torch.stack([O[f'k{h}'][k] for h in range(3)]) for k in ('good', 'whole')]), {}
    for i, k in enumerate(('good', 'whole')):
        f = lambda m: dict(starts=int(m.sum()), chosen=V.ci(O['mode'][k][m]), kinds_for_all=[V.ci(K[i, h][m]) for h in range(3)], best_of_the_three_of_each_start=V.ci(K[i].amax(0)[m]), only_with_a_via=round(float(((K[i, 0] == 0) & (K[i, 1:].amax(0) > 0))[m].float().mean()), 3))
        out[k] = dict(all=f(sd >= 0), **{q: f(sd == e) for e, q in enumerate(SIDES)})
    return out


def judge(u):
    u = int(u)
    sets, O = {}, {}
    for q in SETS:
        sets[q], O[q] = table(f'K{u}_{q}')
    sd = M5.side_of(torch.load(HERE / f'cache/cand_K{u}_mode.pt', weights_only=False)['scene'])
    B = {q: M5.table(f'M{u}_{q}')[1] for q in ('mode', 'E1')} | {'random 256 + E1': M5.random256()[1]}
    diff = lambda a, b: {k: V.ci(a[k] - b[k]) for k in KEYS if k in a and k in b}
    pairs = {'mode - before': ('mode', 'mode'), 'E1 - before': ('E1', 'E1'), 'split - before E1': ('split', 'E1'), 'mode - random 256 + E1': ('mode', 'random 256 + E1'), 'E1 - random 256 + E1': ('E1', 'random 256 + E1'), 'split - random 256 + E1': ('split', 'random 256 + E1')}
    e = [sets[q]['E2_against_the_search'] for q in ('mode', 'E1')]
    gap = sum((x['said'] - x['found']) * x['motions'] for x in e) / sum(x['motions'] for x in e)
    z = torch.load(HERE / 'cache/split_state.pt', map_location='cpu', weights_only=False)
    halved = gap > .10 and z['update'] == u
    if halved:
        z['weight'] /= 2
        torch.save(z, HERE / 'cache/split_state.pt')
    why = ['strict grasp of the most probable motion below 85 %'] if sets['mode']['strict_grasp'][0] < .85 else []
    out = dict(update=u, motions=u * 4096, before='joint policy of main5.py after the same number of motions of the same starts', sets=sets, before_sets={q: {k: V.ci(v[k]) for k in KEYS if k in v} for q, v in B.items()}, paired={k: diff(O[a], B[b]) for k, (a, b) in pairs.items()} | {'split - E1': diff(O['split'], O['E1'])},
               paired_by_side={k: {q: {h: V.ci((O[a][h] - B[b][h])[sd == i]) for h in KEYS} for i, q in enumerate(SIDES)} for k, (a, b) in list(pairs.items())[:3]}, sides={q: sides(O[q], sd) for q in SETS}, sides_before={q: sides(v, sd) for q, v in B.items()}, choice=choice(O, sd), E2_says_more_than_the_search_finds=round(gap, 4), whole_weight_halved=halved, variety=json.load(open(OUT / f'variety_K{u}.json')), stop=why)
    json.dump(out, open(OUT / f'eval_{u}.json', 'w'), indent=1)
    s = lambda r: {k: r[k][0] for k in KEYS if k in r}
    print('EVAL', u, {q: s(r) for q, r in sets.items()}, 'before', {q: s(r) for q, r in out['before_sets'].items()}, 'E2 - search', round(gap, 3), 'stop:', why, flush=True)
    sys.exit(3 if why else 0)


def worth_of_choosing(L, last=10):
    """From the saved motions of the last rounds: how much more reward could a choice made per start bring? Two halves of the motions of one start estimate the same true difference between two kinds with independent errors, so their product shows the true spread of it over the starts without the noise. Upper estimate for a normal spread."""
    rows = []
    for l in L[-last:]:
        d = torch.load(HERE / f"cache/split_batch_{l['update']}.pt", weights_only=False)
        rows.append(d['r'].view(-1, A.GROUP))
    R = torch.cat(rows)
    a, b, c = R.split(A.ALLOT, 1)
    out = {}
    for q, v in (('one via - none', b), ('two vias - none', c)):
        x, y = v[:, 0] - a[:, 0], v[:, 1] - a[:, 1]
        mean = float(v.mean() - a.mean())
        true = max(float(((x - x.mean()) * (y - y.mean())).mean()), 0.) ** .5
        z = mean / max(true, 1e-9)
        gain = true * math.exp(-z * z / 2) / math.sqrt(2 * math.pi) + mean * .5 * (1 + math.erf(z / math.sqrt(2)))
        out[q] = dict(mean_difference=round(mean, 4), true_spread_over_the_starts=round(true, 4), spread_of_one_pair=round(float(x.std()), 4), starts_where_it_is_better=round(.5 * (1 + math.erf(z / math.sqrt(2))), 3), gain_of_a_perfect_choice_between_the_two=round(gain, 4))
    f = lambda k: round(sum(k(l) for l in L[-last:]) / last, 4)
    out['chosen - always none'] = f(lambda l: l['choice']['reward_of_the_chosen_kind'] - l['choice']['reward_of_each_kind_for_all'][0])
    out['rounds'], out['starts'] = last, len(R)
    return out


def summary():
    """The evaluations side by side: motions of each kind new / before, the choice, E2, one figure."""
    L, M = ([json.loads(l) for l in open(HERE / f'results/actor/{q}/log.jsonl')] for q in ('split', 'main'))
    M = M[:len(L)]
    names = [f'K{u}_{q}' for u in END for q in SETS if q != 'draw'] + ['M25_mode', 'M25_E1', 'M49_mode', 'M49_E1', 'O49_split', 'O49_k1', 'O49_k2']
    T = {q: table(q) for q in names}
    O, sd = {q: v[1] for q, v in T.items()}, M5.side_of(torch.load(HERE / 'cache/cand_K49_mode.pt', weights_only=False)['scene'])
    masks = dict(all=sd >= 0, **{q: sd == i for i, q in enumerate(SIDES)})
    d = lambda a, b: {q: {k: V.ci((O[a][k] - O[b][k])[m]) for k in KEYS} for q, m in masks.items()}
    # the three representatives of each start: taken by E2 (as online), and by the search itself (nobody can)
    three = {}
    for q, v in dict(new=('K49_k0', 'K49_k1', 'K49_k2'), before=('M49_mode', 'O49_k1', 'O49_k2')).items():
        z = [torch.load(HERE / f'cache/cand_{n}.pt', weights_only=False) for n in v]
        i, G = torch.stack([torch.where(c['some'], c['p_whole'], -1.) for c in z]).argmax(0), {k: torch.stack([O[n][k] for n in v]) for k in KEYS}
        three[q] = {s: dict(taken_by_E2={k: V.ci(G[k][i, torch.arange(len(i))][m]) for k in KEYS}, best_known_only_after_the_search={k: V.ci(G[k].amax(0)[m]) for k in KEYS}, kinds_taken_by_E2=torch.bincount(i[m], minlength=3).tolist(), taken_by_E2_minus_own_choice={k: V.ci((G[k][i, torch.arange(len(i))] - O['K49_mode' if q == 'new' else 'M49_mode'][k])[m]) for k in KEYS}) for s, m in masks.items()}
    # the own choice is one of the three representatives, so the same motion went twice through physics and search: how often do they disagree?
    twice = {}
    for u in END:
        k = torch.load(HERE / f'cache/cand_K{u}_mode.pt', weights_only=False)['kind']
        twice[u] = {q: int((O[f'K{u}_mode'][q] != torch.stack([O[f'K{u}_k{h}'][q] for h in range(3)])[k, torch.arange(len(k))]).sum()) for q in KEYS}
    # starts where none of the three representatives has a whole-body motion: is one known among the 8 best of 4,096 random ones (stage 1)?
    import stage1 as S1
    pool = S1.outcome('T_N1', torch.load(HERE / 'cache/cand_T_N1.pt', weights_only=False)['some'])[0]['whole'].amax(0) > 0
    none = torch.stack([O[f'K49_k{h}']['whole'] for h in range(3)]).amax(0) == 0
    run = lambda h: round(sum(l['motions'] * l['kinds'][h] for l in M))
    out = dict(note='128 development starts, one motion per start, 1 seed, shares with 95 %. whole: kinematic and geometric search, "not found" is not "impossible". before: main5.py after the same number of motions of the same starts. O49: that policy made to use the kind',
               shares={q: {k: v[0][k] for k in KEYS} for q, v in T.items()}, by_side={q: {s: {k: round(float(v[1][k][m].mean()), 3) for k in KEYS} for s, m in masks.items()} for q, v in T.items()},
               paired={f'{a} - {b}': d(a, b) for a, b in (('K49_mode', 'M49_mode'), ('K49_E1', 'M49_E1'), ('K49_split', 'O49_split'), ('K49_k0', 'M49_mode'), ('K49_k1', 'O49_k1'), ('K49_k2', 'O49_k2'), ('K49_mode', 'K49_k0'), ('K49_k0', 'K25_k0'), ('K49_k1', 'K25_k1'), ('K49_k2', 'K25_k2'))},
               three_representatives=three, same_motion_twice_disagrees_of_128=twice, none_of_the_three={q: dict(starts=int((none & m).sum()), known_among_the_8_best_of_4096_random=int((none & m & pool).sum())) for q, m in masks.items()}, E2={q: v[0].get('E2_wrong_promises_at_05') for q, v in T.items()}, E2_said_found={q: (v[0]['E2_against_the_search']['said'], v[0]['E2_against_the_search']['found']) for q, v in T.items()},
               motions_learned_from=dict(new=[sum(l['motions'] for l in L) * a // A.GROUP for a in A.ALLOT], before=[run(h) for h in range(3)]),
               steps_per_update=dict(new=round(sum(l['update_']['steps'] for l in L) / len(L), 1), before=round(sum(l['update_']['steps'] for l in M) / len(M), 1)), kl_per_update_of_the_kinds=[round(sum(l['update_']['kl'][h] for l in L) / len(L), 4) for h in range(3)],
               choice=worth_of_choosing(L), time=dict(training_minutes=round(sum(l['seconds_plans'] + l['seconds_physics'] + l['seconds_rest'] for l in L) / 60, 1), before_minutes=round(sum(l['seconds_plans'] + l['seconds_physics'] + l['seconds_rest'] for l in M) / 60, 1)))
    json.dump(out, open(OUT / 'summary.json', 'w'), indent=1)
    print(json.dumps({k: out[k] for k in ('motions_learned_from', 'steps_per_update', 'kl_per_update_of_the_kinds', 'choice', 'time', 'E2', 'E2_said_found')}))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    C3, N = ('#2a78d6', '#1baf7a', '#eb6834'), '#6b7280'
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.6))
    n, lab = [l['motions'] * (i + 1) / 1000 for i, l in enumerate(L)], ('no via', '1 via', '2 vias')
    for z, k, t in ((ax[0, 0], 'reward', 'Training: mean reward per motion'), (ax[0, 1], 'grasp_no_stop', 'Training: grasp, gripper does not stop'), (ax[0, 2], 'whole_probability', 'Training: whole body exists (E2, predicted)')):
        for h in range(3):
            z.plot(n, [l['by_kind'][str(h)][k] for l in L], color=C3[h], lw=2, label=lab[h])
        z.plot(n, [l[k] for l in M], color=N, lw=1.5, ls='--', label='before: all motions, joint update')
        z.set_title(t), z.set_xlabel('motions learned from [thousand]'), z.set_ylim(0, None), z.legend(frameon=False, fontsize=8, loc='lower right')
    ax[0, 2].set_ylim(0, .6), ax[0, 2].legend(frameon=False, fontsize=8, loc='upper left')

    def bars(z, groups, series, k, m, title):
        w = .8 / len(series)
        for j, (l_, c_, v) in enumerate(series):
            y = [V.ci(O[q][k][m]) for q in v]
            x = [i + (j - (len(series) - 1) / 2) * w for i in range(len(v))]
            z.bar(x, [a[0] for a in y], w * .92, color=c_, label=l_), z.errorbar(x, [a[0] for a in y], [a[1] for a in y], fmt='none', ecolor='#374151', elinewidth=1)
            for i, a in zip(x, y):
                z.text(i, .015, f'{100 * a[0]:.0f}', ha='center', fontsize=8, color='white')
        z.set_xticks(range(len(groups)), groups, fontsize=8), z.set_title(title), z.set_ylim(0, 1.02), z.legend(frameon=False, fontsize=8, loc='upper right')
    rows = (('before', N, ('M49_mode', 'O49_k1', 'O49_k2', 'M49_mode', 'M49_E1', 'O49_split')), ('motions allotted to every kind', C3[0], ('K49_k0', 'K49_k1', 'K49_k2', 'K49_mode', 'K49_E1', 'K49_split')))
    g = ('no via', '1 via', '2 vias', 'own\nchoice', '8 drawn\n+ E1', '3/3/2\n+ E1')
    bars(ax[1, 0], g, rows, 'whole', masks['all'], 'After 200,704: whole body found, 128 starts [%]')
    bars(ax[1, 1], g, rows, 'good', masks['all'], 'Grasp + no stop + whole body, 128 starts [%]')
    bars(ax[1, 2], g, rows, 'whole', masks['behind'], 'Whole body found, 29 starts behind [%]')
    for z in ax.flat:
        z.spines[['top', 'right']].set_visible(False), z.grid(alpha=.25, axis='y'), z.set_axisbelow(True)
    fig.tight_layout(), fig.savefig(HERE / 'figures/actor_split.png', dpi=130)


if __name__ == '__main__':
    w = sys.argv[1]
    if w == 'old':
        cands(int(sys.argv[2]), old=True)
    else:
        {k: globals()[k] for k in ('train', 'cands', 'judge', 'summary') if k in globals()}[w](*sys.argv[2:])
