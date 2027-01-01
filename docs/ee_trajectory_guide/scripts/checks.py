"""本文の式と実装の照合。学習・物理は行わない（1回分のPPO更新の計算だけを、保存済みの方策と収集データからメモリ上でやり直し、記録と比べる。結果の重みは保存しない）。
python checks.py -> figures/data/checks.json"""
import math

import torch

from common import *                                                         # noqa: F403
import guide_math as GM
from trace import low_of, one
from ee_field_rl import config as F, estimate as ES, outline as OL, place as PL, policy as PO, shortcut as SC, trajectory as T
from ee_geometry_rl import config as K
import actor5 as A
import train5 as T5
from ee_geometry_rl import train as TR

DEV, out = F.DEV, {}


def say(k, v):
    out[k] = v
    print(k, json.dumps(plain(v), ensure_ascii=False)[:600], flush=True)


def starts(u):
    pool = torch.load(K.OLD_CACHE / 'main_starts_0.pt', weights_only=False)
    return PL.mixed(T5.ready(pool[u]), F.VARIANTS['V8']['place'], u)


def curves(n=120):
    """式の参照実装と trajectory.plans：経由点 0、1、2個、行動は方策から引いたもの（未学習 u0 と学習後 u25）。"""
    worst, same, tot, fine = dict(p=0., v=0., a=0., j=0.), 0, 0, 0
    kinds = [0, 0, 0]
    far, jump = [], 0.
    for name in ('n3_V8_u0', 'n3_V8_u25'):
        actor, form = ES.load(name=name)
        s = starts(3)
        s = {k: v[:n] if torch.is_tensor(v) and v.dim() and len(v) == 512 else v for k, v in s.items()}
        g = torch.Generator(device=DEV).manual_seed(5)
        with torch.no_grad():
            k, _, x = actor.draw(T.observe(s), g)
            if name.endswith('u25'):
                k = torch.arange(n, device=DEV) % 3
            P = T.plans(s, k, x, form)
        for i in range(n):
            q = GM.plan(one(s, i), int(k[i]), x[i].double().cpu().numpy(), low_of(s))
            tot += 1
            kinds[int(k[i])] += 1
            agree = q['fine'] == bool(P['fine'][i])
            same += agree
            if agree and q['fine']:
                fine += 1
                m = min(q['ticks'], int(P['ticks'][i]))
                E = abs(q['R'] - 0)[:, :m] * 0
                for a in range(4):
                    E[a] = abs(q['R'][a][:m] - P['R'][a][i, :m].double().cpu().numpy())
                edges = np.concatenate((q['curve'].t, q['pitch'].t0, q['pitch'].t1))
                near = (abs(q['t'][:m, None] - edges).min(1) < 1e-4)[:, None]    # 刻みが節点にちょうど重なると、丸めで左右どちらのジャークかが変わる
                d = {u: float((E[a] * (~near if u == 'j' else 1)).max()) for a, u in enumerate('pvaj')}
                jump = max(jump, float((E[3] * near).max()))
                if d['p'] > 1e-3:
                    far.append((name, i, int(k[i]), d['p'], q['ticks'], int(P['ticks'][i])))
                    continue
                worst = {u: max(worst[u], d[u]) for u in d}
    say('curves', dict(actions=tot, kinds=kinds, same_decision=same, compared=fine, largest_difference=worst, jerk_exactly_at_a_knot=jump, other_choice_of_a_time_factor=far))


def observations():
    s = starts(7)
    o = T.observe(s).double().cpu().numpy()
    say('observations', dict(starts=512, largest_difference=max(float(abs(GM.observe(one(s, i))[0] - o[i]).max()) for i in range(0, 512, 4))))


def quintic_facts():
    r = np.random.default_rng(0)
    e = []
    for _ in range(200):
        a = r.normal(size=(6, 5))
        t = r.uniform(.3, 3)
        c = GM.quintic(*a, t)
        p = GM.poly(c, [0, t])
        e.append(max(abs(p[0][0] - a[0]).max(), abs(p[1][0] - a[1]).max(), abs(p[2][0] - a[2]).max(), abs(p[0][1] - a[3]).max(), abs(p[1][1] - a[4]).max(), abs(p[2][1] - a[5]).max()))
    # ジャークの2乗の積分：式と数値積分
    c, T_ = GM.quintic(*r.normal(size=(6, 5)), 1.7), 1.7
    t = np.linspace(0, T_, 200001)
    num = np.trapezoid(GM.poly(c, t)[3] ** 2, t, axis=0)
    # 連続なジャークの加速度は、ジャークの2乗の積分を最小にする（少しずらすと必ず増える）
    P, V, a0, T3 = r.normal(size=(4, 5)), r.normal(size=(4, 5)), r.normal(size=5), np.array([.8, 1.1, .9])
    a = GM.inner_accelerations(P, V, a0, 0 * a0, T3)
    J = lambda a: sum(GM.jerk2(GM.quintic(P[k], V[k], a[k], P[k + 1], V[k + 1], a[k + 1], T3[k]), T3[k]).sum() for k in range(3))
    more = []
    for _ in range(200):
        b = a.copy()
        b[1:3] += .1 * r.normal(size=(2, 5))
        more.append(J(b) - J(a))
    jump = max(abs(GM.poly(GM.quintic(P[k], V[k], a[k], P[k + 1], V[k + 1], a[k + 1], T3[k]), [T3[k]])[3] - GM.poly(GM.quintic(P[k + 1], V[k + 1], a[k + 1], P[k + 2], V[k + 2], a[k + 2], T3[k + 1]), [0.])[3]).max() for k in range(2))
    say('quintic', dict(largest_boundary_error=max(e), jerk2_formula_minus_numeric=float(abs(GM.jerk2(c, T_) - num).max() / num.max()), least_increase_of_the_integral_when_the_accelerations_are_moved=min(more), largest_jump_of_the_jerk=float(jump)))


def distribution():
    """log π、エントロピー、KL を、確率密度の定義（torch.distributions）から計算して比べる。"""
    a0, _ = ES.load(name='n3_V8_u20')
    a1, _ = ES.load(name='n3_V8_u25')
    s = starts(20)
    o = T.observe(s)
    with torch.no_grad():
        d, e = a0.dist(o), a1.dist(o)
        k, c, x = a0.draw(o, torch.Generator(device=DEV).manual_seed(1))
        i = torch.arange(512, device=DEV)
        use = a0.use[k]
        N = torch.distributions.Normal
        n0, n1 = N(d['mean'][i, k, 0], d['log_std'][i, k, 0].exp()), N(e['mean'][i, k, 0], e['log_std'][i, k, 0].exp())
        lp = d['kind'][i, k] + (n0.log_prob(x) * use).sum(1)
        H = torch.distributions.Categorical(logits=d['kind']).entropy()
        kl = torch.distributions.kl_divergence(torch.distributions.Categorical(logits=d['kind']), torch.distributions.Categorical(logits=e['kind']))
        for q in range(3):
            kl = kl + d['kind'][:, q].exp() * (torch.distributions.kl_divergence(N(d['mean'][:, q, 0], d['log_std'][:, q, 0].exp()), N(e['mean'][:, q, 0], e['log_std'][:, q, 0].exp())) * a0.use[q]).sum(1)
        full = d['kind'][i, k] + n0.log_prob(x).sum(1)
        full1 = e['kind'][i, k] + n1.log_prob(x).sum(1)
        ratio = a1.log_prob(e, k, c, x) - a0.log_prob(d, k, c, x)
        say('distribution', dict(log_prob=float((lp - a0.log_prob(d, k, c, x)).abs().max()), entropy_choice=float((H - a0.head.entropies(d)[0]).abs().max()), kl=float((kl - a0.kl(d, e)[0]).abs().max()),
                                 unused_numbers_in_the_log_ratio_u20_u25=dict(median_with_mask=float(ratio.median()), sd_with_mask=float(ratio.std()), sd_if_the_unused_were_counted=float((full1 - full).std()))))


def one_update(u=20):
    """保存済みの方策 u20 と、それが集めた21回目の収集（20.pt）から、更新を1回だけ計算し直す。記録（log.jsonl）のKL・歩数と比べ、1条件の8本の ratio を書き出す。"""
    f = torch.load(CACHE / f'n3_V8_u{u}.pt', map_location=DEV, weights_only=False)
    z = torch.load(CACHE / f'n3_rounds/{u}.pt', map_location='cpu', weights_only=False)['rounds']['V8']
    actor, form = PO.load(f)
    opt = torch.optim.Adam(actor.parameters(), K.PPO['lr'])
    opt.load_state_dict(f['opt'])
    gen = torch.Generator(device=DEV)
    gen.set_state(z['gen'].cpu())
    s = TR.tiled(starts(u), K.STARTS)
    o = T.observe(s)
    k, c, x, r = (z[q].to(DEV) for q in ('kind', 'part_of_the_mixture', 'action', 'r'))
    with torch.no_grad():
        old = {h: v.clone() for h, v in actor.dist(o).items()}
        lp0 = actor.log_prob(old, k, c, x)
    R = r.view(-1, 8)
    adv = A.advantage(R)
    a = adv.reshape(-1)
    print('KL of every step is measured inside update(); logged:')
    res = A.update(actor, opt, o, k, c, x, a, gen=gen, **{h: v for h, v in K.PPO.items() if h != 'lr'})
    log = [json.loads(q) for q in open(RESULTS / 'n3_V8/log.jsonl')][u]
    with torch.no_grad():
        new = actor.dist(o)
        lp1 = actor.log_prob(new, k, c, x)
    ratio = (lp1 - lp0).exp()
    say('one_update', dict(update=u, calculated={h: float(v) for h, v in res.items()}, logged=log['update_'], spread_of_the_advantage=float(a.std())))
    # 例にする開始条件：8本の中に失敗が1〜3本あり、全て計画が成立し、報酬の幅が中央値に近いもの
    got, fine = z['judged']['held_after'].bool().view(-1, 8), z['fine'].view(-1, 8)
    ok = fine.all(1) & (got.sum(1) >= 5) & (got.sum(1) <= 7)
    w = (R.max(1).values - R.min(1).values).cpu()
    i = torch.where(ok, (w - w[ok].median()).abs(), 9.).argmin().item()
    m = slice(8 * i, 8 * i + 8)
    wrong = adv[i] * 7 / 8                                                   # 自分を含む平均を引いた場合
    put('eight', dict(update=u, start=i, kind=k[m], reward=R[i], advantage=adv[i], mean=R[i].mean(), with_itself=wrong, scaled=a[m] / a.std(), std=a.std(), lp_old=lp0[m], lp_new=lp1[m], ratio=ratio[m], parts={h: v[m] for h, v in z['part'].items()}, held=z['judged']['held_after'][m], why=z['judged']['why'][m],
                      slowest=torch.stack([torch.nan_to_num(z['judged'][f'low_{q}'][m], nan=99.) for q in ('grasp', 'board', 'way')]).amin(0), alpha=z['alpha'][m], seconds=z['ticks'][m] * .01, number_of_starts_with_all_equal=dict(all=int((got.all(1)).sum()), none=int((~got).all(1).sum()), of=512),
                      obj=s['obj'][m][0], p0=s['p0'][m][0], centre=s['centre'][m][0], tyaw=s['tyaw'][m][0], half=s['half'][m][0], region=s['region'][m][0], v_max=s['v_max'][m][0], ratio_all=dict(q=[.01, .05, .25, .5, .75, .95, .99], v=ratio.quantile(torch.tensor([.01, .05, .25, .5, .75, .95, .99], device=DEV))), mean_old=old['mean'][8 * i, int(k[8 * i]), 0], mean_new=new['mean'][8 * i, int(k[8 * i]), 0], std_old=old['log_std'][0, 0, 0].exp(), std_new=new['log_std'][0, 0, 0].exp(), x=x[8 * i], use=actor.use[int(k[8 * i])].int()))
    with torch.no_grad():
        P = T.plans({h: v[m] if torch.is_tensor(v) and v.dim() and len(v) == 4096 else v for h, v in s.items()}, k[m], x[m], form)
    put('eight_ways', dict(ways=[P['R'][0][b, :int(P['ticks'][b]):3, :4].cpu().numpy().round(4) for b in range(8)], tg=P['tg']))
    # 平均の性質：8本の Advantage の和は0
    say('advantage', dict(largest_sum_over_eight=float(adv.sum(1).abs().max()), direct=float((adv[i, 0] - (R[i, 0] - R[i, 1:].mean())).abs())))


def reward_sum(u=20):
    z = torch.load(CACHE / f'n3_rounds/{u}.pt', map_location='cpu', weights_only=False)['rounds']['V8']
    j, W = z['judged'], K.W
    f = z['fine']
    sat = lambda v, h: v / (v + h)
    way = torch.stack([torch.nan_to_num(j[f'low_{q}'], nan=99.) for q in ('grasp', 'board', 'way')]).amin(0)
    way = torch.where((j['exit'] >= 0) & (j['gap'] <= 10), way, 0.)
    got = j['held_after'].float()
    R = 1.1 * got + .5 * got * (j['turn'] <= 90) * (way / .5).clamp(0, 1) - .4 * sat(z['geo']['rear'], 1.) - .1 * sat(z['geo']['back_approach'] + z['geo']['back_grasp'], .5) - .1 * sat(j['jerk'], 50.) - .05 * sat(j['jerk_yaw'] + j['jerk_pitch'], 25.) - .01 * z['ticks'] * .01 \
        - .3 * ((j['why'] == 1) | (j['contact'] > 2)) - .2 * (j['why'] == 2)
    x = -5 * z['part']['deep']                                               # 式(10.8)の費用は保存済みの項から（道のりは shortcut.measure で別に確認）
    R = torch.where(f, R - .2 * x, -1.51)
    s = TR.tiled(starts(u), K.STARTS)
    with torch.no_grad():
        P = T.plans(s, z['kind'].to(DEV), z['action'].to(DEV), F.FREE | dict(LEAVE='single'))
        w = SC.measure(P, OL.rectangle(s), s, whole=True)
    pay = (w['saved'] + w['before'] + w['behind']).cpu()
    say('reward', dict(motions=4096, largest_difference=float((R - z['r']).abs().max()), cost_of_ways=float((torch.where(f, pay / (pay + .3), 0.) - x).abs().max()), worst=K.WORST, replanned_equals_stored_ticks=float((P['ticks'].cpu() == z['ticks']).float().mean())))


if __name__ == '__main__':
    quintic_facts(), observations(), distribution(), reward_sum(), one_update(), curves()
    put('checks', out)
