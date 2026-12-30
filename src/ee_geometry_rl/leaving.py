"""Is it the way the leaving is described, the exit that is given, or the signal of the learning? (rules, fixed before: knowledge/tasks/ee_geometry_rl.md, 13). Plans and stored motions only: no training, no simulator, no whole-body search; nothing that exists is changed.

  python -m ee_geometry_rl.leaving knots | exits | states | signal | shape | apart     -> results/leaving/<name>.json"""
import json
import sys

import torch

from . import config as K
from . import evaluate as E
from . import geometry as G
from . import trajectory as T

import actor5 as A
import main5 as M5
import train5 as T5

DEV, SIDES, M = K.DEV, M5.SIDES, T.M
LEAVE = [*range(2 * M.VIA, T.G0), *range(T.E0, M.SIZE)]                      # numbers of the via state of the leaving and of the exit
OUT = K.RESULTS / 'leaving'
r4 = lambda v: round(float(v), 4)
q3 = lambda v: [r4(x) for x in v.float().quantile(torch.tensor([.5, .9, .99], device=v.device))] if len(v) else None
C1 = lambda c, w='leaving': K.W['rear'] * c[f'rear_{w}'] / (c[f'rear_{w}'] + 1) + K.W['deep'] * c[f'deep_{w}'] / (c[f'deep_{w}'] + 1)


def starts():
    s = T5.ready(torch.load(K.OLD_CACHE / 'starts_T.pt', weights_only=False))
    return s, M5.side_of(s)


def write(name, out):
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / f'{name}.json', 'w'), indent=1)
    for k, v in out.items():
        print(k), [print('   ', a, json.dumps(b)) for a, b in v.items()] if isinstance(v, dict) else print('   ', v)


def knots(draws=128):
    """1: what else changes when only the leaving is drawn again?"""
    s, sd = starts()
    a, g, out = E.policy('g1', '25'), torch.Generator(device=DEV).manual_seed(0), {}
    with torch.no_grad():
        o = T.observe(s)
        for h in range(3):
            k = torch.full((128,), h, device=DEV)
            x = a.dist(o)['mean'][torch.arange(128, device=DEV), k, 0]
            for how in ('policy', 'even'):
                D = {q: [] for q in ('place_mm', 'speed', 'acceleration', 'yaw_deg', 'time_s', 'acceleration_at_the_grasp', 'jerk_before', 'jerk_before_base', 'speed_at_the_grasp', 'fine', 'rear', 'deep')}
                P0 = T.plans(s, k, x)
                t0 = (P0['tg'] * 100).round().long()
                for _ in range(draws // 16):
                    i = torch.arange(128, device=DEV).repeat(16)
                    y, std = x[i].clone(), a.head.log_std[0].exp()
                    new = 2 * torch.rand(len(i), M.SIZE, device=DEV, generator=g) - 1 if how == 'even' else x[i] + std * torch.randn(len(i), M.SIZE, device=DEV, generator=g)
                    y[:, LEAVE] = new[:, LEAVE]
                    q = T.C.tile(s, i)
                    P = T.plans(q, k[i], y)
                    c = G.costs(P, q)
                    n = min(P['R'][0].shape[1], P0['R'][0].shape[1])
                    both = P['fine'] & P0['fine'][i]
                    # at the same time after the start, as long as both have not reached the grasp
                    on = (torch.arange(n, device=DEV)[None] < torch.minimum((P['tg'] * 100).long(), t0[i])[:, None])
                    d = [(u[:, :n] - w[i, :n]) * on[..., None] for u, w in zip(P['R'][:3], P0['R'][:3])]
                    r, tg = torch.arange(len(i), device=DEV), (P['tg'] * 100).round().long().clamp_max(P['R'][0].shape[1] - 1)
                    jerk = lambda Q, w: ((Q['R'][3][w][..., :3].square().sum(-1)) * (torch.arange(Q['R'][3].shape[1], device=DEV)[None] < (Q['tg'][w] * 100)[:, None])).sum(1) * .01
                    for q_, v in dict(place_mm=1000 * d[0][..., :3].norm(dim=-1).amax(1), speed=d[1][..., :3].norm(dim=-1).amax(1), acceleration=d[2][..., :3].norm(dim=-1).amax(1), yaw_deg=torch.rad2deg(d[0][..., 3].abs().amax(1)), time_s=(P['tg'] - P0['tg'][i]).abs(), acceleration_at_the_grasp=(P['R'][2][r, tg, :3] - P0['R'][2][i, t0[i].clamp_max(P0['R'][2].shape[1] - 1), :3]).norm(dim=-1),
                                      jerk_before=jerk(P, slice(None)), jerk_before_base=jerk(P0, i), speed_at_the_grasp=(P['R'][1][r, tg, :2].norm(dim=-1) - P0['R'][1][i, t0[i].clamp_max(P0['R'][1].shape[1] - 1), :2].norm(dim=-1)).abs(), rear=c['rear_leaving'], deep=c['deep_leaving']).items():
                        D[q_].append(v[both])
                    D['fine'].append(P['fine'].float())
                D = {q_: torch.cat(v) for q_, v in D.items()}
                out[f'{h} via, leaving drawn {how}'] = {f'largest change before the grasp, {q_} (50, 90, 99 %)' if q_ in ('place_mm', 'speed', 'acceleration', 'yaw_deg') else f'change, {q_} (50, 90, 99 %)': q3(D[q_]) for q_ in ('place_mm', 'speed', 'acceleration', 'yaw_deg', 'time_s', 'acceleration_at_the_grasp', 'speed_at_the_grasp')} | dict(share_with_another_time_of_the_grasp=r4((D['time_s'] > .005).float().mean()), jerk_of_the_approach=dict(base=q3(D['jerk_before_base']), new=q3(D['jerk_before']), relative_change=q3((D['jerk_before'] / D['jerk_before_base'].clamp_min(1e-3) - 1).abs())), within_the_limits=r4(D['fine'].mean()), base_within_the_limits=r4(P0['fine'].float().mean()), rear_of_the_leaving=q3(D['rear']), deep_of_the_leaving=q3(D['deep']))
    write('knots', out)


def exits(draws=512):
    """2: the given exit against a free one, from the same grasp."""
    s, sd = starts()
    a, out = E.policy('g1', '25'), {}
    n = s['edge_n'] / s['edge_n'].norm(dim=1, keepdim=True)
    with torch.no_grad():
        k, _, x = a.most_likely(T.observe(s))
        way = torch.nn.functional.normalize(s['region'] - s['obj'][:, :2], dim=1)
        away = torch.rad2deg(torch.acos((way * n).sum(1).clamp(-1, 1)))          # 0: the exit lies straight out over the nearest edge
        grasp0, keep = T.plans(s, k, x)['grasp'], {}
        for ex in ('task', 'free'):
            K.EXIT, g, R = ex, torch.Generator(device=DEV).manual_seed(1), []
            for _ in range(draws // 32):
                i = torch.arange(128, device=DEV).repeat(32)
                y = x[i].clone()
                y[:, LEAVE] = (2 * torch.rand(len(i), M.SIZE, device=DEV, generator=g) - 1)[:, LEAVE]
                q = T.C.tile(s, i)
                P = T.plans(q, k[i], y)
                assert float((P['grasp'] - grasp0[i])[..., :3].abs().max()) < 1e-5, 'another grasp'
                c = G.costs(P, q)
                t = torch.arange(P['R'][3].shape[1], device=DEV)[None]
                late = (t >= (P['tg'] * 100)[:, None]) & (t < P['ticks'][:, None])
                J = [(P['R'][3][..., w].square().sum(-1) * late).sum(1) * .01 for w in (slice(0, 3), slice(3, 4))]
                R.append(torch.stack((P['fine'].float(), c['rear_leaving'], c['deep_leaving'], P['ticks'] * .01 - P['tg'], *J, c['over_behind'], c['back_leaving']), 1).view(32, 128, -1))
            keep[ex] = torch.cat(R)
        K.EXIT = 'task'
    names = ('fine', 'rear_leaving', 'deep_leaving', 'seconds_of_the_leaving', 'jerk_level', 'jerk_yaw', 'way_over_the_board_m', 'back_leaving')
    good = {e: (v[..., 0] > 0) & (v[..., 1] < .1) & (v[..., 2] < .1) for e, v in keep.items()}
    masks = dict(all=sd >= 0, **{h: sd == j for j, h in enumerate(SIDES)}) | {'given exit straight out (< 60 deg)': away < 60, 'given exit along the edge (60 .. 120)': (away >= 60) & (away < 120), 'given exit on the other side of the board (>= 120)': away >= 120}
    for h, m in masks.items():
        out[h] = dict(starts=int(m.sum()))
        for e, v in keep.items():
            f = v[:, m, 0] > 0
            out[h][e] = {q: r4(v[:, m, j][f].median()) if j else r4(f.float().mean()) for j, q in enumerate(names)} | dict(good_leaving=r4(good[e][:, m].float().mean()), starts_where_over_1_percent_are_good=r4((good[e][:, m].float().mean(0) > .01).float().mean()), starts_where_over_10_percent_are_good=r4((good[e][:, m].float().mean(0) > .1).float().mean()))
        d = (good['free'].float().mean(0) - good['task'].float().mean(0))[m]
        b = d[torch.randint(len(d), (4000, len(d)), device=DEV, generator=torch.Generator(device=DEV).manual_seed(0))].mean(1).quantile(torch.tensor([.025, .975], device=DEV))
        out[h]['good, free minus given'] = [r4(d.mean()), *[r4(z) for z in b]]
    write('exits', out)


def states(grasps=16, leaves=64):
    """2': the same numbers of the leaving behind another grasp of the same start: still good?"""
    s, sd = starts()
    a, out = E.policy('g1', '25'), {}
    with torch.no_grad():
        d = a.dist(T.observe(s))
        for ex in ('task', 'free'):
            K.EXIT, g = ex, torch.Generator(device=DEV).manual_seed(2)
            z = torch.arange(128, device=DEV).repeat_interleave(grasps)
            k, _, x = a.head.draw({q: v[z] for q, v in d.items()}, g)
            y = 2 * torch.rand(128, leaves, M.SIZE, device=DEV, generator=g) - 1                   # evenly: the same for every grasp of a start
            V, F, W = [], [], []
            for l in range(leaves):
                w = x.clone()
                w[:, LEAVE] = y[z, l][:, LEAVE]
                q = T.C.tile(s, z)
                P = T.plans(q, k, w)
                V.append(C1(G.costs(P, q)).view(128, grasps)), F.append(P['fine'].view(128, grasps)), W.append(P['grasp'][:, 3].view(128, grasps))
            V, F = torch.stack(V, 2), torch.stack(F, 2)                              # [start, grasp, leaving]
            ok = F.all(2)                                                            # grasps for which every leaving could be planned are compared
            use = F.float().mean((1, 2)) > .5
            V = torch.where(F, V, torch.nan)
            m = V.nanmean((1, 2), keepdim=True)
            by_g, by_l = V.nanmean(2, keepdim=True) - m, V.nanmean(1, keepdim=True) - m
            rest = V - m - by_g - by_l
            parts = {q: float(torch.nan_to_num(v.square().expand_as(V) * F)[use].sum()) for q, v in dict(grasp=by_g, leaving=by_l, together=rest).items()}
            tot = sum(parts.values())
            # one leaving for all grasps of a start against the best one for each grasp. Chosen on half of the draws? costs are exact, no noise: no split needed
            U = torch.where(F, V, torch.tensor(K.W['rear'] + K.W['deep'], device=DEV))
            common, own, mean = U.mean(1).amin(1), U.amin(2).mean(1), U.mean((1, 2))
            good = lambda v: (v < .02).float().mean()
            best = U.mean(1).argmin(1)
            hit = U.gather(2, best[:, None, None].expand(-1, grasps, 1))[..., 0]
            yaw = torch.rad2deg(torch.stack(W, 2)[..., 0])
            out[f'exit {ex}'] = dict(share_of_the_spread={q: r4(v / tot) for q, v in parts.items()}, mean_cost=dict(drawn_evenly=r4(mean.mean()), best_common_leaving_of_the_start=r4(common.mean()), best_leaving_for_each_grasp=r4(own.mean())), grasps_with_a_cost_below_002=dict(common=r4(good(hit)), own=r4(good(U.amin(2)))), spread_of_the_grasp_heading_within_a_start_deg=r4(torch.rad2deg((-2 * torch.log(torch.stack((torch.cos(torch.deg2rad(yaw)), torch.sin(torch.deg2rad(yaw))), -1).mean(1).norm(dim=-1).clamp(1e-6, 1))).sqrt()).median()),
                                     by_side={h: dict(common=r4(common[sd == j].mean()), own=r4(own[sd == j].mean()), drawn=r4(mean[sd == j].mean())) for j, h in enumerate(SIDES)})
        K.EXIT = 'task'
        # what the policy does now: its own leaving behind its own grasps
        g = torch.Generator(device=DEV).manual_seed(3)
        z = torch.arange(128, device=DEV).repeat_interleave(64)
        k, _, x = a.head.draw({q: v[z] for q, v in d.items()}, g)
        q = T.C.tile(s, z)
        P = T.plans(q, k, x)
        out['policy after 25, as drawn (exit task)'] = dict(cost=r4(C1(G.costs(P, q))[P['fine']].mean()), below_002=r4((C1(G.costs(P, q))[P['fine']] < .02).float().mean()))
    write('states', out)


def signal(halves=200):
    """3: gradient for the numbers of the leaving with three ways to give credit. The 4,096 motions of the first round of the check with their own physics; weights of the reward as they are now. No update."""
    K.LEAVING = 'relative'                                                   # as those motions were planned
    c = torch.load(K.CACHE / 'cand_check_0.pt', map_location=DEV, weights_only=False)
    a, W = E.policy('check', 0), K.W
    s = c['scene'] | {q: v for q, v in T.C.starts('starts_T').items() if q in ('low', 'ir_x', 'X')}
    s['room'] = c['scene']['room']
    k, x, j, fine = c['kind'], c['action'], c['judged'], c['fine']
    o = T.observe(s)
    with torch.no_grad():
        P = T.plans(s, k, x)
        assert torch.equal(P['fine'], fine) and float((P['R'][0][:, :1200] - c['motion']['pref'][:, :1200]).abs().max()) < 1e-3, 'not the stored motions'
        geo, d = G.costs(P, s), a.dist(o)
    from .reward import reward
    r, part = reward(j, P, geo)
    row, use = torch.arange(4096, device=DEV), a.use[k][:, LEAVE].float()
    mu, sg = d['mean'][row, k, 0][:, LEAVE], d['log_std'][row, k, 0].exp()[:, LEAVE]
    score = (x[:, LEAVE] - mu) / sg * use                                     # d log pi / d (mean / std): each number in units of its own spread
    held = j['held_once'].bool() & fine
    late = lambda q: -W[q] * geo[f'{q}_leaving'] / (geo[f'{q}_leaving'] + W[f'{q}_half']) * fine
    other = lambda v: v - (v.view(-1, 8).sum(1, keepdim=True) - v.view(-1, 8)).div(7).view(-1)
    # differences only among those of a start that held the object once
    n = held.view(-1, 8).float().sum(1, keepdim=True).expand(-1, 8).reshape(-1)

    def among(v):
        t = (v * held).view(-1, 8).sum(1, keepdim=True).expand(-1, 8).reshape(-1)
        return torch.where(held & (n > 1), v - (t - v) / (n - 1).clamp_min(1), 0.)
    after = part['grasp'] + part['flow'] + part['table']
    shape = late('rear') + late('deep') + part['jerk'] + part['yaw'] + part['time'] + part['not_allowed']
    Z = {'S0 one reward for all': other(r), 'S1 behind the first hold': other(shape) + among(after), 'S2 without grasp and speed': other(shape) + among(part['table'])}
    left_out = {'S1 leaves out: what happens before the first hold, costs of the approach': Z['S0 one reward for all'] - Z['S1 behind the first hold'], 'S2 leaves out also: grasp kept, no stop': Z['S1 behind the first hold'] - Z['S2 without grasp and speed']}
    # direction that lowers the costs of the leaving: 64 plans for each of the 512 starts, no physics
    with torch.no_grad():
        first = torch.arange(0, 4096, 8, device=DEV)
        ds, g, G_ = {q: v[first] for q, v in d.items()}, torch.Generator(device=DEV).manual_seed(4), []
        for _ in range(64):
            kk, _, y = a.head.draw(ds, g)
            q = T.C.tile(s, first)
            Q = T.plans(q, kk, y)
            v = torch.where(Q['fine'], -C1(G.costs(Q, q)), torch.nan)
            G_.append((v, (y[:, LEAVE] - ds['mean'][torch.arange(512, device=DEV), kk, 0][:, LEAVE]) / ds['log_std'][torch.arange(512, device=DEV), kk, 0].exp()[:, LEAVE]))
        v, e = torch.stack([z[0] for z in G_]), torch.stack([z[1] for z in G_])
        b = v.nanmean(0, keepdim=True)
        true = torch.nan_to_num((v - b)[..., None] * e).mean(0)                # [512, numbers]: per start, what the leaving costs ask for
    # a policy is a function of the start: gradients are compared through its features, for the weights of the means
    with torch.no_grad():
        phi = a.net(o)[first]
        phi = torch.cat((phi / phi.norm(dim=1, keepdim=True) * 1., torch.ones(512, 1, device=DEV)), 1)
    grad = lambda adv, i: (phi[i].T @ ((adv[:, None] * score).view(512, 8, -1).mean(1)[i])).flatten() / len(i)
    gt = (phi.T @ true).flatten() / 512
    cos = lambda a_, b_: float(torch.nn.functional.cosine_similarity(a_, b_, dim=0))
    out, every, g = dict(note=signal.__doc__, motions=4096, held_once=r4(held.float().mean()), dropped_afterwards_of_those=r4((held & ~j['held_after'].bool()).float().sum() / held.float().sum())), torch.arange(512, device=DEV), torch.Generator(device=DEV).manual_seed(5)
    H = [torch.randperm(512, device=DEV, generator=g) for _ in range(halves)]
    for name, z in Z.items():
        z = z / z.std()
        h = torch.tensor([cos(grad(z, p[:256]), grad(z, p[256:])) for p in H])
        b = torch.tensor([cos(grad(z, p[:256]), gt) for p in H])
        out[name] = dict(two_halves_of_the_starts_agree_cos=[r4(h.mean()), r4(h.std())], cos_with_what_lowers_the_costs_of_the_leaving=r4(cos(grad(z, every), gt)), the_same_from_half_of_the_starts=[r4(b.mean()), r4(b.std())])
    # is what is left out really no business of the leaving? size of its gradient against that with the advantages shuffled within the starts
    for name, z in left_out.items():
        real, null = float(grad(z, every).norm()), []
        for _ in range(halves):
            p = torch.rand(512, 8, device=DEV, generator=g).argsort(1)
            null.append(float(grad(z.view(512, 8).gather(1, p).view(-1), every).norm()))
        null = torch.tensor(null)
        out[name] = dict(gradient=r4(real * 1e3), shuffled_median_and_95=[r4(null.median() * 1e3), r4(null.quantile(.95) * 1e3)], share_of_shuffles_at_least_as_large=r4((null >= real).float().mean()), spread_of_the_term=r4(z.std()))
    # which part of the reward makes this gradient? size against shuffled, and does it point to lower costs of the leaving. First line: the costs of the leaving themselves from these 4,096 motions, the best that can be expected from so few
    G0_ = grad(Z['S0 one reward for all'], every)
    terms = {'costs of the leaving alone (best possible here)': other(late('rear') + late('deep')), 'limits broken': other(part['not_allowed']), 'object held at all': other(1.1 * held.float()), 'kept to the end, of those': among(part['grasp']), 'no stop, of those': among(part['flow']), 'no stop, all': other(part['flow']), 'costs of the approach and grasp (rear, deep, back)': other(part['rear'] + part['deep'] + part['back'] - late('rear') - late('deep')), 'jerk and time': other(part['jerk'] + part['yaw'] + part['time'])}
    out['parts of the gradient'] = {}
    for name, z in terms.items():
        v = grad(z, every)
        null = torch.tensor([float(grad(z.view(512, 8).gather(1, torch.rand(512, 8, device=DEV, generator=g).argsort(1)).view(-1), every).norm()) for _ in range(halves)])
        out['parts of the gradient'][name] = dict(size=r4(v.norm() * 1e3), shuffled_median=r4(null.median() * 1e3), share_of_shuffles_at_least_as_large=r4((null >= v.norm().cpu()).float().mean()), share_of_S0=r4(float(v @ G0_ / G0_.square().sum())), cos_with_what_lowers_the_costs_of_the_leaving=r4(cos(v, gt)))
    # single numbers: does the leaving move the physical result of these motions at all? (rank correlation inside the starts, among those that held)
    names = ['via distance', 'via angle', 'via height', 'via speed', 'via direction', 'via yaw', 'via pitch', 'via slowness', 'exit speed', 'exit direction', 'exit yaw', 'exit pitch', 'exit height', 'exit slowness']
    inside = lambda v: among(v)[held & (n > 1)]
    m = {q: inside(z.float()) for q, z in dict(held_to_the_end=j['held_after'], slowest=j['slowest'], rear_leaving=geo['rear_leaving']).items()}
    cc = lambda u, w: r4(torch.corrcoef(torch.stack((u, w)))[0, 1])
    out['correlation inside a start of the numbers of the leaving, motions that held once'] = {nme: {q: cc(inside(x[:, LEAVE[i]]), z) for q, z in m.items()} for i, nme in enumerate(names) if 'pitch' not in nme}
    out['motions in these correlations, 95 % of chance below'] = [int((held & (n > 1)).sum()), r4(1.96 / float((held & (n > 1)).sum()) ** .5)]
    K.LEAVING = 'free'
    write('signal', out)


def shape(draws=2048):
    """Added after the results of 1 .. 3: is the leaving, as it is described now, something one Gaussian can learn? For every start (grasp of the policy after 25 kept): how much of the cost of the leaving a straight line / a parabola in its numbers explains, and whether the good leavings lie together or apart."""
    s, sd = starts()
    a, out = E.policy('g1', '25'), {}
    cols = [c for c in LEAVE if c not in (2 * M.VIA + 6, T.E0 + 3)]               # without pitch
    with torch.no_grad():
        k, _, x = a.most_likely(T.observe(s))
        for how in ('even', 'policy'):
            g, X_, Y_, F_, H_ = torch.Generator(device=DEV).manual_seed(6), [], [], [], []
            for _ in range(draws // 32):
                i = torch.arange(128, device=DEV).repeat(32)
                y, std = x[i].clone(), a.head.log_std[0].exp()
                new = 2 * torch.rand(len(i), M.SIZE, device=DEV, generator=g) - 1 if how == 'even' else x[i] + std * torch.randn(len(i), M.SIZE, device=DEV, generator=g)
                y[:, LEAVE] = new[:, LEAVE]
                q = T.C.tile(s, i)
                P = T.plans(q, k[i], y)
                n = ((P['tg'] + .8) * 100).long().clamp_max(P['ticks'] - 1)
                r, h = torch.arange(len(i), device=DEV), P['R'][0]
                # where it goes 0.8 s behind the grasp, seen from the heading of the grasp: ahead 0, left +90, back 180
                to = h[r, n, :2] - P['grasp'][:, :2]
                H_.append((T.wrap(T.angle(to) - P['grasp'][:, 3])).view(32, 128))
                X_.append(y[:, cols].view(32, 128, -1)), Y_.append(C1(G.costs(P, q)).view(32, 128)), F_.append(P['fine'].view(32, 128))
            X, Y, F, H = (torch.cat(v).double() for v in (X_, Y_, F_, H_))
            lin, quad, inter = [], [], []
            for i in range(128):
                f = F[:, i] > 0
                if int(f.sum()) < 400:
                    continue
                z, v = X[f, i], Y[f, i] - Y[f, i].mean()
                z = (z - z.mean(0)) / z.std(0)
                m = z.shape[1]
                iu = torch.triu_indices(m, m, device=DEV)
                full = torch.cat((z, z[:, iu[0]] * z[:, iu[1]]), 1)
                for B, L in ((z, lin), (torch.cat((z, z.square()), 1), quad), (full, inter)):
                    B = torch.cat((B, torch.ones_like(B[:, :1])), 1)
                    h = len(B) // 2                                            # fitted on one half, judged on the other
                    w = torch.linalg.lstsq(B[:h], v[:h, None], driver='gelsd' if B.device.type == 'cpu' else None).solution[:, 0]
                    L.append(1 - float((v[h:] - B[h:] @ w).square().sum() / (v[h:] - v[h:].mean()).square().sum()))
            # the best 5 % of each start: do they go the same way?
            Yf = torch.where(F > 0, Y, 9.)
            top = Yf.argsort(0)[:draws // 20]
            hs = H.gather(0, top)
            R1, R2 = (torch.stack((torch.cos(c * hs), torch.sin(c * hs)), -1).mean(0).norm(dim=-1) for c in (1, 2))
            xs = X.gather(0, top[..., None].expand(-1, -1, X.shape[2]))
            side = lambda v: r4(v.float().mean())
            left, right, back, ahead = ((hs > .785) & (hs < 2.356)).double().mean(0), ((hs < -.785) & (hs > -2.356)).double().mean(0), (hs.abs() >= 2.356).double().mean(0), (hs.abs() <= .785).double().mean(0)
            C_ = {q: torch.where(m & (F > 0), Y, torch.nan).nanmean(0) for q, m in dict(ahead=H.abs() <= .785, left=(H > .785) & (H < 2.356), right=(H < -.785) & (H > -2.356), back=H.abs() >= 2.356).items()}
            out[f'leaving drawn {how}'] = dict(explained_by_a_line=q3(torch.tensor(lin)), by_a_parabola_of_each_number=q3(torch.tensor(quad)), by_all_pairs_too=q3(torch.tensor(inter)), all_draws_go={q: side(m) for q, m in dict(ahead=H.abs() <= .785, left=(H > .785) & (H < 2.356), right=(H < -.785) & (H > -2.356), back=H.abs() >= 2.356).items()}, best_5_percent_go=dict(ahead=side(ahead), left=side(left), right=side(right), back=side(back)),
                                              best_5_percent_of_a_start_go_one_way_length_1_is_the_same=q3(R1), starts_whose_best_go_both_left_and_right=side((left > .15) & (right > .15)), mean_cost_by_way={q: r4(v.nanmean()) for q, v in C_.items()},
                                              spread_of_the_best_5_percent_against_all_draws={n_: r4((xs[..., j].std(0) / X[..., j].std(0)).mean()) for j, n_ in enumerate(('via distance', 'via angle', 'via height', 'via speed', 'via direction', 'via yaw', 'via slowness', 'exit speed', 'exit direction', 'exit yaw', 'exit height', 'exit slowness'))}, starts_in_the_fits=len(lin))
        P = T.plans(s, k, x)
        c = C1(G.costs(P, s))
        out['the mean motion of the policy'] = dict(cost=r4(c[P['fine']].mean()))
    write('shape', out)


def two_pieces(kind, x, s, still=False):
    """The same knots, but the acceleration at the grasp is 0 instead of the one for which the jerk of the whole curve is continuous: the approach is a curve of its own, the leaving begins from the state of the grasp. C2 at the grasp (place, velocity, acceleration), the jerk may jump there. Starts that move only."""
    pad = lambda q: torch.nn.functional.pad(q, (0, 1))
    p0, v0, a0 = pad(s['p0']), pad(s['v0']), pad(s['a0'])
    P, V, S, ex = T.knots(kind, x, p0, v0, s)
    L, g = M.limits(s['v_max']), kind + 1
    u, w = M.build(P[:, :g + 1], V[:, :g + 1], a0, L, S[:, :g]), M.build(P[:, g:], V[:, g:], 0 * a0, L, S[:, g:])
    return M.Motion(P, V, torch.cat((u.A, w.A[:, 1:]), 1), torch.cat((u.T, w.T), 1), L), g, ex


def apart():
    """Added after 1: what would it cost to cut the curve at the grasp? Random actions and those of the policy after 25, plans only: limits kept, jerk, time, costs; how far the approach moves when only the leaving changes."""
    s, sd = starts()
    a, out, was = E.policy('g1', '25'), {}, T.curve
    move = s['v0'][:, :2].norm(dim=1) >= K.STILL
    s = T.C.tile(s, move.nonzero()[:, 0])
    N = len(s['top'])
    cut = lambda k, x, q, st: two_pieces(k, x, q)
    with torch.no_grad():
        d = a.dist(T.observe(s))
        for how in ('even', 'policy'):
            for h in range(3):
                g = torch.Generator(device=DEV).manual_seed(7)
                i = torch.arange(N, device=DEV).repeat(32)
                k, q = torch.full((len(i),), h, device=DEV), T.C.tile(s, i)
                mean, std = d['mean'][i, k, 0], a.head.log_std[0].exp()
                draw = lambda: 2 * torch.rand(len(i), M.SIZE, device=DEV, generator=g) - 1 if how == 'even' else mean + std * torch.randn(len(i), M.SIZE, device=DEV, generator=g)
                x, y = draw(), draw()
                z = x.clone()
                z[:, LEAVE] = y[:, LEAVE]
                for name, fn in (('one curve (now)', was), ('cut at the grasp', cut)):
                    T.curve = fn
                    P, Q = T.plans(q, k, x), T.plans(q, k, z)
                    T.curve = was
                    c, f = G.costs(P, q), P['fine']
                    n = min(P['R'][0].shape[1], Q['R'][0].shape[1])
                    both = f & Q['fine']
                    on = torch.arange(n, device=DEV)[None] < (P['tg'] * 100).long()[:, None]
                    far = 1000 * ((P['R'][0][:, :n, :3] - Q['R'][0][:, :n, :3]).norm(dim=-1) * on).amax(1)[both]
                    t = torch.arange(P['R'][3].shape[1], device=DEV)[None] < P['ticks'][:, None]
                    J = [(P['R'][3][..., w].square().sum(-1) * t).sum(1) * .01 for w in (slice(0, 3), slice(3, 4))]
                    out[f'{how}, {h} via, {name}'] = dict(within_the_limits=r4(f.float().mean()), approach_moves_when_only_the_leaving_changes_mm=q3(far), jerk_level=q3(J[0][f])[0], jerk_yaw=q3(J[1][f])[0], seconds=r4(P['ticks'][f].float().median() / 100), rear_approach=r4((c['rear_approach'] + c['rear_grasp'])[f].mean()), rear_leaving=r4(c['rear_leaving'][f].mean()), deep=r4(c['deep'][f].mean()), across_from_behind=r4(c['crossing'][f & (sd[move][i] == 2)].float().mean()), good_leaving=r4(((c['rear_leaving'] < .1) & (c['deep_leaving'] < .1) & f).float().mean()))
    write('apart', out)


def figure():
    """Three starts, the approach and the grasp of the policy after 25, 14 leavings from the policy: one curve against two."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    s, sd = starts()
    a, was = E.policy('g1', '25'), T.curve
    pick = [int(((sd == j) & (s['v0'][:, :2].norm(dim=1) >= K.STILL)).nonzero()[2, 0]) for j in range(3)]
    fig, ax = plt.subplots(2, 3, figsize=(15, 9.5))
    with torch.no_grad():
        for c, i in enumerate(pick):
            q = T.C.tile(s, torch.full((14,), i, device=DEV))
            k, _, x = a.most_likely(T.observe(q))
            y = x.clone()
            y[:, LEAVE] = (x + a.head.log_std[0].exp() * torch.randn(x.shape, device=DEV, generator=torch.Generator(device=DEV).manual_seed(1)))[:, LEAVE]
            for r, fn in enumerate((was, lambda k_, x_, q_, st: two_pieces(k_, x_, q_))):
                T.curve = fn
                P = T.plans(q, k, y)
                T.curve = was
                z, l = ax[r, c], G.local(P['R'][0][..., :2], q).cpu()
                h, o = s['half'][i].cpu(), G.local(q['obj'][:, None, :2], q)[0, 0].cpu()
                z.add_patch(plt.Rectangle((-h[0], -h[1]), 2 * h[0], 2 * h[1], fc='#e8dcc3', ec='#8a7a55'))
                for n in range(14):
                    if bool(P['fine'][n]):
                        g, e = int(P['tg'][n] * 100), int(P['ticks'][n])
                        z.plot(l[n, :g, 0], l[n, :g, 1], color='#2a78d6', lw=1.6, alpha=.8), z.plot(l[n, g:e, 0], l[n, g:e, 1], color='#9ca3af', lw=.9, ls='--')
                z.plot(*o, 'o', color='#1baf7a', ms=7), z.set_aspect('equal'), z.grid(alpha=.2), z.spines[['top', 'right']].set_visible(False)
                z.set_title(f"{('one curve (now)', 'cut at the grasp')[r]}, start {i} ({SIDES[c]}): only the leaving differs", fontsize=9)
    fig.tight_layout(), fig.savefig(K.RESULTS / 'figures/leaving_coupling.png', dpi=110)


def physics():
    """16: the same 4,096 actions (policy g1 after 25, 512 starts it has not learned from) as one curve and cut at the grasp, both run. No training. -> results/leaving/physics.json, cache/cut_{one,cut}.pt"""
    import os

    import judge5

    from . import train as L
    pool, a = torch.load(K.OLD_CACHE / 'main_starts_1.pt', weights_only=False), E.policy('g1', '25')
    s = L.tiled(T5.ready(pool[0]), K.STARTS)
    seen, old = {}, judge5.judge

    def judge(O, *r):                                                        # keeps the measured speed of the gripper as well
        seen['v'] = O['v'][..., :3].detach().clone()
        return old(O, *r)
    judge5.judge = judge
    world = T5.World(L.tiled({q: v.to(DEV) for q, v in pool[0].items()}, K.STARTS))
    with torch.no_grad():
        k, _, x = a.draw(T.observe(s), torch.Generator(device=DEV).manual_seed(16))
        for name in ('one', 'cut'):
            K.SPLINE = name
            P = T.plans(s, k, x)
            j = world.run(s | dict(region=P['exit']), P['R'], P['ticks'])
            n = P['R'][0].shape[1]
            torch.save(dict(j=j, v=seen['v'][:, :n].cpu(), fine=P['fine'], k=k, x=x), K.CACHE / f'cut_raw_{name}.pt')      # first of all
            t = (P['tg'] * 100).round().long().clamp(3, n - 3)                # plans that were not run may have any time of the grasp
            i = (t[:, None] + torch.arange(-100, 101, device=DEV)[None]).clamp(0, n - 1)
            at = lambda y: y.gather(1, i[..., None].expand(-1, -1, y.shape[2]))
            on = torch.arange(1, n + 1, device=DEV)[None] <= P['ticks'][:, None]
            near = on & ((torch.arange(1, n + 1, device=DEV)[None] - t[:, None]).abs() <= 10)
            J = M.groups(P['R'][3])[..., [0, 2]]                             # level, yaw
            big = lambda m: torch.where(m[..., None], J, 0.).amax(1)
            lim = M.limits(s['v_max'])
            R = [((M.groups(y)[..., :3] / lim[:, o, :3][:, None]).amax(-1) * on).amax(1) for o, y in enumerate(P['R'][1:])]
            # jerk just before and behind the knot itself (exact, from the samples 0.01 s on both sides)
            b = P['R'][3][torch.arange(len(t), device=DEV), (t + 1).clamp_max(n - 1)] - P['R'][3][torch.arange(len(t), device=DEV), (t - 2).clamp_min(0)]
            measured = seen['v'][:, :n]
            acc = torch.cat((torch.zeros_like(measured[:, :1]), (measured[:, 1:] - measured[:, :-1]) / .01), 1)
            acc = torch.nn.functional.avg_pool1d(acc.transpose(1, 2), 5, 1, 2).transpose(1, 2)      # mean of 0.05 s
            torch.save(dict(fine=P['fine'], kind=k, j=j, geo=G.costs(P, s), speed=at(measured)[..., :2].norm(dim=-1), planned=at(P['R'][1])[..., :2].norm(dim=-1), jerk=at(P['R'][3]), acc=at(acc).norm(dim=-1), near=big(near), rest=big(on & ~near), jump=torch.stack((b[:, :3].norm(dim=-1), b[:, 3].abs()), 1), ratio=torch.stack(R, 1), seconds=P['ticks'] * .01, tg=P['tg'], side=M5.side_of(s), still=s['v0'][:, :2].norm(dim=1) < K.STILL), K.CACHE / f'cut_{name}.pt')
            print('RUN', name, 'fine', r4(P['fine'].float().mean()), 'grasp', r4((P['fine'] & j['held_after'].bool()).float().mean()), flush=True)
    sys.stdout.flush()
    os._exit(0)


def compare():
    X = {q: torch.load(K.CACHE / f'cut_{q}.pt', map_location='cpu', weights_only=False) for q in ('one', 'cut')}
    f = {q: v['fine'] for q, v in X.items()}
    got = {q: f[q] & v['j']['held_after'].bool() for q, v in X.items()}
    go = {q: got[q] & (v['j']['slowest'] >= .2) & (v['j']['turn'] <= 90) for q, v in X.items()}
    draw = torch.randint(512, (4000, 512), generator=torch.Generator().manual_seed(0))

    def ci(d):
        m = d.float().view(512, 8).mean(1)
        return [round(100 * float(v), 2) for v in (m.mean(), *m[draw].mean(1).quantile(torch.tensor([.025, .975])))]
    sets = {'all': torch.ones(4096, dtype=torch.bool), **{h: X['one']['side'] == i for i, h in enumerate(SIDES)}, 'standing still at the start': X['one']['still'], **{f'{h} via': X['one']['kind'] == h for h in range(3)}}
    out = dict(note=physics.__doc__, minus={h: ci(a['cut'].float() - a['one'].float()) for h, a in dict(could_be_planned=f, strict_grasp=got, grasp_and_no_stop=go).items()}, shares={n: dict(motions=int(m.sum()), **{q: dict(planned=r4(f[q][m].float().mean()), strict_grasp=r4(got[q][m].float().mean()), no_stop=r4(go[q][m].float().mean())) for q in X}) for n, m in sets.items() if m.any()})
    out['of the 4,096: only one curve / only cut'] = {h: [int((a['one'] & ~a['cut']).sum()), int((~a['one'] & a['cut']).sum())] for h, a in dict(strict_grasp=got, no_stop=go).items()}
    both, w = f['one'] & f['cut'], got['one'] & got['cut']
    q5 = lambda v: [r4(z) for z in v.float().quantile(torch.tensor([.5, .95, 1.]))]
    for q, v in X.items():
        o = v['speed'][w]
        out[q] = dict(jerk_of_the_whole_motion=dict(level=q5(v['j']['jerk'][both]), yaw=q5(v['j']['jerk_yaw'][both])), largest_jerk_within_01_s_of_the_grasp=dict(level=q5(v['near'][both][:, 0]), yaw_deg=q5(torch.rad2deg(v['near'][both][:, 1]))), largest_jerk_elsewhere=dict(level=q5(v['rest'][both][:, 0]), yaw_deg=q5(torch.rad2deg(v['rest'][both][:, 1]))), jump_of_the_jerk_at_the_grasp=dict(level=q5(v['jump'][both][:, 0]), yaw_deg=q5(torch.rad2deg(v['jump'][both][:, 1]))), largest_share_of_the_limits_speed_acceleration_jerk=[r4(z) for z in v['ratio'][f[q]].amax(0)],
                      seconds=q5(v['seconds'][both]), measured=dict(speed_at_the_beam=r4(v['j']['v_beam'][w].mean()), speed_at_the_hold=r4(v['j']['v_hold'][w].mean()), slowest_around_the_grasp=r4(v['j']['slowest'][w].mean()), median_speed_every_025_s_from_minus_1_to_1=[r4(z) for z in o.median(0).values[::25]], largest_acceleration_within_1_s=q5(v['acc'][w].amax(1)), largest_acceleration_within_01_s_of_the_grasp=q5(v['acc'][w][:, 90:111].amax(1)), largest_difference_to_the_plan_within_1_s=q5((v['speed'] - v['planned'])[w].abs().amax(1))), costs={h: r4(v['geo'][h][both].mean()) for h in ('rear_approach', 'rear_grasp', 'rear_leaving', 'deep', 'back_approach')}, crossing_behind=r4(v['geo']['crossing'][both & (v['side'] == 2)].float().mean()),
                      why_not={h: int((f[q] & (v['j']['why'] == i)).sum()) for i, h in enumerate(('', 'table', 'pushed', 'empty', 'drop', 'outside', 'time', 'no beam')) if i})
    c, m = out['cut'], out['minus']
    out['rules'] = dict(grasp=m['strict_grasp'][0] >= -3, no_stop=m['grasp_and_no_stop'][0] >= -3, planned=m['could_be_planned'][0] >= -.5, limits=max(c['largest_share_of_the_limits_speed_acceleration_jerk']) <= 1.01, jerk_at_the_grasp=c['largest_jerk_within_01_s_of_the_grasp']['level'][2] <= 20.2 and c['largest_jerk_within_01_s_of_the_grasp']['yaw_deg'][2] <= 727.2 and all(c['largest_jerk_within_01_s_of_the_grasp'][h][0] <= c['largest_jerk_elsewhere'][h][0] for h in ('level', 'yaw_deg')))
    out['passed (1 is a unit test)'] = all(out['rules'].values())
    write('physics', out)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    t, col = torch.arange(-100, 101) * .01, dict(one='#6b7280', cut='#2a78d6')
    for q, v in X.items():
        lab = 'one curve (now)' if q == 'one' else 'cut at the grasp'
        for z, y in ((ax[0], v['speed'][w]), (ax[1], v['jerk'][both][..., :3].norm(dim=-1)), (ax[2], torch.rad2deg(v['jerk'][both][..., 3].abs()))):
            a = y.quantile(torch.tensor([.25, .5, .75, .95]), 0)
            z.plot(t, a[1], color=col[q], lw=2, label=lab), z.fill_between(t, a[0], a[2], color=col[q], alpha=.18, lw=0)
            if z is not ax[0]:
                z.plot(t, a[3], color=col[q], lw=1, ls='--', label=f'{lab}, 95 %')
    for z, h in zip(ax, ('Speed measured in the simulator [m/s]', 'Jerk of the plan, translation [m/s³] (limit 20)', 'Jerk of the plan, yaw [deg/s³] (limit 720)')):
        z.axvline(0, color='#1baf7a', lw=1), z.set_title(h), z.set_xlabel('time from the planned grasp [s]'), z.set_ylim(0, None), z.legend(frameon=False, fontsize=8), z.spines[['top', 'right']].set_visible(False), z.grid(alpha=.25)
    fig.tight_layout(), fig.savefig(K.RESULTS / 'figures/cut_physics.png', dpi=130)


if __name__ == '__main__':
    globals()[sys.argv[1]]()
