"""Is it the way the leaving is described, the exit that is given, or the signal of the learning? (rules, fixed before: knowledge/tasks/ee_geometry_rl.md, 13). Plans and stored motions only: no training, no simulator, no whole-body search; nothing that exists is changed.

  python -m ee_geometry_rl.leaving knots | exits | states | signal     -> results/leaving/<name>.json"""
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
            out[f'exit {ex}'] = dict(share_of_the_spread={q: r4(v / tot) for q, v in parts.items()}, mean_cost=dict(drawn_evenly=r4(mean.mean()), best_common_leaving_of_the_start=r4(common.mean()), best_leaving_for_each_grasp=r4(own.mean())), grasps_with_a_cost_below_002=dict(common=r4(good(hit)), own=r4(good(U.amin(2)))), spread_of_the_grasp_heading_within_a_start_deg=r4((yaw - yaw.mean(1, keepdim=True)).square().mean().sqrt()),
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
    # single numbers: does the leaving move the physical result of these motions at all? (rank correlation inside the starts, among those that held)
    names = ['via distance', 'via angle', 'via height', 'via speed', 'via direction', 'via yaw', 'via pitch', 'via slowness', 'exit speed', 'exit direction', 'exit yaw', 'exit pitch', 'exit height', 'exit slowness']
    inside = lambda v: among(v)[held & (n > 1)]
    m = {q: inside(z.float()) for q, z in dict(held_to_the_end=j['held_after'], slowest=j['slowest'], rear_leaving=geo['rear_leaving']).items()}
    cc = lambda u, w: r4(torch.corrcoef(torch.stack((u, w)))[0, 1])
    out['correlation inside a start of the numbers of the leaving, motions that held once'] = {nme: {q: cc(inside(x[:, LEAVE[i]]), z) for q, z in m.items()} for i, nme in enumerate(names) if 'pitch' not in nme}
    out['motions in these correlations, 95 % of chance below'] = [int((held & (n > 1)).sum()), r4(1.96 / float((held & (n > 1)).sum()) ** .5)]
    K.LEAVING = 'free'
    write('signal', out)


if __name__ == '__main__':
    globals()[sys.argv[1]]()
