"""Stage 11: the evaluator of D5 made anew from the data of stage 10 (nothing collected, D4, reward and physics untouched). far_d5.py and results/stage10 stay as they are.

  E3  Q(s, a) = p_s mu_s + (1 - p_s) mu_f: probability of success, return after a success, return after a failure, each learned by itself
  E4  E3 + how the way a candidate describes lies to the outline of the table (outline()), from the map in the observation and the numbers of the candidate, before anything moves. Input of the network only:
      no direction, no corner and no largest intrusion is prescribed.

  python far_eleven.py learn       # data.pt, split of stage 10 -> results/stage11/learn.json, E3.pt, E4.pt, the choice (validation starts only)
  python far_eleven.py final       # common 2,048 starts once: D4, D4_Q, chosen, E2 in one simulation -> results/stage11/final.json
  python far_eleven.py compare     # the figures again from the saved episodes"""
import argparse
import copy
import json
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as f

import far_d5 as D5
import far_eval as FE
from far_config import HERE, run_info
from far_d4 import GlobalEnv
from far_nine import BEHIND, gain
from trajectory import rot2

DEV, K = D5.DEV, D5.K
OUT, EP = HERE / 'results/stage11', HERE / 'results/ep/stage11'
OLD = ('D4', 'D4_Q', None, 'E2')                                            # blocks of the final simulation; None: the one chosen. The others stand in the lanes of stage 10
SPEED, PACE, BODY, NEAR, M = .35, .6, .10, .15, 24                           # nominal: speed at the object (mean of the successes in data.pt .33) [m/s], pace of 'no way', point of the gripper body behind the TCP [m], 'at the object' [m], points per leg


# ------------------------------------------------------------------ way and outline
def columns(layout):
    i, c = 0, {}
    for name, n in layout:
        c[name], i = slice(i, i + n), i + n
    return c


def distance(x, rings, mid):
    """Signed distance to the outline (< 0 inside) at x [B, ..., 2] in the frame of the map rings, between the measured values: linear along the direction and the distance from the object. rings [B, 3, 24] [m],
    mid [B] value at the object. Outside the last ring: its value + the way beyond it."""
    B, sh = x.shape[0], x.shape[1:-1]
    x = x.reshape(B, -1, 2)
    r, t = x.norm(dim=-1), torch.atan2(x[..., 1], x[..., 0]) / (2 * math.pi) * GlobalEnv.DIRS
    R = torch.tensor((0., *GlobalEnv.RINGS), device=x.device)
    V = torch.cat((mid[:, None, None].expand(-1, 1, GlobalEnv.DIRS), rings), 1).flatten(1)
    i = (torch.bucketize(r.contiguous(), R, right=True) - 1).clamp(0, len(R) - 2)
    a = ((r - R[i]) / (R[i + 1] - R[i])).clamp(0, 1)
    j, w = t.floor().long(), t - t.floor()
    at = lambda i, j: V.gather(1, i * GlobalEnv.DIRS + j % GlobalEnv.DIRS)
    line = lambda i: at(i, j) * (1 - w) + at(i, j + 1) * w
    return (line(i) * (1 - a) + line(i + 1) * a + (r - R[-1]).clamp_min(0)).view(B, *sh)


def leg(p0, v0, p1, v1, T):
    """Quintic without acceleration at its ends, M points [..., M, 2] and velocities; the planner uses the same curve between via states."""
    u = torch.linspace(0, 1, M, device=p0.device)[:, None]
    d, a, b = (p1 - p0)[..., None, :], (v0 * T[..., None])[..., None, :], (v1 * T[..., None])[..., None, :]
    c3, c4, c5 = 10 * d - 6 * a - 4 * b, -15 * d + 8 * a + 7 * b, 6 * d - 3 * a - 3 * b
    return p0[..., None, :] + a * u + c3 * u ** 3 + c4 * u ** 4 + c5 * u ** 5, a + 3 * c3 * u ** 2 + 4 * c4 * u ** 3 + 5 * c5 * u ** 4


def way(s, cand, col, n_policy):
    """The way described by the candidates [B, k, 22] in the frame of the map rings (origin object, x towards the gripper): start - via states - object - exit. Behind the via states D4 decides at 10 Hz, so this is
    no forecast of the motion but the shape that the candidate asks for. 'No way' asks for nothing: straight on to the object. -> points [B, k, 4 M, 2], velocities, leg used, yaw and leaving direction"""
    pol, via = s[:, :n_policy], s[:, n_policy:]
    B, k = cand.shape[:2]
    ex = lambda x: x[:, None].expand(-1, k, *x.shape[1:])
    vmax, v0, R = 3 * pol[:, col['v_max']][:, 0], 3 * via[:, 17:19], 3 * via[:, 21:23]
    dist = 5 * via[:, 16]
    S, on = torch.stack((dist, 0 * dist), -1), cand[..., 1:3].amax(-1, True) > .5
    two = cand[..., 2:3] > .5
    P, V = (cand[..., 5:7] * 2, cand[..., 11:13] * 2), (cand[..., 7:9] * 1.5, cand[..., 13:15] * 1.5)
    back = torch.tensor((-1., 0.), device=s.device).expand(B, k, 2)
    un = lambda x: x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    yaw = torch.where(on, cand[..., [17, 16]], back)
    out = torch.where(on, cand[..., [19, 18]], un(ex(R)))
    pace = torch.where(on[..., 0], cand[..., 15], PACE).clamp_min(.2) * ex(vmax)
    o, sp = torch.zeros_like(yaw), torch.minimum(ex(vmax), torch.tensor(SPEED, device=s.device))[..., None]
    T = lambda a, b, va, vb: (1.875 * (b - a).norm(dim=-1) / pace * (1 - .15 * ((va.norm(dim=-1) > .1).float() + (vb.norm(dim=-1) > .1).float()))).clamp_min(.3)
    stops = [(ex(S), ex(v0)), (torch.where(on, P[0], o), torch.where(on, V[0], sp * yaw)), (torch.where(two, P[1], o), torch.where(two, V[1], sp * yaw)), (o, sp * yaw)]
    X = [leg(*a, *b, T(a[0], b[0], a[1], b[1])) for a, b in zip(stops, stops[1:])]
    use = torch.stack((torch.ones_like(two[..., 0]), on[..., 0], two[..., 0]), -1)
    end = (ex(R), sp * un(ex(R)))
    X.append(leg(o, sp * out, *end, T(o, end[0], out, end[1])))
    use = torch.cat((use, use[..., :1] | True), -1).repeat_interleave(M, -1)
    p = torch.where(use[..., None], torch.cat([x[0] for x in X], -2), 0.)
    return p, torch.cat([x[1] for x in X], -2), use, yaw, out


SHAPE = ('deepest in', 'deepest at object', 'deepest out', 'body in', 'body at object', 'body out', 'inside in', 'inside out', 'entry cos', 'entry sin', 'exit cos', 'exit sin', 'yaw normal cos', 'yaw normal sin', 'leave normal cos',
         'leave normal sin', 'turn cos', 'turn sin', 'via 1', 'via 2', 'deeper than object')


def outline(s, cand, col, n_policy):
    """[B, k, len(SHAPE)]: depths / .2 m, lengths / .5 m, angles against the outward normal of the outline."""
    B, k = cand.shape[:2]
    rings, mid = .5 * s[:, n_policy:][:, D5.RINGS].reshape(B, len(GlobalEnv.RINGS), GlobalEnv.DIRS), -.2 * s[:, col['object_depth']][:, 0]
    p, v, use, yaw, out = way(s, cand, col, n_policy)
    sd = lambda x: distance(x, rings, mid)
    un = lambda x: x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def normal(x):
        h = .03 * torch.eye(2, device=x.device)
        return un(torch.stack([sd(x + h[i]) - sd(x - h[i]) for i in range(2)], -1))
    I, W = 3 * M, slice(0, 3 * M)
    gone = (torch.arange(4 * M, device=s.device) >= I).expand(B, k, -1)     # from the object on
    head = torch.where(((p.norm(dim=-1) < 2 * BODY) & ~gone)[..., None], yaw[..., None, :], un(v))
    d, b = -sd(p), -sd(p - BODY * torch.where(gone[..., None], yaw[..., None, :], head))      # the gripper turns to its grasp direction before the object and keeps it afterwards
    near = p.norm(dim=-1) < NEAR
    top = lambda x, m: x.masked_fill(~(m & use), -.2).amax(-1)
    step = torch.nn.functional.pad((p[..., 1:, :] - p[..., :-1, :]).norm(dim=-1), (1, 0))
    inside = (d > 0) & use
    length = lambda m: (step * (inside & m)).sum(-1)
    n = torch.arange(4 * M, device=s.device)
    i = torch.where((d <= 0) & use & ~gone, n, 0).amax(-1)                  # last point outside before the object, first one after it
    j = torch.where((d <= 0) & gone, n, 4 * M - 1).amin(-1)
    at = lambda x, i: x.gather(-2, i[..., None, None].expand(-1, -1, 1, 2))[..., 0, :]
    ang = lambda a, m: [(a * m).sum(-1), a[..., 0] * m[..., 1] - a[..., 1] * m[..., 0]]
    m0 = normal(torch.zeros(B, 1, 2, device=s.device)).expand(-1, k, -1)
    F = [top(d, ~gone & ~near) / .2, top(d, near) / .2, top(d, gone & ~near) / .2, top(b, ~gone & ~near) / .2, top(b, near) / .2, top(b, gone & ~near) / .2, length(~gone) / .5, length(gone) / .5,
         *ang(un(at(v, i)), normal(at(p, i))), *ang(un(at(v, j)), normal(at(p, j))), *ang(yaw, m0), *ang(out, m0), *ang(yaw, out),
         *[(sd(cand[..., q:q + 2] * 2) * (cand[..., w] > .5) / .5).clamp(-2, 2) for q, w in ((5, 1), (11, 2))], (top(d, use) + mid[:, None]) / .2]
    F[18] = torch.where(cand[..., 2] > .5, (sd(cand[..., 5:7] * 2) / .5).clamp(-2, 2), F[18])
    return torch.stack(F, -1)


# ------------------------------------------------------------------ evaluators
def mlp(n, h, out=1):
    s = [n, *h, out]
    return nn.Sequential(*[m for i in range(len(s) - 1) for m in ((nn.Linear(s[i], s[i + 1]), nn.ELU()) if i < len(s) - 2 else (nn.Linear(s[i], s[i + 1]),))])


class Parts(nn.Module):
    """E3, E4 (shape=True): three networks of their own. Same inputs and normalisation as E2 (far_d5.Evaluator)."""

    def __init__(self, sizes, layout, shape):
        super().__init__()
        n_p, n_v, n_c = sizes
        self.n_policy, self.col, self.shape = n_p, columns(layout), shape
        n = n_p + n_v + n_c + (len(SHAPE) if shape else 0)
        self.p, self.good, self.bad = mlp(n, (256, 256, 128)), mlp(n, (256, 256, 128)), mlp(n, (64, 64))
        for k, v in dict(mean=torch.zeros(n_p + n_v), std=torch.ones(n_p + n_v), g=torch.tensor([[0., 1.], [0., 1.]])).items():
            self.register_buffer(k, v)

    def fit(self, s, G, ok):
        self.mean.copy_(s.mean(0))
        sd = s.std(0)
        self.std.copy_(torch.where(sd > 1e-4, sd, 1.))
        self.g.copy_(torch.stack([torch.stack((G[m].mean(), G[m].std())) for m in (ok, ~ok)]))

    def describe(self, s, cand):
        return outline(s, cand, self.col, self.n_policy) if self.shape else None

    def parts(self, s, cand, geo=None):
        x = ((s - self.mean) / self.std).clamp(-5, 5)[:, None].expand(-1, cand.shape[1], -1)
        x = torch.cat((x, cand, *([self.describe(s, cand) if geo is None else geo] if self.shape else [])), -1)
        return self.p(x)[..., 0], *(net(x)[..., 0] * g[1] + g[0] for net, g in zip((self.good, self.bad), self.g))

    def forward(self, s, cand, geo=None):
        z, a, b = self.parts(s, cand, geo)
        p = torch.sigmoid(z)
        return p * a + (1 - p) * b


def losses(net, out, G, ok):
    """One loss per network: cross entropy; squared error of the successes + that of their differences inside a start (as E2); squared error of the failures."""
    z, a, b = out
    m = ok.float()
    e = (a - G) * m
    c = (e - e.sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1)) * m
    return (f.binary_cross_entropy_with_logits(z, m), (e.square().sum() + 2 * K / (K - 1) * c.square().sum()) / m.sum() / net.g[0, 1] ** 2, ((b - G) * (1 - m)).square().sum() / (1 - m).sum().clamp_min(1) / net.g[1, 1] ** 2)


def train_one(D, m, shape, seed, epochs=300, patience=25, batch=256, lr=1e-3):
    """Every network keeps the epoch with its own smallest loss on the validation starts."""
    torch.manual_seed(seed)
    tr, va = m[0].nonzero()[:, 0], m[1].nonzero()[:, 0]
    net = Parts([D[k].shape[-1] for k in ('policy', 'via', 'decoded')], D['layout'], shape).to(DEV)
    net.fit(D['s'][tr], D['G'][tr], D['ok'][tr])
    geo = D['geo'] if shape else None
    at = lambda i: net.parts(D['s'][i], D['decoded'][i], geo[i] if shape else None)
    subs, opt = (net.p, net.good, net.bad), torch.optim.Adam(net.parameters(), lr=lr)
    best, hist = [(1e9, 0, None)] * 3, []
    for ep in range(epochs):
        for i in tr[torch.randperm(len(tr), device=DEV)].split(batch):
            opt.zero_grad(), sum(losses(net, at(i), D['G'][i], D['ok'][i])).backward(), opt.step()
        with torch.no_grad():
            l = [float(x) for x in losses(net, at(va), D['G'][va], D['ok'][va])]
        hist.append([round(x, 4) for x in l])
        best = [(x, ep, copy.deepcopy(q.state_dict())) if x < b[0] else b for x, b, q in zip(l, best, subs)]
        if ep - max(b[1] for b in best) > patience:
            break
    for q, b in zip(subs, best):
        q.load_state_dict(b[2])
    return net.eval(), dict(epoch=[b[1] for b in best], validation_loss=[round(b[0], 4) for b in best], history=hist[::max(1, len(hist) // 40)])


def data():
    D = D5.load_data()
    D['ok'] = D['true_success'] > 0
    D['geo'] = outline(D['s'], D['decoded'], columns(D['layout']), D['policy'].shape[1])
    return D


def quality(net, D, m, W):
    """How good the parts are, on the starts m: probability against frequency, area under the curve, error of the return after a success."""
    with torch.no_grad():
        z, a, b = net.parts(D['s'][m], D['decoded'][m])
    ok, G, p = D['ok'][m], D['G'][m], torch.sigmoid(z)
    r = {}
    for w, x in W.items():
        q, o, g = p[x[m]], ok[x[m]], G[x[m]]
        u, v = q[o], q[~o]
        c = lambda y: (y - (y * o).sum(1, keepdim=True) / o.sum(1, keepdim=True).clamp_min(1)) * o
        s, t = c(a[x[m]]), c(g)
        r[w] = dict(success=round(float(o.float().mean()), 4), predicted=round(float(q.mean()), 4), auc=round(float((u[:, None] > v[None]).float().mean()), 3) if len(v) else None, corr_of_differences_after_success=round(float((s * t).sum() / (s.norm() * t.norm())), 3),
                    rmse_after_success=round(float((a[x[m]] - g)[o].square().mean().sqrt()), 3), rmse_after_failure=round(float((b[x[m]] - g)[~o].square().mean().sqrt()), 3) if len(v) else None)
    return r


def learn(a):
    t0, D = time.time(), data()
    m = D5.split(D['place'])
    side = D['i_side'].abs() * 180 / math.pi
    W = dict(all=side > -1, front=side < 45, side=(side >= 45) & (side < 135), behind=side >= 135)
    te, va = m[2], m[1]
    j = lambda q, t: {w: D5.judge(q[t & x], D['G'][t & x], D['base'][t & x]) for w, x in W.items()}
    with torch.no_grad():
        e2 = D5.evaluator('E2')(D['s'], D['decoded'])
    old = json.load(open(D5.OUT / 'learn.json'))['variants']['E2']
    res = dict(run=run_info(), starts=[int(x.sum()) for x in m], failures=[int((~D['ok'][x]).sum()) for x in m], rule='E3 or E4: smaller mean regret of five networks on the validation starts; of that one the network with the smallest. The test starts and the common 2,048 play no part',
               E2=dict(validation=j(e2, va), test=j(e2, te), validation_regret_of_five=[x['validation_regret'] for x in old['seeds']]), variants={})
    for name, shape in (('E3', False), ('E4', True)):
        R = []
        for seed in range(5):
            net, info = train_one(D, m, shape, seed)
            with torch.no_grad():
                q = net(D['s'], D['decoded'])
            R.append((dict(seed=seed, **info, validation=j(q, va), test=j(q, te), train=j(q, m[0])['all'], parts=quality(net, D, te, W), chosen_kinds={w: [round(float((q[te & x].argmax(1) == i).float().mean()), 3) for i in range(K)] for w, x in W.items()}), net))
        R.sort(key=lambda x: x[0]['validation']['all']['regret'])
        torch.save(dict(state=R[0][1].state_dict(), sizes=[D[k].shape[-1] for k in ('policy', 'via', 'decoded')], layout=D['layout'], shape=shape, seed=R[0][0]['seed']), OUT / f'{name}.pt')
        ms = lambda t, w, k: [round(float(h(torch.tensor([x[0][t][w][k] for x in R]))), 3) for h in (torch.mean, torch.std)]
        res['variants'][name] = dict(used=R[0][0], five={t: {w: {k: ms(t, w, k) for k in ('regret', 'gain_over_Q_of_kind', 'spearman', 'top1', 'rmse', 'corr_of_differences')} for w in W} for t in ('validation', 'test')}, seeds=[{k: v for k, v in x[0].items() if k != 'history'} for x in R])
        print('LEARN', name, 'epochs', R[0][0]['epoch'], {t: {w: res['variants'][name]['five'][t][w] for w in ('all', 'behind')} for t in ('validation', 'test')}, R[0][0]['parts'], round(time.time() - t0), 's', flush=True)
    res['choice'] = min(res['variants'], key=lambda n: res['variants'][n]['five']['validation']['all']['regret'][0])
    res['seconds'] = round(time.time() - t0)
    json.dump(res, open(OUT / 'learn.json', 'w'), indent=1)
    print('LEARN E2', {t: res['E2'][t][w] for t in ('validation', 'test') for w in ('all',)}, res['E2']['test']['behind'], 'five, validation regret', res['E2']['validation_regret_of_five'], old['five_starts_of_the_network']['all'], old['five_starts_of_the_network']['behind'], '\nCHOICE', res['choice'], flush=True)


def evaluator(name, device=DEV):
    c = torch.load(OUT / f'{name}.pt', map_location=device, weights_only=False)
    n = Parts(c['sizes'], c['layout'], c['shape']).to(device)
    n.load_state_dict(c['state'])
    return n.eval()


# ------------------------------------------------------------------ common 2,048 starts
def final(a):
    t0, name = time.time(), json.load(open(OUT / 'learn.json'))['choice']
    assert not (EP / 'final.pt').exists(), 'the common starts are run once'
    fac, (z, u), box = json.load(open(D5.OUT / 'oracle.json'))['factor'], D5.common_draws(), {}
    nets = [evaluator(name) if n is None else D5.evaluator(n) if n[0] == 'E' else n for n in OLD]

    def make(A, C):
        box['on'] = D5.Online(A, C, z, u, nets, fac)
        return box['on']
    O, keep = D5.run(D5.Sim(2048, 4), FE.SEED, make)
    EP.mkdir(parents=True, exist_ok=True)
    torch.save(dict(O=O, idx=box['on'].index.view(4, -1).cpu(), name=name, differ=keep['differ'], steps=keep['steps'], seconds=round(time.time() - t0)), EP / 'final.pt')
    compare(a)


def verdict(X, name):
    """The goals of the instruction."""
    s, g = D5.brief(X[name]), gain(X[name], X['D4_Q'])['behind']
    r = dict(success=(s['all']['success'], s['all']['success'] >= .95), behind_depth=(s['behind']['depth'], s['behind']['depth'] <= .25), gain_behind=((g['gain'], g['error']), g['gain'] > 2 * g['error']), jerk=(s['all']['jerk'], s['all']['jerk'] <= 180),
             turns_back=(s['all']['turns_back'], s['all']['turns_back'] <= .05), stops=(s['all']['stops'], s['all']['stops'] <= .10))
    return {**{k: dict(value=v[0], reached=bool(v[1])) for k, v in r.items()}, 'all_reached': all(bool(v[1]) for v in r.values())}


def compare(a):
    x = torch.load(EP / 'final.pt', map_location='cpu', weights_only=False)
    new, O = x['name'], x['O']
    X = {(f'D5_{new}' if n is None else 'D5_E2' if n == 'E2' else n): o for n, o in zip(OLD, O)}
    c = torch.load(D5.EP / 'final.pt', map_location='cpu', weights_only=False)
    before, G, seen = c['X'], c['G'], {k: v.to(DEV) for k, v in c['seen'].items()}
    assert torch.equal(before['D4']['i_key'], O[0]['i_key'])
    me, side = f'D5_{new}', O[0]['i_side'].abs() * 180 / math.pi
    W = dict(all=side > -1, front=side < 45, side=(side >= 45) & (side < 135), behind=side >= 135)
    s = torch.cat((seen['policy'], seen['via']), -1)
    with torch.no_grad():
        net = evaluator(new)
        q = net(s, seen['decoded']).cpu()
        prob = torch.sigmoid(net.parts(s, seen['decoded'])[0]).cpu()
    ix = x['idx']
    old = {n: before[f'{n}_online'] for n in ('D4', 'D4_Q', 'D5_E2')}
    out = dict(run=run_info(), chosen=new, table={n: D5.brief(k) for n, k in X.items()}, verdict={n: verdict(X, n) for n in (me, 'D5_E2')}, gain_over_Q_of_kind={n: gain(k, X['D4_Q']) for n, k in X.items() if n != 'D4_Q'}, gain_over_E2=gain(X[me], X['D5_E2']), gain_over_D4=gain(X[me], X['D4']),
               offline={n: {w: D5.judge(v[m], G[m], ix[1][m]) for w, m in W.items()} for n, v in dict(E2=c['q']['E2'], **{new: q}).items()},
               note='offline: the returns of all 8 candidates as measured in stage 10', online_picks_the_same=round(float((ix[2] == q.argmax(1)).float().mean()), 4),
               as_in_stage_10={n: dict(same_candidate=round(float((torch.load(D5.EP / 'common.pt', map_location='cpu', weights_only=False)['idx'][{'D4': 0, 'D4_Q': 1, 'D5_E2': 3}[n]] == ix[OLD.index(n.replace('D5_', ''))]).float().mean()), 4), other_success=round(float((X[n]['true_success'] != k['true_success']).float().mean()), 4), mean_difference=round(float((X[n]['discounted'] - k['discounted']).mean()), 4)) for n, k in old.items()},
               picks={n: {w: [round(float((ix[i][m] == j).float().mean()), 3) for j in range(K)] for w, m in W.items()} for i, n in enumerate(X)}, same_pick_as_E2=round(float((ix[2] == ix[3]).float().mean()), 3), common_success=D5.common(X, tuple(X)),
               predicted_success_of_the_pick=round(float(prob[torch.arange(2048), ix[2]].mean()), 4), starts_differ=max(x['differ'].values()), transitions=x['steps'], seconds=x['seconds'])
    t, one = [], [v[:1] for v in (s, seen['decoded'])]
    with torch.no_grad():
        for _ in range(200):
            t0 = time.perf_counter()
            net(*one).argmax(1).item()
            t.append(1000 * (time.perf_counter() - t0))
    out['inference_ms'] = round(float(torch.tensor(t[50:]).median()), 2)
    json.dump(out, open(OUT / 'final.json', 'w'), indent=1)
    for n, r in out['table'].items():
        for w in ('all', 'behind'):
            print('FINAL', f'{n:8s} {w:7s}', {i: r[w][i] for i in ('success', 'depth', 'below_20cm', 'jerk', 'hold_speed', 'turns_back', 'stops', 'fluent', 'discounted')}, flush=True)
    for n in out:
        if n not in ('run', 'table'):
            print('FINAL', n, json.dumps(out[n]), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('learn', 'final', 'compare'))
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    globals()[a.what](a)
    if a.what == 'final':
        FE.leave()
