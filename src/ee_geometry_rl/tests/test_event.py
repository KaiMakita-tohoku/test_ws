"""python -m ee_geometry_rl.tests.test_event        method C without the simulator: gripper = reference + error, holds at chosen moments"""
import math

import torch

from .. import config as K
from .. import event as X
from .. import trajectory as T
from .test_all import starts

import actor5 as A
import motion as M

DEV = K.DEV
gen = lambda i: torch.Generator(device=DEV).manual_seed(i)


def run(s, actor, when, seed=0, error=0., first=None, sure=False):
    """when [N]: seconds between the planned grasp and the hold (inf: never)."""
    ep = X.Episode(s, actor, gen(seed), sure, first)
    before = [r.clone() for r in ep.R]
    g, L = gen(99), ep.R[0].shape[1]
    for n in range(L - 1):
        if n >= int(ep.end.max()):
            break
        t = (n + 1) * .01
        e = lambda k: ep.R[k][:, n, :4] + error * torch.randn(ep.N, 4, device=DEV, generator=g)
        f = torch.ones(ep.N, device=DEV)
        ep.behind(n, t >= ep.tg + when - 1e-4, dict(p=e(0), v=e(1), a=e(2), ir=f, opening=.6 * f, state=2 * f))
    return ep, before


def some(n=512):
    s = starts()
    s['v0'], s['a0'] = s['v0'].clone(), s['a0'].clone()
    s['v0'][:60], s['a0'][:60] = 0., 0.
    return s


def test_hold_early_and_late():
    s, a = some(), X.Actor().to(DEV)
    n = len(s['top'])
    when = torch.linspace(-.25, 1.1, n, device=DEV)
    when[::8] = math.inf
    ep, before = run(s, a, when, error=.02)
    ok = ep.fine & (ep.hold >= 0) & ep.good
    assert ep.calls > 50, 'asked at many different moments'
    assert int(ok.sum()) > 200 and not bool((ep.hold[::8] >= 0).any())
    r, h = torch.arange(n, device=DEV), ep.hold
    # before the hold nothing changes, whatever is measured
    on = torch.arange(before[0].shape[1], device=DEV)[None] <= torch.where(h >= 0, h, 10 ** 6)[:, None]
    assert all(float(((q - b) * on[..., None]).abs().max()) == 0. for q, b in zip(ep.R, before))
    # C2 at the hold: the next sample is where speed, acceleration and jerk say
    p, v, c, j = (q[r, h.clamp_min(0)] for q in ep.R)
    p1, v1, c1, j1 = (q[r, (h + 1).clamp_min(0)] for q in ep.R)
    lim = M.limits(s['v_max'])
    d = ((p1 - p - .01 * v).abs().amax(1), (v1 - v - .01 * c).abs().amax(1), M.groups(c1 - c)[:, :3] / lim[:, 2, :3] / .01)
    assert float(d[0][ok].max()) < 5e-4 and float(d[1][ok].max()) < 3e-3 and float(d[2][ok].max()) < 1.02, [float(x[ok].max()) for x in d]
    early, slowing = when < 0, when > X.GLIDE
    assert int((ok & early).sum()) > 30 and int((ok & slowing).sum()) > 30 and int((ok[:60]).sum()) > 20, 'early, late and still starts'
    print('acceleration taken over at the hold, largest', round(float(c[ok][:, :2].norm(dim=1).max()), 2), 'm/s2; jump of the jerk there, median / largest', round(float((j1 - j)[ok][:, :3].norm(dim=1).median()), 2), round(float((j1 - j)[ok][:, :3].norm(dim=1).max()), 2), 'm/s3')
    # limits on everything that is run
    t = torch.arange(ep.R[0].shape[1], device=DEV)[None] < ep.end[:, None]
    for o, q in enumerate(ep.R[1:]):
        x = ((M.groups(q)[..., :3] / lim[:, o, :3][:, None]).amax(-1) * t).amax(1)
        assert float(x[ep.fine].max()) < 1.02, (o, float(x[ep.fine].max()))
    # it does not stop between grasp and leaving when the hold comes in time
    sp = ep.R[1][..., :2].norm(dim=-1)
    k = torch.arange(sp.shape[1], device=DEV)[None]
    near = (k >= (ep.tg * 100)[:, None]) & (k <= (h + 1)[:, None])
    m = ok & (when >= 0) & (when <= X.GLIDE)
    assert float(torch.where(near, sp, 9.).amin(1)[m].min()) > .15
    # without a hold: stands still at the end, not later than the time out
    none = ep.fine & (h < 0)
    e = ep.end - 1
    assert float(sp[r, e][none].max()) < 1e-3 and bool((ep.end[none] <= ((ep.tg[none] + X.TIMEOUT) * 100).round() + 1).all())
    far = (ep.R[0][r, e, :2] - s['obj'][:, :2]).norm(dim=1)[none]
    print('without a hold it goes on for at most', round(float(far.max()), 2), 'm')
    assert float(far.max()) < .75 * (X.GLIDE + X.SLOW / 2) + .06


def test_leaving_numbers_do_not_touch_the_approach():
    s, a = some(), X.Actor().to(DEV)
    o = X.Episode(s, a, gen(0))
    x = o.x1.clone()
    x[:, X.LEAVE] = torch.randn_like(x[:, X.LEAVE])
    q = X.Episode(s, a, gen(0), first=(o.k, None, x))
    assert all(torch.equal(u, w) for u, w in zip(o.R, q.R)) and torch.equal(o.tg, q.tg)
    p, v, c = (r[:, 50] for r in o.R[:3])
    y = o.x1.clone()
    m1 = X.second_curve(s, y, p, v, c, torch.full((len(p),), 1., device=DEV))[0]
    keep = [i for i in range(M.SIZE) if i not in X.LEAVE]
    y[:, keep] = torch.randn_like(y[:, keep])
    m2 = X.second_curve(s, y, p, v, c, torch.full((len(p),), 1., device=DEV))[0]
    assert torch.equal(m1.c, m2.c), 'numbers of the approach change the leaving'


def test_probabilities():
    s, a = some(), X.Actor().to(DEV)
    ep, _ = run(s, a, torch.full((512,), .2, device=DEV))
    total, second = torch.randn(512, device=DEV), torch.randn(512, device=DEV)
    b = X.batch(ep, total, second, ep.hold >= 0)
    d = a.dist(b['o'])
    i, h = torch.arange(len(b['k']), device=DEV), torch.where(b['k'] == 3, 0, b['k'])
    n = torch.distributions.Normal(d['mean'][i, h, 0], d['log_std'][i, h, 0].exp())
    want = (n.log_prob(b['x']) * a.use[b['k']]).sum(1) + torch.where(b['k'] == 3, 0., d['kind'][i, h])
    assert float((a.log_prob(d, b['k'], b['c'], b['x']) - want).abs().max()) < 1e-3
    y = torch.where(a.use[b['k']], b['x'], 9.)
    assert torch.equal(a.log_prob(d, b['k'], b['c'], y), a.log_prob(d, b['k'], b['c'], b['x'])), 'unused numbers count'
    assert not bool((a.use[:3] & a.use[3]).any()) and int(a.use[3].sum()) == 12
    # entropy and KL against samples
    e = {q: v + .05 * torch.randn_like(v) if q in ('mean', 'log_std') else torch.log_softmax(v + .2 * torch.randn_like(v), -1) if q == 'kind' else v for q, v in d.items()}
    one = {q: v[:1].expand(200000, *v.shape[1:]) for q, v in d.items()}
    two = {q: v[:1].expand(200000, *v.shape[1:]) for q, v in e.items()}
    for sec in (False, True):
        k, c, x = a.head.draw(one, gen(1), sec)
        l1, l2 = a.log_prob(one, k, c, x), a.log_prob(two, k, c, x)
        hc, hn = a.head.entropies({q: v[:1] for q, v in d.items()}, (k[:1], c[:1], x[:1]))
        kl, _ = a.kl({q: v[:1] for q, v in d.items()}, {q: v[:1] for q, v in e.items()}, (k[:1], c[:1], x[:1]))
        assert abs(float(-l1.mean()) - float(hc + hn)) < .05 and abs(float((l1 - l2).mean()) - float(kl)) < .03, (sec, float(-l1.mean()), float(hc + hn), float((l1 - l2).mean()), float(kl))
    opt = torch.optim.Adam(a.parameters(), 3e-4)
    u = A.update(a, opt, b['o'], b['k'], b['c'], b['x'], b['a'], clip=.2, kl_stop=.1, gen=gen(2))
    assert u['log_prob_error_before'] < 1e-4 and u['steps'] > 0
    # only first decisions: nothing of the second one is learned (its numbers have no gradient)
    a2 = X.Actor().to(DEV)
    m = b['k'] < 3
    l = a2.log_prob(a2.dist(b['o'][m]), b['k'][m], b['c'][m], b['x'][m]).sum()
    l.backward()
    assert float(a2.head.log_std.grad[0, X.LEAVE].abs().max()) == 0.
    print('update', {q: round(v, 4) for q, v in u.items()})


def test_rewards():
    s, a = some(), X.Actor().to(DEV)
    when = torch.full((512,), .2, device=DEV)
    when[::4] = math.inf
    ep, _ = run(s, a, when)
    n = 512
    held, z = ep.hold >= 0, torch.zeros(n, device=DEV)
    P = ep.plan()
    on = torch.arange(P['R'][3].shape[1], device=DEV)[None] < ep.end[:, None]
    J = P['R'][3].square()
    j = dict(held_after=held & ep.good, slowest=z + .4, turn=z, why=torch.where(held, 0, 3), contact=z, jerk=(J[..., :3].sum(-1) * on).sum(1) * .01, jerk_yaw=(J[..., 3] * on).sum(1) * .01)
    total, second, reached, part, geo = X.rewards(ep, j)
    assert torch.equal(reached, held)
    ok, bad, never = held & ep.good, held & ~ep.good, ep.fine & ~held
    assert float(total[ok].min()) > float(total[never].max()) + .1, 'not holding must never pay'
    assert float((total[bad] - X.WORST).abs().max()) < 1e-5 if bad.any() else True
    assert float((total[~ep.fine] - X.WORST).abs().max()) < 1e-5
    assert float(total[never].max()) <= -(K.W['time'] * K.LONGEST + K.W['jerk'] + K.W['yaw']) + 1e-5
    # the two add up: what was settled before is the reward of an episode that ends at the hold, without grasp
    before = total - second
    assert bool((before[ok] <= 0).all()) and float(before[ok].min()) > -1.01
    # a better leaving changes both by the same amount
    g2 = dict(j, slowest=z + .1)
    t2, s2, *_ = X.rewards(ep, g2)
    assert float(((total - t2) - (second - s2))[ok].abs().max()) < 1e-5
    # costs before the hold are not the business of the second decision: the same hold and leaving, another past
    print('reward: held', round(float(total[ok].mean()), 3), 'never', round(float(total[never].mean()), 3), 'second decision', round(float(second[ok].mean()), 3), 'leavings that could not be planned', int(bad.sum()), 'of', int(held.sum()))


def test_old_models_unchanged():
    from .. import evaluate as E
    import train5 as T5
    s = T5.ready(torch.load(K.OLD_CACHE / 'starts_T.pt', weights_only=False))
    keep = K.form()
    for r in ('g1', 'g2'):
        a = E.policy(r, '25')
        with torch.no_grad():
            k, _, x = a.most_likely(T.observe(s))
            P = T.plans(s, k, x)
        c = torch.load(K.OLD_CACHE / f'cand_G_{r}_25.pt', map_location='cpu', weights_only=False)
        assert torch.equal(P['R'][0].cpu(), c['motion']['pref']) and torch.equal(P['fine'].cpu(), c['some']), r
    vars(K).update(keep)


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(), print('ok', k, flush=True)
