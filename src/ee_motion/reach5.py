"""F1 with pitch: share of whole-body poses that fit at the table for a TCP pose with a GIVEN pitch (not the best over pitches). The meaning is that of ee_reachability/reward_fit.py: poses with the gripper within +-2.5 deg of the pitch and
+-5 deg of roll, free of itself, standing; share of them more than 1 cm away from the table (board and legs); times 0 .. 1 where at this height and pitch hardly any pose exists at all. The old F1 has a level gripper built in: it is not used for pitched paths.

  python reach5.py fit       -> cache/f1_pitch.pt, results/f1_pitch.json
  python reach5.py test      -> results/f1_pitch_test.json: nothing of the fit is used again: other whole-body poses (seeds), pitches and heights between the cells, tables outside of the sizes and heights of the fit, another shape of the legs, and poses
                                on the candidate motions (starts drawn later). `missed`: places where really hardly anything fits (share below 2 %, or cost of the reward above 0.5) that F1 calls free (cost below 0.05)
  python reach5.py motions   -> results/f1_pitch_motions.json: cost along whole motions against the whole-body search (candidates.py): infeasible motions that F1 does not see"""
import json
import math
import sys
import time

import torch
from torch import nn

import whole as B
from pose import HERE
from fast import DZ, Fast, canon  # noqa: E402  (ee_reachability)
from reward_fit import FLOOR, F1 as Old, draw  # noqa: E402

DEV, D = 'cuda:0', math.pi / 180
CENTRES = tuple(range(-30, 31, 5))
Z = tuple(round(.60 + .04 * i, 2) for i in range(15))                       # heights of the TCP with poses of their own (0.60 .. 1.16 m), linear between


class Fast5(Fast):
    """The quick test of ee_reachability with a set of poses per pitch."""

    def __init__(self, n=768, cube=.035):
        super().__init__('C2', n=n, cube=cube)
        self.yield_ = {}

    def poses(self, b):
        """b: (index of the height, index of the pitch)."""
        if b not in self.lib:
            z, c = Z[b[0]], CENTRES[b[1]] * D
            m = 3 * self.n + 2500
            q, s, W, T = B.pitched(self.R.r, m, 'C2', z, c - 2.5 * D, c + 2.5 * D, seed=1000 * b[0] + b[1], roll=5 * D, steps=12)
            if not len(q):
                self.yield_[b], self.lib[b] = 0., torch.zeros(0, self.count, 3, device=DEV)
                return self.lib[b]
            o = self.R.own(q, s, W)
            i = (o > self.R.S.margin).nonzero()[:, 0]
            self.yield_[b] = len(i) / m
            i = i[:self.n]
            if not len(i):
                self.lib[b] = torch.zeros(0, self.count, 3, device=DEV)
                return self.lib[b]
            q, s, W, T = q[i], s[i], W[i], T[i]
            A = self.R.S.poses(q, s)
            X = torch.cat([x @ (W @ A[body])[:, :3, :3].transpose(1, 2) + (W @ A[body])[:, None, :3, 3] for _, body, x in self.pts], 1)
            y = -torch.atan2(T[:, 1, 0], T[:, 0, 0])
            c_, sn = torch.cos(y)[:, None], torch.sin(y)[:, None]
            d = X[..., :2] - T[:, None, :2, 3]
            self.lib[b] = torch.stack((c_ * d[..., 0] - sn * d[..., 1], sn * d[..., 0] + c_ * d[..., 1], X[..., 2]), -1)
        return self.lib[b]

    def share(self, l, yaw, z, size, top, iz, ip, chunk=24):
        """Share of the poses of the cell (iz, ip) that fit; the height inside the cell moves the upper body."""
        out = torch.zeros(len(l), device=DEV)
        cell = iz * len(CENTRES) + ip
        for c in cell.unique().tolist():
            b = (c // len(CENTRES), c % len(CENTRES))
            X = self.poses(b)
            if not len(X):
                continue
            ix = (cell == c).nonzero()[:, 0]
            for k in range(0, len(ix), chunk):
                i = ix[k:k + chunk]
                co, s = torch.cos(yaw[i])[:, None, None], torch.sin(yaw[i])[:, None, None]
                x, y = co * X[None, ..., 0] - s * X[None, ..., 1] + l[i, 0, None, None], s * X[None, ..., 0] + co * X[None, ..., 1] + l[i, 1, None, None]
                zz = X[None, ..., 2] + (z[i] - Z[b[0]])[:, None, None] * (X[None, ..., 2] > .3)
                h, t, w = size[i] / 2, top[i][:, None, None], .03
                ex, ey = x.abs() - h[:, 0, None, None], y.abs() - h[:, 1, None, None]
                d = torch.minimum(self._box(ex, ey, (zz - t + w / 2).abs() - w / 2), self._box((ex + .05).abs() - .02, (ey + .05).abs() - .02, zz - t + w))
                out[i] = (d.amin(-1) > self.margin).float().mean(1)
        return out


class Net5(nn.Module):
    def __init__(self, m=192):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(26, m), nn.SiLU(), nn.Linear(m, m), nn.SiLU(), nn.Linear(m, m), nn.SiLU(), nn.Linear(m, 1))

    @staticmethod
    def features(l, yaw, z, size, top, pitch):
        h = size / 2
        a, s, y, w, c = canon(l, yaw, size)
        out = (l.abs() - h).clamp_min(0).norm(dim=-1)
        k = (w / 2 - s).clamp(-.4, .4), (w / 2 + s).clamp(-.4, .4)
        p, cy, sy, d = pitch / (30 * D), torch.cos(y), torch.sin(y), a.clamp(-1, 1) / .3
        return torch.stack((d, (c - a).clamp(-1, 1) / .6, k[0] / .3, k[1] / .3, cy, sy, torch.cos(2 * y), torch.sin(2 * y), (z - top - .15) / .15, (top - .775) / .1, d * cy, d * sy, k[0] * sy / .3, k[1] * sy / .3, w - 1, c - 1, out / .4, (z - top).clamp(0, .1) / .05,
                            p, p * p, p * cy, p * sy, p * d, p * cy * d, p * (z - top - .15) / .15, (z - .9) / .15), 1)

    def forward(self, *q):
        return self.net(self.features(*q))[:, 0]


def fit(n=100_000):
    t0 = time.time()
    F = Fast5()
    l, yaw, z, size, top = draw(n, 1.75, 0)
    g = torch.Generator(device=DEV).manual_seed(1)
    pitch = (-32.5 + 65 * torch.rand(n, generator=g, device=DEV)) * D
    pitch[torch.rand(n, generator=g, device=DEV) < .15] = 0.
    iz = torch.stack([(z - q).abs() for q in Z]).argmin(0)
    ip = torch.stack([(pitch - q * D).abs() for q in CENTRES]).argmin(0)
    S = F.share(l, yaw, z, size, top, iz, ip)
    # the pitch inside a cell is taken as its centre: the net is taught with the centre, so that it learns between them
    pt = torch.tensor(CENTRES, device=DEV)[ip] * D
    Yz = torch.tensor([[F.yield_.get((i, j), float('nan')) for j in range(len(CENTRES))] for i in range(len(Z))], device=DEV)
    for i, j in torch.isnan(Yz).nonzero().tolist():
        F.poses((i, j))
        Yz[i, j] = F.yield_[(i, j)]
    print('places', n, round(time.time() - t0), 's; poses found per height (rows) and pitch', flush=True)
    for i, r in enumerate(Yz.tolist()):
        print('  ', Z[i], [round(x, 3) for x in r])
    X, Y, m = Net5.features(l, yaw, z, size, top, pt), torch.log(S + FLOOR), n * 9 // 10
    torch.manual_seed(0)
    net, steps = Net5().to(DEV), 16000
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(m, (4096,), device=DEV)
        loss = nn.functional.smooth_l1_loss(net.net(X[i])[:, 0], Y[i])
        opt.zero_grad(), loss.backward(), opt.step(), sch.step()
    with torch.no_grad():
        p = net.net(X[m:])[:, 0]
    s, t = (p.exp() - FLOOR).clamp(0, 1), S[m:]
    torch.save(dict(net=net.state_dict(), yields=Yz), HERE / 'cache/f1_pitch.pt')
    low = t < .02
    info = dict(places=m, left_out=n - m, seconds=round(time.time() - t0), correlation_log=round(float(torch.corrcoef(torch.stack((p, Y[m:])))[0, 1]), 3), mean_error_of_the_share=round(float((s - t).abs().mean()), 4), share_below_2_percent=round(float(low.float().mean()), 3), of_these_said_above_5_percent=round(float((s[low] > .05).float().mean()), 4), said_below_2_percent_but_above_5=round(float((t[s < .02] > .05).float().mean()), 4), by_pitch={})
    old = Old()
    i = torch.arange(m, n, device=DEV)
    f0 = old(l[i], yaw[i], z[i], size[i], top[i])
    f5 = F1Pitch()(l[i], yaw[i], z[i], size[i], top[i], pt[i])
    true = S[i] * scale(Yz, z[i], pt[i])
    for c in CENTRES:
        k = (pt[i] - c * D).abs() < 1e-3
        cost = lambda f: ((.1 - f) / .1).clamp_min(0).square()
        co = lambda a: round(float(torch.corrcoef(torch.stack((cost(a[k]), cost(true[k]))))[0, 1]), 3)
        info['by_pitch'][c] = dict(n=int(k.sum()), mean_share=round(float(true[k].mean()), 4), cost_correlation_new=co(f5), cost_correlation_old_level_F1=co(f0), mean_cost=[round(float(cost(x[k]).mean()), 4) for x in (true, f5, f0)], columns='true, new, old')
    json.dump(info, open(HERE / 'results/f1_pitch.json', 'w'), indent=1)
    print(json.dumps(info, indent=0), flush=True)


def exact(F, l, yaw, size, top, z, pitch, seed, column=False, n=1024, chunk=32, inset=.05):
    """Share x scale at one height and pitch from a fresh set of poses. column: one foot in the middle (0.4 x 0.4 m) instead of four legs."""
    m = 3 * n + 2500
    q, s, W, T = B.pitched(F.R.r, m, 'C2', z, pitch - 2.5 * D, pitch + 2.5 * D, seed=seed, roll=5 * D, steps=12)
    if len(q):
        o = F.R.own(q, s, W)
        i = (o > F.R.S.margin).nonzero()[:, 0]
    if not len(q) or not len(i):
        return torch.zeros(len(l), device=DEV)
    y = min(1., len(i) / m / .10)
    i = i[:n]
    q, s, W, T = q[i], s[i], W[i], T[i]
    A = F.R.S.poses(q, s)
    X = torch.cat([x @ (W @ A[body])[:, :3, :3].transpose(1, 2) + (W @ A[body])[:, None, :3, 3] for _, body, x in F.pts], 1)
    a = -torch.atan2(T[:, 1, 0], T[:, 0, 0])
    c_, sn, d = torch.cos(a)[:, None], torch.sin(a)[:, None], X[..., :2] - T[:, None, :2, 3]
    X = torch.stack((c_ * d[..., 0] - sn * d[..., 1], sn * d[..., 0] + c_ * d[..., 1], X[..., 2]), -1)
    out = []
    for i in torch.arange(len(l), device=DEV).split(chunk):
        co, s_ = torch.cos(yaw[i])[:, None, None], torch.sin(yaw[i])[:, None, None]
        x, y_ = co * X[None, ..., 0] - s_ * X[None, ..., 1] + l[i, 0, None, None], s_ * X[None, ..., 0] + co * X[None, ..., 1] + l[i, 1, None, None]
        h, t, w = size[i] / 2, top[i][:, None, None], .03
        ex, ey, zz = x.abs() - h[:, 0, None, None], y_.abs() - h[:, 1, None, None], X[None, ..., 2]
        leg = F._box(x.abs() - .2, y_.abs() - .2, zz - t + w) if column else F._box((ex + inset).abs() - .02, (ey + inset).abs() - .02, zz - t + w)
        out.append((torch.minimum(F._box(ex, ey, (zz - t + w / 2).abs() - w / 2), leg).amin(-1) > F.margin).float().mean(1))
    return torch.cat(out) * y


def judge(true, said):
    cost = lambda f: ((.1 - f) / .1).clamp_min(0).square()
    a, b, low = cost(true), cost(said), true < .02
    r = lambda x: round(float(x), 4)
    return dict(n=len(true), cost_correlation=r(torch.corrcoef(torch.stack((a, b)))[0, 1]), mean_error_of_the_cost=r((a - b).abs().mean()), bias_of_the_cost=r((b - a).mean()), hardly_anything_fits=r(low.float().mean()), missed_of_these=r((b[low] < .05).float().mean()) if low.any() else None, cost_above_05=r((a > .5).float().mean()), missed_of_these_2=r((b[a > .5] < .05).float().mean()), false_alarms_of_the_free=r((b[a < .05] > .5).float().mean()))


def test(cells=36, per=420):
    F, f1, g = Fast5(n=16), F1Pitch(), torch.Generator(device=DEV).manual_seed(99)
    u = lambda a, b, *s: a + (b - a) * torch.rand(*s, generator=g, device=DEV)
    kinds = dict(same_ranges=dict(w=(.4, 2.), d=(.4, 1.6), top=(.60, .95)), larger_tables=dict(w=(2., 2.6), d=(1.6, 2.2), top=(.60, .95)), narrow_tables=dict(w=(.6, 1.6), d=(.25, .4), top=(.60, .95)), lower=dict(w=(.4, 2.), d=(.4, 1.6), top=(.52, .60)), higher=dict(w=(.4, 2.), d=(.4, 1.6), top=(.95, 1.02)), legs_20_cm_in=dict(w=(.8, 2.), d=(.8, 1.6), top=(.60, .95), inset=.20), one_foot_in_the_middle=dict(w=(.6, 2.), d=(.6, 1.6), top=(.60, .95), column=True))
    out, t0 = dict(note='fresh whole-body poses, pitch and height drawn freely', cells=cells), time.time()
    for name, k in kinds.items():
        T, S_, Pt = [], [], []
        for c in range(cells):
            z, p = float(u(.66, 1.10, 1)), float(u(-30, 30, 1)) * D
            size = torch.stack((u(*k['w'], per), u(*k['d'], per)), 1)
            lo, hi = k['top']
            z = max(z, lo + .04)
            top = u(max(lo, z - .45), min(hi, z - .03), per) if z - .03 > max(lo, z - .45) else torch.full((per,), max(lo, z - .45), device=DEV)
            l, yaw = torch.stack([u(-1, 1, per) * (size[:, i] / 2 + .30) for i in (0, 1)], 1), u(-math.pi, math.pi, per)
            T.append(exact(F, l, yaw, size, top, z, p, 5000 + c, k.get('column', False), inset=k.get('inset', .05)))
            S_.append(f1(l, yaw, torch.full_like(top, z), size, top, torch.full_like(top, p)))
            Pt.append(torch.full_like(top, p))
        T, S_, Pt = torch.cat(T), torch.cat(S_), torch.cat(Pt)
        out[name] = judge(T, S_)
        if name == 'same_ranges':
            out['by_pitch'] = {f'{a} .. {a + 15}': judge(T[m], S_[m]) for a in (-30, -15, 0, 15) for m in [(Pt >= a * D) & (Pt < (a + 15) * D)]}
        print('TEST', name, out[name], round(time.time() - t0), 's', flush=True)
    # poses on motions: near the table, S3a, N1, N2 of the 128 new starts
    for name in ('S3a', 'N1', 'N2'):
        c = torch.load(HERE / f'cache/cand_{name}.pt', weights_only=False)
        p, s = c['motion']['pref'], c['scene']
        p = torch.nn.functional.pad(p, (0, 5 - p.shape[-1]))
        i = torch.randint(len(p), (400_000,), generator=torch.Generator().manual_seed(3))
        k = (torch.rand(len(i), generator=torch.Generator().manual_seed(4)) * c['ticks'][i]).long()
        q = p[i, k].to(DEV)
        sc = {a: v[i].to(DEV) for a, v in s.items() if a in ('centre', 'tyaw', 'half', 'top')}
        d, co, sn = q[:, :2] - sc['centre'], torch.cos(sc['tyaw']), torch.sin(sc['tyaw'])
        l = torch.stack((co * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + co * d[:, 1]), 1)
        near = ((l.abs() - sc['half']).clamp_min(0).norm(dim=-1) < .3) & (q[:, 2] > .62) & (q[:, 2] < 1.14)
        zc, pc = (q[:, 2] / .02).round().long(), (q[:, 4] / (4 * D)).round().long()
        cell = zc * 100 + pc + 50
        cell[~near] = -1
        u_, n_ = cell[near].unique(return_counts=True)
        T, S_ = [], []
        for a in u_[n_.argsort(descending=True)][:40 if name == 'N2' else 20].tolist():
            m = (cell == a).nonzero()[:250, 0]
            z, pt = (a // 100) * .02, (a % 100 - 50) * 4 * D
            T.append(exact(F, l[m], q[m, 3] - sc['tyaw'][m], 2 * sc['half'][m], sc['top'][m] + z - q[m, 2], z, pt, 9000 + a))      # the table is shifted by the rest of the height
            S_.append(f1(l[m], q[m, 3] - sc['tyaw'][m], q[m, 2], 2 * sc['half'][m], sc['top'][m], q[m, 4]))
        out[f'on_motions_{name}'] = judge(torch.cat(T), torch.cat(S_))
        print('TEST motions', name, out[f'on_motions_{name}'], flush=True)
    out['seconds'] = round(time.time() - t0)
    json.dump(out, open(HERE / 'results/f1_pitch_test.json', 'w'), indent=1)


def along(c, f1):
    """A file of candidates -> cost along every motion [points], f every 0.05 s (1 behind the end)."""
    p, s, n = c['motion']['pref'][:, ::5].to(DEV), {k: v.to(DEV) for k, v in c['scene'].items() if k in ('centre', 'tyaw', 'half', 'top')}, len(c['ticks'])
    p = torch.nn.functional.pad(p, (0, 5 - p.shape[-1]))
    L = p.shape[1]
    r, q = lambda x: x.repeat_interleave(L, 0), p.reshape(-1, 5)
    d, co, sn = q[:, :2] - r(s['centre']), torch.cos(r(s['tyaw'])), torch.sin(r(s['tyaw']))
    f = f1(torch.stack((co * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + co * d[:, 1]), 1), q[:, 3] - r(s['tyaw']), q[:, 2], r(2 * s['half']), r(s['top']), q[:, 4]).view(n, L)
    f = torch.where(torch.arange(L, device=DEV)[None] * 5 < c['ticks'].to(DEV)[:, None], f, 1.)
    return (10 * ((.1 - f) / .1).clamp_min(0).square().sum(1) * .05).cpu(), f.cpu()


def motions(names=('S1b', 'S3a', 'N1', 'N2')):
    from evaluator import auc
    f1, out = F1Pitch(), dict(note='cost: points along the motion, 10 x integral of the lack. Threshold chosen on even starts (largest F-measure for infeasible), judged on odd ones. infeasible: no whole-body motion found by the search (not proved impossible)')
    Y, C, E, M_ = [], [], [], []
    for name in names:
        c, W = torch.load(HERE / f'cache/cand_{name}.pt', weights_only=False), torch.load(HERE / f'cache/whole_{name}.pt', weights_only=False)
        cost, n = along(c, f1)[0], len(c['ticks'])
        bad, even = W['measures']['ok'] == 0, (torch.arange(n) % c['starts']) % 2 == 0
        out[name] = report_(cost, bad, even, auc)
        Y.append(bad), C.append(cost), E.append(even)
    out['together'] = report_(torch.cat(C), torch.cat(Y), torch.cat(E), auc)
    json.dump(out, open(HERE / 'results/f1_pitch_motions.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


def report_(cost, bad, even, auc):
    t = cost[even].unique()
    t = t[:: max(1, len(t) // 400)]
    a = cost[even][None] >= t[:, None]
    tp = (a & bad[even]).sum(1).float()
    th = float(t[(2 * tp / (a.sum(1) + bad[even].sum()).clamp_min(1)).argmax()])
    c, b = cost[~even], bad[~even]
    r = lambda x: round(float(x), 4)
    f = lambda th: dict(threshold_points=round(th, 3), infeasible_missed=r((c[b] < th).float().mean()), feasible_called_infeasible=r((c[~b] >= th).float().mean()), infeasible_among_those_called_feasible=r(b[c < th].float().mean()))
    return dict(n=len(c), infeasible=r(b.float().mean()), auc=r(auc(c, b)), chosen=f(th), free_of_cost=f(.05))


def scale(Y, z, pitch, full=.10):
    """0 .. 1: do poses exist at all at this height and pitch (linear between the cells; 0 beyond the heights)."""
    y = (Y / full).clamp(0, 1)
    y = torch.nn.functional.pad(y, (0, 0, 0, 2))                            # nothing above
    a, b = (z - Z[0]) / (Z[1] - Z[0]), ((pitch / D - CENTRES[0]) / 5).clamp(0, len(CENTRES) - 1.001)
    i, j = a.floor().long(), b.floor().long()
    u, v = a - i, b - j
    ok = (i >= -1)
    i0, i1 = i.clamp(0, len(y) - 1), (i + 1).clamp(0, len(y) - 1)
    f = lambda q: y[q, j] * (1 - v) + y[q, j + 1] * v
    return torch.where(ok, torch.where(i < 0, 0. * u, f(i0)) * (1 - u) + f(i1) * u, 0. * u)


class F1Pitch:
    """f in 0 .. 1 at TCP poses in the frame of the table, pitch in rad (beyond +-32.5 deg: 0, nothing known)."""
    reach = 1.75

    def __init__(self):
        d = torch.load(HERE / 'cache/f1_pitch.pt', map_location=DEV, weights_only=False)
        self.net, self.Y = Net5().to(DEV).eval(), d['yields']
        self.net.load_state_dict(d['net'])

    def __call__(self, l, yaw, z, size, top, pitch, chunk=2_000_000):
        out = []
        with torch.no_grad():
            for k in range(0, len(l), chunk):
                i = slice(k, k + chunk)
                s = (self.net(l[i], yaw[i], z[i], size[i], top[i], pitch[i]).exp() - FLOOR).clamp(0, 1)
                far = (l[i].abs() - size[i] / 2).clamp_min(0).norm(dim=-1) > self.reach
                out.append(torch.where(far, 1., s) * scale(self.Y, z[i], pitch[i]) * (pitch[i].abs() <= 32.6 * D))
        return torch.cat(out)


if __name__ == '__main__':
    dict(fit=fit, test=test, motions=motions)[sys.argv[1] if len(sys.argv) > 1 else 'fit']()
