"""python reward_fit.py    F1 for the reward: share of whole-body poses that fit, everywhere the TCP may go -> cache/light_reward.pt, results/reward_fit.json

Against the network of evaluator.py: tables 0.4 - 2.0 x 0.4 - 1.6 m, 0.60 - 0.95 m high; TCP from 4 cm below to 55 cm above the board and as far away as any part of the robot can still touch the table; two outputs: legs known | nothing
known below the board (everything below it counts as occupied). f = share x g(height); g: how many poses exist at all at this height without a table (level gripper, free of itself, standing), 0 where none was found:
heights without data are not taken for safe."""
import json
import math
import time

import torch
from torch import nn

import fast
import library
from fast import DEV, DZ, Fast, canon
from model import HERE

FLOOR = 2e-3


def yields(R, n=6000):
    """Share of random poses at a height that hold level, free of themselves, standing (C2), relative to the best height."""
    z = torch.arange(.56, 1.321, .02)
    y = []
    for h in z.tolist():
        q, s, W, T = library.poses(R.r, n, 'C2', R.tol, h, seed=5)
        y.append(float((R.own(q, s, W) > R.S.margin).float().sum()) / n if len(q) else 0.)
    y = torch.tensor(y)
    return z, y


class Net(nn.Module):
    def __init__(self, m=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(18, m), nn.SiLU(), nn.Linear(m, m), nn.SiLU(), nn.Linear(m, m), nn.SiLU(), nn.Linear(m, 2))

    @staticmethod
    def features(l, yaw, z, size, top):
        h = size / 2
        a, s, y, w, c = canon(l, yaw, size)
        out = (l.abs() - h).clamp_min(0).norm(dim=-1)
        k = (w / 2 - s).clamp(-.4, .4), (w / 2 + s).clamp(-.4, .4)
        return torch.stack((a.clamp(-1, 1) / .3, (c - a).clamp(-1, 1) / .6, k[0] / .3, k[1] / .3, torch.cos(y), torch.sin(y), torch.cos(2 * y), torch.sin(2 * y), (z - top - .15) / .15, (top - .775) / .1, a.clamp(-1, 1) / .3 * torch.cos(y), a.clamp(-1, 1) / .3 * torch.sin(y),
                            k[0] * torch.sin(y) / .3, k[1] * torch.sin(y) / .3, w - 1, c - 1, out / .4, (z - top).clamp(0, .1) / .05), 1)

    def forward(self, *q):
        return self.net(self.features(*q))


def draw(n, reach, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    u = lambda a, b: a + (b - a) * torch.rand(n, generator=g, device=DEV)
    size, top = torch.stack((u(.4, 2.), u(.4, 1.6)), 1), u(.60, .95)
    wide = torch.stack([u(-1, 1) * (size[:, i] / 2 + reach) for i in (0, 1)], 1)
    near = torch.stack([u(-1, 1) * (size[:, i] / 2 + .35) for i in (0, 1)], 1)
    edge = torch.stack([u(-1, 1) * size[:, i] / 2 for i in (0, 1)], 1)
    k, a = torch.randint(4, (n,), generator=g, device=DEV), u(-.1, .4)
    for i in range(4):
        on = k == i
        edge[on, i % 2] = (1. if i < 2 else -1.) * (size[on, i % 2] / 2 - a[on])
    p = u(0, 1)[:, None]
    l = torch.where(p < .45, edge, torch.where(p < .75, near, wide))
    z = top + torch.where(u(0, 1) < .6, u(.03, .15), u(-.04, .55))
    return l, u(-math.pi, math.pi), z, size, top


def main():
    t0 = time.time()
    F = Fast('C2', n=1024, cube=.035)
    z, y = yields(F.R)
    X = torch.cat([F.poses(b)[0][:, :, :2].norm(dim=-1).amax()[None] for b in range(*fast.BINS)])
    reach = float(X.max())
    print('any part at most', round(reach, 3), 'm from the TCP; poses by height', {round(float(a), 2): round(float(b), 3) for a, b in zip(z, y)}, flush=True)
    n = 49152
    Q = draw(n, reach, 0)
    S = []
    for a in range(0, n, 2048):
        i = [q[a:a + 2048] for q in Q]
        b, d = F.ask(*i, legs='both')
        S.append((d > F.margin).float().mean(1))
    S = torch.cat(S)
    print('places', n, round(time.time() - t0), 's', flush=True)
    Xf, Y = Net.features(*Q), torch.log(S + FLOOR)
    m = n * 9 // 10
    torch.manual_seed(0)
    net = Net().to(DEV)
    steps = 12000
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(m, (4096,), device=DEV)
        loss = nn.functional.smooth_l1_loss(net.net(Xf[i]), Y[i])
        opt.zero_grad(), loss.backward(), opt.step(), sch.step()
    with torch.no_grad():
        p = net.net(Xf[m:])
    ps, ts = (p.exp() - FLOOR).clamp(0, 1), S[m:]
    info = dict(any_part_within_m_of_the_tcp=round(reach, 3), places=m, left_out=n - m, height_m=[round(float(v), 2) for v in z], poses_at_height=[round(float(v), 4) for v in y])
    for k, w in enumerate(('legs_known', 'nothing_known_below')):
        low = ts[:, k] < .02
        info[w] = dict(correlation_log=round(float(torch.corrcoef(torch.stack((p[:, k], Y[m:, k])))[0, 1]), 3), mean_error_of_the_share=round(float((ps[:, k] - ts[:, k]).abs().mean()), 4), share_below_2_percent=round(float(low.float().mean()), 3), of_these_said_above_5_percent=round(float((ps[low, k] > .05).float().mean()), 4), said_below_2_percent_but_above_5=round(float((ts[ps[:, k] < .02, k] > .05).float().mean()), 4))
    info['seconds'] = round(time.time() - t0)
    torch.save(dict(net=net.state_dict(), reach=reach, z=z, y=y), HERE / 'cache/light_reward.pt')
    json.dump(info, open(HERE / 'results/reward_fit.json', 'w'), indent=1)
    print(json.dumps(info), flush=True)


class F1:
    """f in 0 .. 1 at TCP poses in the frame of the table. unknown: 0 = legs known, 1 = nothing known below the board, between: mixture (legs estimated)."""

    def __init__(self):
        d = torch.load(HERE / 'cache/light_reward.pt', map_location=DEV, weights_only=False)
        self.net = Net().to(DEV).eval()
        self.net.load_state_dict(d['net'])
        self.reach, self.z0, self.y = d['reach'], float(d['z'][0]), (d['y'] / .10).clamp(0, 1).to(DEV)      # how many random poses survive is a matter of the sampling; only where hardly any exists (above 1.18 m) it counts

    def height(self, z):
        u = (z - self.z0) / DZ
        i = u.floor().long()
        y = torch.cat((torch.zeros(1, device=DEV), self.y, torch.zeros(2, device=DEV)))      # outside of the list: nothing
        k = (i + 1).clamp(0, len(y) - 2)
        w = (u - i).clamp(0, 1)
        return (1 - w) * y[k] + w * y[k + 1]

    def __call__(self, l, yaw, z, size, top, unknown=0.):
        with torch.no_grad():
            s = (self.net(l, yaw, z, size, top).exp() - FLOOR).clamp(0, 1)
        s = (1 - unknown) * s[:, 0] + unknown * s[:, 1]
        far = (l.abs() - size / 2).clamp_min(0).norm(dim=-1) > self.reach
        return torch.where(far, 1., s) * self.height(z)


if __name__ == '__main__':
    main()
