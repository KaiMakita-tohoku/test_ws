"""One simulator, one shard: python -m ee_grasp_field.explore.worker RUN SHARD. Reads <RUN>/shards/<SHARD>.pt, writes <RUN>/data/<SHARD>/<batch>.pt; batches that are there are not run again. Exit codes: 0 done, 3 self check of the simulator failed, 4 results that cannot be right."""
import math
import sys
import time
from pathlib import Path

import torch

from .. import crank as C
from .. import sim as S
from .space import SPREAD, Space, dip, height, load, lowest, start_of
import gripper as G
import pose as P

DEV, D = S.DEV, math.pi / 180
AFTER, KEEP = 1.5, .5


class Control(G.GripperControl):
    """GripperControl with a delay for every lane [ticks]."""
    lanes = None

    def tick(self, ir, q):
        c = self.cfg
        self.latched |= ir
        self.since_ir += self.latched.long()
        start = (self.state == 0) & (self.since_ir > self.lanes)
        closing = self.state == 1
        slow = (q - self.prev_q).abs() / c.tick < c.hold_speed
        self.still = torch.where(closing & slow, self.still + 1, 0)
        self.state = torch.where(start, 1, torch.where(closing & (self.still >= c.hold_ticks), 2, self.state))
        self.cmd = torch.where(self.state > 0, (self.cmd - self.speed * c.tick).clamp_min(0), self.cmd)
        self.prev_q = q.clone()
        return self.cmd


def way(s, x):
    """Reference of the gripper for the columns x (dict of [N]); time counts from the pass. -> f(t) -> p, v, a"""
    al, th = x['al'] * D, x['pitch'] * D
    w = x['yaw'] + al
    f, l = torch.stack((torch.cos(w), torch.sin(w)), 1), torch.stack((-torch.sin(w), torch.cos(w)), 1)
    z0, o = s['top'] + lowest(th) + x['clear'] + dip(x['vz']), torch.zeros_like(w)

    def at(t):
        z, vz, az = height(t, x['vz'])
        p = torch.cat((s['obj'][:, :2] + (x['v'] * t)[:, None] * f + x['side'][:, None] * l, (z0 + z)[:, None], x['yaw'][:, None], th[:, None]), 1)
        return p, torch.cat((x['v'][:, None] * f, vz[:, None], o[:, None], o[:, None]), 1), torch.stack((o, o, az, o, o), 1)
    return at, z0


def scene(X, sp, dims, seed):
    """Table and place of the object for the wanted distance to the edge and direction of travel; yaw of the gripper."""
    n, g = len(X), torch.Generator().manual_seed(seed)
    u = lambda a, b: a + (b - a) * torch.rand(n, generator=g)
    s = {k: v.clone() for k, v in dims.items()} | dict(top=u(.65, .90), centre=torch.stack((u(-.2, .2), u(-.2, .2)), 1), tyaw=u(-math.pi, math.pi))
    i, ax, sg = torch.arange(n), (u(0., 1.) < .5).long(), torch.where(u(0., 1.) < .5, -1., 1.)
    dep = torch.minimum(torch.maximum(X[:, sp.i['depth']], s['d'] / 2 + .005), s['half'].amin(1))
    l = torch.stack((u(-1., 1.), u(-1., 1.)), 1) * (s['half'] - .10).clamp_min(.02)
    l[i, ax] = sg * (s['half'][i, ax] - dep)
    c, z = torch.cos(s['tyaw']), torch.sin(s['tyaw'])
    turn = lambda q: torch.stack((c * q[:, 0] - z * q[:, 1], z * q[:, 0] + c * q[:, 1]), 1)
    s['obj'] = torch.cat((s['centre'] + turn(l), (s['top'] + s['h'] / 2)[:, None]), 1)
    out = torch.zeros(n, 2)
    out[i, ax] = sg
    e = turn(out)
    inward = torch.atan2(-e[:, 1], -e[:, 0])
    return s, inward + (X[:, sp.i['edge']] - X[:, sp.i['al']]) * D


def materials(b, mu_f, mu_t, base=.6):
    """PhysX takes the mean of the two: objects have `base`, fingers and boards what makes up the wanted value."""
    for body, mu in ((b.object, torch.full_like(mu_f, base)), (b.robot, 2 * mu_f - base), (b.table, 2 * mu_t - base)):
        v = body.root_view if hasattr(body, 'root_view') else body.root_physx_view
        m = v.get_material_properties()
        import warp as wp
        t = (m if torch.is_tensor(m) else wp.to_torch(m)).clone()
        t[..., 0] = t[..., 1] = mu.cpu().clamp_min(0)[:, None]
        i = torch.arange(len(mu), dtype=torch.int32)
        v.set_material_properties(t, i) if torch.is_tensor(m) else v.set_material_properties(wp.from_torch(t.contiguous()), wp.from_torch(i))
        got = v.get_material_properties()
        got = got if torch.is_tensor(got) else wp.to_torch(got)
        assert float((got[..., 1].cpu() - mu.cpu().clamp_min(0)[:, None]).abs().max()) < 1e-5, 'friction not taken'


def batch(b, cfg, sp, X, dims, seed, shots=None, series=0):
    """X [N, variables] (CPU) -> dict of results [N]."""
    N = len(X)
    s, yaw = scene(X, sp, dims, seed)
    s = {k: v.to(DEV) for k, v in s.items()}
    x = {n: X[:, k].to(DEV) for n, k in sp.i.items()} | dict(yaw=torch.atan2(torch.sin(yaw), torch.cos(yaw)).to(DEV))
    materials(b, x['mu_f'], x['mu_t'])
    b.v_lane, b.limit = x['close'], x['torque']
    at, z0 = way(s, x)
    z, grip = torch.zeros(N, device=DEV), Control(cfg, N, DEV)
    grip.lanes = (x['delay'] * 100).round().long()
    t0 = -start_of(x['v']) / x['v']
    p, v, _ = at(t0)
    b.reset(torch.ones(N, dtype=torch.bool, device=DEV), p, v, s)
    nan = z + torch.nan
    o = {k: nan.clone() for k in ('t_ir', 't_close', 't_one', 't_both', 't_hold', 't_still')} | {k: z.clone() for k in ('table', 'pushed', 'run', 'most_force', 'off')}
    o['slowest'] = z + 9
    ir, prev, tr = z.bool(), (b.p.clone(), b.q.clone()), []
    for k in range(1, int(math.ceil((-float(t0.min()) + AFTER) * 100)) + 1):
        t, on = torch.minimum(t0 + .01 * k, z + AFTER), t0 + .01 * k <= AFTER + 1e-6
        p, v, a = at(t)
        b.advance(p, v * on[:, None], a * on[:, None], grip.tick(ir, b.q.mean(-1)))
        ir = S.beam(b, s, prev)
        prev = b.p.clone(), b.q.clone()
        first = lambda q, m: torch.where(torch.isnan(o[q]) & m & on, t, o[q])
        h, f1, f2 = b.held() & on, b.touch_body[:, 1] > .05, b.touch_body[:, 2] > .05
        o['pushed'] = torch.where(on & torch.isnan(o['t_ir']), torch.maximum(o['pushed'], (b.obj_p[:, :2] - s['obj'][:, :2]).norm(dim=-1)), o['pushed'])
        o['t_ir'], o['t_close'], o['t_still'], o['t_one'], o['t_both'] = first('t_ir', ir), first('t_close', grip.state == 1), first('t_still', grip.state == 2), first('t_one', (f1 | f2) & (grip.state > 0)), first('t_both', f1 & f2 & (grip.state > 0))
        o['run'] = torch.where(on, torch.where(h, o['run'] + .01, 0.), o['run'])
        o['t_hold'] = torch.where(torch.isnan(o['t_hold']) & (o['run'] > .095), t - .09, o['t_hold'])
        o['table'] = torch.where(on, torch.maximum(o['table'], b.contact_max), o['table'])
        o['most_force'] = torch.where(on, torch.maximum(o['most_force'], b.touch), o['most_force'])
        o['slowest'] = torch.where(on, torch.minimum(o['slowest'], (b.v[:, :2] * v[:, :2]).sum(1) / v[:, :2].norm(dim=1).clamp_min(1e-6)), o['slowest'])
        o['off'] = torch.where(on, torch.maximum(o['off'], (b.p[:, :3] - p[:, :3]).norm(dim=1)), o['off'])
        o['up'] = torch.where(on, b.obj_p[:, 2] - s['obj'][:, 2], o.get('up', z))
        if series:
            tr.append(torch.cat((t[:series, None], b.p[:series], b.v[:series], b.q[:series].mean(1, keepdim=True), grip.state[:series, None].float(), b.F[:series, 1:, 0], b.obj_p[:series, 2:] - s['obj'][:series, 2:], h[:series, None].float()), 1).cpu())
        if shots:
            shots(t, grip, h)
    o['success'] = ((o['run'] >= KEEP - .005) & (o['up'] > .05) & (o['table'] <= 2.)).float()
    held = ~torch.isnan(o['t_hold'])
    why = torch.where(o['table'] > 2., 1, torch.where(o['pushed'] > .02, 2, torch.where(torch.isnan(o['t_ir']), 3, torch.where(~held, 4, torch.where(o['run'] < KEEP - .005, 5, 6)))))
    o['why'] = torch.where(o['success'] > 0, 0, why)
    o['z0'] = z0 - s['top']
    bad = ~torch.isfinite(b.p).all(1) | ~torch.isfinite(b.obj_p).all(1)
    o['finite'] = (~bad).float()
    r = {k: (v.to(torch.uint8) if k in ('why', 'success', 'finite') else v.half()).cpu() for k, v in o.items()}
    return (r, torch.stack(tr, 1)) if series else r


def make(sp, conf, dims, hz=None, grip='v040', camera=None):
    cfg = S.config(grip, len(dims['d']), seed=51, **(dict(substeps=(hz or conf['physics_hz']) // 100) if grip != 'old' else {}))
    return S.backend(grip, cfg, dims, camera=camera), cfg


def boards(n, seed):
    g = torch.Generator().manual_seed(seed)
    u = lambda a, b: a + (b - a) * torch.rand(n, generator=g)
    return dict(half=torch.stack((u(.6, 1.5), u(.5, 1.2)), 1) / 2, thick=u(.02, .05))


def main(run, shard):
    run, t0 = Path(run), time.time()
    conf, z = load(run / 'config.json'), torch.load(run / f'shards/{shard}.pt', weights_only=False)
    sp, X = Space(conf), z['X']                                              # [batches, lanes, variables]; sizes are the same in all batches of a lane
    out = run / f'data/{shard}'
    out.mkdir(parents=True, exist_ok=True)
    todo = [k for k in range(len(X)) if not (out / f'{k:03d}.pt').exists()]
    if not todo:
        S.leave()
    dims = boards(X.shape[1], z['seed']) | {k: X[0, :, sp.i[k]].clone() for k in ('d', 'h', 'm')}
    b, cfg = make(sp, conf, dims, z.get('hz'), z.get('grip', 'v040'))
    print('READY', shard, 'lanes', X.shape[1], 'batches', todo, round(time.time() - t0), 's', flush=True)
    with torch.inference_mode():
        for k in todo:
            t1 = time.time()
            r = batch(b, cfg, sp, X[k], dims, z['seed'] * 1000 + k)
            share = float(r['finite'].float().mean())
            if share < .999:
                print('NOT FINITE', shard, k, share, flush=True)
                sys.stdout.flush()
                import os
                os._exit(4)
            f = out / f'{k:03d}.tmp'
            torch.save(dict(X=X[k], stage=z['stage'], shard=shard, batch=k, seed=z['seed'] * 1000 + k, grip=z.get('grip', 'v040'), hz=z.get('hz') or conf['physics_hz'], result=r, seconds=time.time() - t1, memory_gb=torch.cuda.mem_get_info()[1] / 2 ** 30 - torch.cuda.mem_get_info()[0] / 2 ** 30), f)
            f.rename(out / f'{k:03d}.pt')
            print('BATCH', shard, k, 'success', round(float(r['success'].float().mean()), 3), round(time.time() - t1, 1), 's', flush=True)
    S.leave()


if __name__ == '__main__':
    main(*sys.argv[1:])
