"""Speed and sameness of the simulator on a piece of the motions (from 0.2 s before the grasp, 1.2 s long): python -m ee_field_rl.bench both|V0|V1 [GRIP] -> cache/bench_<what>_<grip>.pt, a line in results/bench.jsonl. No whole motions, nothing is learned.
`both`: V0 and V1 in turn, 8,192 lanes; V0, V1: 4,096 lanes alone, the same motions. Besides (both): may a gripper touch the object of a neighbour?"""
import json
import sys
import time

import torch

from ee_geometry_rl import config as K
from ee_geometry_rl.train import tiled
from ee_grasp_field import sim as S

from . import config as F
from . import physics as PH
from . import policy as PO
from . import trajectory as T
from .check import note, pool
from .train import woven

import gripper as G
import train5 as T5

DEV, TICKS = F.DEV, 120


def main(what, grip=F.GRIP):
    t00, s = time.time(), tiled(T5.ready(pool(3)), K.STARTS)
    n, P = 4096, []
    vs = ('V0', 'V1') if what == 'both' else (what,)
    with torch.no_grad():
        for v in vs:
            f = F.VARIANTS[v]['form']
            k, _, x = PO.actor(f, T.observe(s).shape[1]).draw(T.observe(s), torch.Generator(device=DEV).manual_seed(5))
            P.append(T.plans(s, k, x, f))
    m = len(vs)
    two = {k: woven([v] * m) if torch.is_tensor(v) and v.dim() and len(v) == n else v for k, v in s.items()}
    L = max(p['R'][0].shape[1] for p in P)
    R = [woven([torch.nn.functional.pad(p['R'][i], (0, 0, 0, L - p['R'][i].shape[1])) for p in P]) for i in range(3)]
    ticks, tg = woven([p['ticks'] for p in P]), woven([p['tg'] for p in P])
    t1 = time.time()
    b, cfg = PH.make(grip, m * n, {k: two[k] for k in ('half', 'thick', 'd', 'h', 'm')}, T5.SIZES, F.SPACING)
    start = time.time() - t1
    a, t0 = torch.arange(m * n, device=DEV), ((tg * 100).long() - 20).clamp_min(0)
    at = lambda q, i: q[a, (t0 + i).minimum(ticks - 1)]
    g, z = G.GripperControl(cfg, m * n, DEV), torch.zeros(m * n, device=DEV)
    b.reset(torch.ones(m * n, dtype=torch.bool, device=DEV), at(R[0], 0), at(R[1], 0), two)
    ir, prev, seen = z.bool(), (b.p.clone(), b.q.clone()), []
    with torch.inference_mode(), PH.Watch() as look:
        torch.cuda.synchronize()
        t2 = time.time()
        for i in range(1, TICKS + 1):
            b.advance(at(R[0], i), at(R[1], i), at(R[2], i), g.tick(ir, b.q.mean(-1)))
            ir = S.beam(b, two, prev)
            prev = b.p.clone(), b.q.clone()
            seen.append(torch.cat((b.p, b.q, b.obj_p - two['obj'], b.held()[:, None].float()), 1).clone())
        torch.cuda.synchronize()
        dt = time.time() - t2
        # a gripper that drives through the place of the neighbour's object: is anything felt?
        near = None
        if what == 'both':
            i = torch.arange(m * n, device=DEV)
            j = torch.where(i % 2 == 0, i + 1, i - 1)
            step = (b.org[j] - b.org)[:, :2]
            b.reset(torch.ones(m * n, dtype=torch.bool, device=DEV), torch.cat((two['obj'][j][:, :2] + step - torch.tensor([.3, 0.], device=DEV), two['obj'][j][:, 2:3], z[:, None], z[:, None]), 1), torch.zeros(m * n, 5, device=DEV), two)
            p, v = b.p.clone(), torch.tensor([1., 0., 0., 0., 0.], device=DEV).expand(m * n, 5)
            own = (step + two['obj'][j][:, :2] - two['obj'][:, :2]).norm(dim=1) > .6      # far enough from the own object
            felt, moved = z.clone(), z.clone()
            for i in range(60):
                p = p + .01 * v
                b.advance(p, v, 0 * v, torch.full((m * n,), G.TRAVEL, device=DEV))
                felt, moved = torch.maximum(felt, b.touch), torch.maximum(moved, (b.obj_p - two['obj'])[:, :2].norm(dim=1))
            q = own & own[j]
            near = dict(lanes=int(q.sum()), largest_force_N=float(felt[q].max()), object_moved_mm=float(1000 * moved[q].max()))
    torch.save(torch.stack(seen, 1).cpu(), F.CACHE / f'bench_{what}_{grip}.pt')
    row = dict(what=what, grip=grip, lanes=m * n, start_s=round(start, 1), ms_per_tick=round(1000 * dt / TICKS, 1), ms_per_physics_step=round(1000 * dt / TICKS / cfg.substeps, 2), neighbour=near, **look.says())
    open(F.RESULTS / 'bench.jsonl', 'a').write(json.dumps(row) + '\n')
    print('BENCH', json.dumps(row), flush=True)
    note(f'bench {what} {grip} (pieces, no whole motions)', 0, t00)
    S.leave()


def compare(grip=F.GRIP):
    """both against alone, lane by lane."""
    B, out = torch.load(F.CACHE / f'bench_both_{grip}.pt'), {}
    for i, v in enumerate(('V0', 'V1')):
        a, b = torch.load(F.CACHE / f'bench_{v}_{grip}.pt'), B[i::2]
        d = (a - b).abs()
        q = lambda x: [round(float(1000 * z), 3) for z in x.flatten(1).amax(1).quantile(torch.tensor([.5, .9, .99]))]
        h = lambda x: x[:, -30:, -1].mean(1) > .9
        out[v] = dict(place_mm=q(d[..., :3]), object_mm=q(d[..., 7:10]), held_together=round(float(h(b).float().mean()), 4), held_alone=round(float(h(a).float().mean()), 4), lanes_with_another_result=round(float((h(a) != h(b)).float().mean()), 4))
    json.dump(out, open(F.RESULTS / 'bench_compare.json', 'w'), indent=1)
    print(json.dumps(out))


if __name__ == '__main__':
    compare() if sys.argv[1] == 'compare' else main(*sys.argv[1:])
