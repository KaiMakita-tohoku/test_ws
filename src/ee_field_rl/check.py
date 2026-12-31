"""Short check before any training (first one: 1000 Hz, 4 m between the environments): no update of weights anywhere here. Budget: 12,288 motions, 30 min of GPU, counted in results/runs.jsonl.

  python -m ee_field_rl.check aims      is a correction of +-10 mm enough? (stored function and stored trials, no physics)
  python -m ee_field_rl.check smoke     64 motions of V1: does everything run, how long does it take
  python -m ee_field_rl.check ways      5 x 704 motions of the untrained V1, the same numbers: vertical motions around the grasp, sizes known with errors
  python -m ee_field_rl.check rounds    V0 and V1, 4,096 motions each: untrained policies, the same starts and random numbers -> cache/round_V{0,1}.pt
  python -m ee_field_rl.check again     at most 500 of those motions with every state kept: when and how is an object lost; for figures and films -> cache/again.pt
  python -m ee_field_rl.check report    -> results/check.json"""
import json
import sys
import time

import torch

from ee_geometry_rl import config as K
from ee_geometry_rl.train import tiled
from ee_grasp_field import sim as S

from . import config as F
from . import field as Q
from . import policy as PO
from . import trajectory as T

import main5 as M5
import train5 as T5

DEV, D = F.DEV, T.D
r3 = lambda v: round(float(v), 3)
WAYS = dict(g2={}, still=dict(FLAT=1), up=dict(VZ=.05), down=dict(VZ=-.05), sizes={})


def aims():
    from ee_grasp_field.explore.analyse import Ask
    from ee_grasp_field.explore.run import folder
    a, f = Ask(Q.Field().m), F.FREE
    G = [x.flatten() for x in torch.meshgrid(torch.tensor([.02, .025, .03, .035, .04, .045, .05, .06]), torch.tensor([0., 10., 20., 30.]), torch.tensor([0., 10., 20., 30., 40., 50.]), torch.tensor([.25, .5, 1., 1.5]), indexing='ij')]
    d, pit, al, v = G
    s = torch.linspace(-.05, .05, 51)
    P = torch.stack([a.mean(n=48, d=d, pitch=pit, al=al, v=v, clear=torch.full_like(d, .012), side=torch.full_like(d, float(x))) for x in s], 1)
    off = (s[None] - f['AIM'] * torch.sin(al * D)[:, None]).abs()
    best, near, usual = P.amax(1), torch.where(off <= f['ACROSS'] + 1e-6, P, -1.).amax(1), torch.where(off <= .001 + 1e-6, P, -1.).amax(1)
    good = best >= .9
    row = lambda m: dict(conditions=int(m.sum()), some_aim_90=r3(good[m].float().mean()), of_those_within_10_mm=r3((near[m & good] >= .9).float().mean()) if bool((m & good).any()) else None, usual_aim=r3((usual[m & good] >= .9).float().mean()) if bool((m & good).any()) else None, most_lost=r3((best - near)[m].max()))
    out = dict(note='function of the search; aims in steps of 2 mm within +-50 mm', all=row(d > 0), diameter={f'{1000 * float(x):.0f} mm': row(d == x) for x in d.unique()}, pitch={str(int(x)): row(pit == x) for x in pit.unique()}, alpha={str(int(x)): row(al == x) for x in al.unique()}, speed={r3(x): row(v == x) for x in v.unique()})
    r = folder('main1')                                                      # trials that walked through the aim
    z = torch.load(r / 'final_aim.pt', weights_only=False)
    y = torch.load(r / f'data/{z["shard"]}/000.pt', weights_only=False)['result']['success'].float().view(-1, 32, 2).mean(2)
    i, X, t = a.i, z['X'], z['side']
    m = (X[:, i['al']].abs() <= 50) & (X[:, i['pitch']] >= 0) & (X[:, i['pitch']] <= 30) & (X[:, i['v']] <= 1.5)
    b0 = f['AIM'] * torch.sin(X[:, i['al']] * D)
    y3 = torch.nn.functional.avg_pool1d(y[:, None], 3, 1)[:, 0]              # 3 neighbouring aims, 6 trials
    o3 = (t[None, 1:-1] - b0[:, None]).abs()
    some, inside = y3.amax(1) >= .99, torch.where(o3 <= f['ACROSS'], y3, -1.).amax(1) >= .99
    out['trials'] = dict(conditions=int(m.sum()), some_aim_all_6=int((m & some).sum()), of_those_within_10_mm=int((m & some & inside).sum()), mean_rate_within_10_mm=r3(torch.where(o3 <= f['ACROSS'], y3, torch.nan).nanmean(1)[m & some].mean()))
    json.dump(out, open(F.RESULTS / 'aims.json', 'w'), indent=1)
    print(json.dumps(out))


def note(what, motions, t0):
    f = F.RESULTS / 'runs.jsonl'
    open(f, 'a').write(json.dumps(dict(what=what, motions=motions, seconds=round(time.time() - t0), memory_gb_of_the_card=round((torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 2 ** 30, 1))) + '\n')
    L = [json.loads(l) for l in open(f)]
    print('BUDGET all motions', sum(l['motions'] for l in L), 'seconds', sum(l['seconds'] for l in L), flush=True)


def pool(number, n=512):
    s = torch.load(K.OLD_CACHE / 'main_starts_0.pt', weights_only=False)[number]
    return {k: v[:n] for k, v in s.items()}


def keep(q, name, **more):
    cpu = lambda d: {k: v.cpu() for k, v in d.items() if torch.is_tensor(v)}
    P = q['plan']
    torch.save(dict(kind=q['k'].cpu(), action=q['x'].cpu(), r=q['r'].cpu(), part=cpu(q['part']), judged=cpu(q['j']), geo=cpu(q['geo']), said=q['said'][0].cpu(), trusted=q['said'][1].cpu(), numbers=cpu(q['said'][2]), bend=cpu(q['said'][3]), fine=P['fine'].cpu(), tg=P['tg'].cpu(), ticks=P['ticks'].cpu(), grasp=P['grasp'].cpu(), alpha=P['alpha'].cpu(), cut=P['pitch_cut'].cpu(), side=q['side'].cpu(), seconds=q['seconds'], **more), F.CACHE / f'{name}.pt')


def ways(per=88, name='ways', repeat=8):
    from . import train as TR
    t0, n = time.time(), per * repeat
    row = torch.arange(per).repeat_interleave(repeat).repeat(len(WAYS))
    s0 = {k: v[row] for k, v in pool(1, per).items()}
    s = T5.ready(s0)
    world, field = TR.World(s, F.FINE, 4., False), Q.Field()
    a = PO.actor(F.FREE, T.observe(s).shape[1])
    one = {k: v[:n] if torch.is_tensor(v) and v.dim() and len(v) == len(row) else v for k, v in s.items()}
    k, _, x = a.draw(T.observe(one), torch.Generator(device=DEV).manual_seed(11))
    g = torch.Generator(device=DEV).manual_seed(12)
    qs = []
    R = [[] for _ in range(4)]
    # one call of the simulator for all ways: plans of each way, put behind each other
    plans = []
    for w, change in WAYS.items():
        b = dict(one)
        if w == 'sizes':
            b['d'], b['h'] = one['d'] + .004 * (torch.rand(n, device=DEV, generator=g) - .5), one['h'] + .010 * (torch.rand(n, device=DEV, generator=g) - .5)
            b['room'] = one['room'] - (b['d'] - one['d']) / 2
        plans.append(T.plans(b, k, x, dict(F.FREE, **change)))
    L = max(p['R'][0].shape[1] for p in plans)
    end = lambda z: torch.nn.functional.pad(z, (0, 0, 0, L - z.shape[1]))
    plan = {h: torch.cat([p[h] for p in plans]) for h in plans[0] if h != 'R'} | dict(R=[torch.cat([end(p['R'][i]) for p in plans]) for i in range(4)])
    from ee_geometry_rl import geometry as G
    from .reward import reward
    geo, said = G.costs(plan, s), field(plan, s)
    t1 = time.time()
    j = world.run(s, plan['R'], plan['ticks'], field, plan['tg'])
    r, part = reward(j, plan, geo)
    keep(dict(k=k.repeat(len(WAYS)), x=x.repeat(len(WAYS), 1), plan=plan, geo=geo, said=said, j=j, r=r, part=part, side=M5.side_of(s), seconds=dict(physics=time.time() - t1)), name, n=n, d=s['d'].cpu())
    note(name, len(row), t0)
    S.leave()


def rounds():
    """Both policies in ONE run of the simulator, V0 in the first half of the lanes: the time goes with the number of physics steps, hardly with the lanes."""
    from . import train as TR
    from ee_geometry_rl import geometry as G
    from ee_geometry_rl.train import figures
    from .reward import reward
    t0, s = time.time(), tiled(T5.ready(pool(0)), K.STARTS)
    n = len(s['top'])
    two = {k: torch.cat((v, v)) if torch.is_tensor(v) and v.dim() and len(v) == n else v for k, v in s.items()}
    world, field, Z = TR.World(two, F.FINE, 4., False), Q.Field(), {}
    o = T.observe(s)
    for v in ('V0', 'V1'):
        a, t1 = PO.actor(F.VARIANTS[v]['form'], o.shape[1]), time.time()
        k, c, x = a.draw(o, torch.Generator(device=DEV).manual_seed(M5.SEEDS[0] + K.SEED))
        P = T.plans(s, k, x, F.VARIANTS[v]['form'])
        torch.cuda.synchronize()
        Z[v] = dict(a=a, k=k, c=c, x=x, plan=P, seconds=dict(plans=time.time() - t1))
    L = max(q['plan']['R'][0].shape[1] for q in Z.values())
    R = [torch.cat([torch.nn.functional.pad(q['plan']['R'][i], (0, 0, 0, L - q['plan']['R'][i].shape[1])) for q in Z.values()]) for i in range(4)]
    t1 = time.time()
    J = world.run(two, R, torch.cat([q['plan']['ticks'] for q in Z.values()]), field, torch.cat([q['plan']['tg'] for q in Z.values()]))
    t2 = time.time() - t1
    memory = (torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 2 ** 30
    for m, (v, q) in enumerate(Z.items()):
        j, P = {h: y[m * n:(m + 1) * n].to(DEV) for h, y in J.items()}, q['plan']
        geo = G.costs(P, s)
        r, part = reward(j, P, geo)
        q |= dict(o=o, j=j, geo=geo, said=field(P, s), r=r, part=part, side=M5.side_of(s))
        q['seconds'] |= dict(physics_of_both=t2)
        keep(q, f'round_{v}', d=s['d'].cpu(), h=s['h'].cpu(), figures=figures(q, q['a']), memory_gb=memory)
        print('ROUND', v, 'grasp', r3((P['fine'] & j['held_after']).float().mean()), flush=True)
    note('rounds V0 and V1', 2 * n, t0)
    S.leave()


def again():
    """Motions of both rounds once more, every state kept: all that held the object and lost it later, as many that kept it, and some to look at. -> cache/again.pt"""
    from . import train as TR
    from .check_report import read
    t0, s, rows, g = time.time(), tiled(T5.ready(pool(0)), K.STARTS), [], torch.Generator().manual_seed(1)
    parts, n = [], len(s['top'])
    for m, v in enumerate(('V0', 'V1')):
        z = read(f'round_{v}')
        lost = (z['fine'] & (z['judged']['why'] == 0) & ~z['got']).nonzero()[:, 0]
        kept = z['flow'].nonzero()[:, 0]
        round_ = (z['flow'] & (z['side'] == 2) & ~z['geo']['crossing']).nonzero()[:, 0]      # from behind, around the board
        i = torch.cat((lost, kept[torch.randperm(len(kept), generator=g)[:len(lost)]], round_[torch.randperm(len(round_), generator=g)[:20]])).to(DEV)
        q = {k: x[i] if torch.is_tensor(x) and x.dim() and len(x) == n else x for k, x in s.items()}
        P = T.plans(q, z['kind'][i.cpu()].to(DEV), z['action'][i.cpu()].to(DEV), F.VARIANTS[v]['form'])
        assert torch.equal(P['ticks'].cpu(), z['ticks'][i.cpu()])
        parts.append((q, P)), rows.append(torch.stack((torch.full((len(i),), m), i.cpu(), torch.arange(len(i)) < len(lost)), 1))
    q = {k: torch.cat([a[0][k] for a in parts]) if torch.is_tensor(x) and x.dim() and len(x) == n else x for k, x in s.items()}
    L = max(a[1]['R'][0].shape[1] for a in parts)
    R = [torch.cat([torch.nn.functional.pad(a[1]['R'][i], (0, 0, 0, L - a[1]['R'][i].shape[1])) for a in parts]) for i in range(4)]
    ticks, tg = (torch.cat([a[1][k] for a in parts]) for k in ('ticks', 'tg'))
    N = len(ticks)
    assert N <= 12288 - 11752, N
    w = TR.World(q, F.FINE, 4., False)
    w.series = torch.arange(N, device=DEV)
    j = w.run(q, R, ticks, None, tg)
    torch.save(dict(rows=torch.cat(rows), judged={k: x.cpu() for k, x in j.items()}, series=w.kept, vref=R[1].cpu(), jref=R[3].cpu(), ticks=ticks.cpu(), tg=tg.cpu(), alpha=torch.cat([a[1]['alpha'] for a in parts]).cpu(), scene={k: x.cpu() for k, x in q.items() if torch.is_tensor(x) and x.dim() and len(x) == N}), F.CACHE / 'again.pt')
    note('again, with series', N, t0)
    S.leave()


if __name__ == '__main__':
    w = sys.argv[1]
    if w == 'smoke':
        ways(4, 'smoke', 2)
    elif w == 'report':
        from .check_report import main
        main()
    else:
        dict(aims=aims, ways=ways, rounds=rounds, again=again)[w]()
