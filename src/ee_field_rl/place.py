"""The object nearer to the edge of the board, everything else as before. No training.

  E3  5 .. 20 mm further inside, drawn per start
  E0  as drawn     E1  the outline of the cylinder touches the outline of the board (d = r)     E2  5 mm further inside (d = r + 5 mm)          d: middle of the object to the edge it belongs to (`edge_n`)

  python -m ee_field_rl.place starts         -> cache/starts_T_E1.pt, _E2.pt, results/place_starts.json: what was checked, how many starts are not valid any more
  python -m ee_field_rl.place starts_E3      -> cache/starts_T_E3.pt
  python -m ee_field_rl.place cands f1 25 [V0,V1 E1,E2]    -> cache/cand_f1_<V>_25_<E>.pt: the most likely motion of the trained models for the new starts (no old motion is moved)
  python -m ee_field_rl.place phys f1 25 [V0,V1 E1,E2]     -> cache/phys_f1_<V>_25_<E>.pt: 512 trials of the gripper alone in one simulator, once"""
import json
import sys

import torch

from ee_geometry_rl import config as K
from ee_geometry_rl import geometry as GE

from . import config as F
from . import policy as PO
from . import trajectory as T

DEV, ROOM = F.DEV, dict(E1=0., E2=.005)                                      # m between the outline of the object and the edge
SPAN = dict(E1=(0., 0.), E2=(.005, .005), E3=(.005, .020))                   # the same as intervals, for mixtures and E3. Touching (0) is allowed everywhere


def turn(a, v):
    c, s = torch.cos(a), torch.sin(a)
    return torch.stack((c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]), -1)


def move(s, room):
    """Starts with the object `room` from the edge edge_n points to; its place along this edge, the board, the gripper and the exit stay. Works for any number of starts (also for those of a training)."""
    l, n = GE.local(s['obj'][:, None, :2], s)[:, 0], turn(-s['tyaw'], s['edge_n']).round()
    ax = n.abs().argmax(1)
    i = torch.arange(len(l), device=l.device)
    l = l.clone()
    l[i, ax] = n[i, ax] * (s['half'][i, ax] - s['d'] / 2 - room)
    o = s['obj'].clone()
    o[:, :2] = s['centre'] + turn(s['tyaw'], l)
    return s | dict(obj=o)


def places(N, shares, round_):
    """Which place [N] (number in the order of `shares`) and where between its limits [N]."""
    assert abs(sum(shares.values()) - 1) < 1e-9 and set(shares) <= {'E0', *SPAN}, shares
    g = torch.Generator().manual_seed(770077 + round_)
    u, w = torch.rand(N, generator=g), torch.rand(N, generator=g)
    edge = torch.tensor(list(shares.values())).cumsum(0)
    return torch.searchsorted(edge, u, right=True).clamp_max(len(shares) - 1), w


def mixed(s, shares, round_):
    """Starts of a training round [N] with the object at one of the places E0 .. E3, drawn with the given shares. Its own random numbers, fixed by the round: a stop and a second variant get the same. The lane keeps its board and object."""
    k, w = (x.to(s['top'].device) for x in places(len(s['top']), shares, round_))
    o = s['obj'].clone()
    for i, e in enumerate(shares):
        if e != 'E0':
            o = torch.where((k == i)[:, None], move(s, SPAN[e][0] + (SPAN[e][1] - SPAN[e][0]) * w)['obj'], o)
    return s | dict(obj=o)


def check(s, was):
    """What must hold for every start: booleans [N]. A start that breaks one is counted and kept."""
    import gripper as G
    import pose as P
    l, r = GE.local(s['obj'][:, None, :2], s)[:, 0], s['d'] / 2
    edge = (s['half'] - l.abs()).sort(1).values
    X = G.GripperPoints(s['top'].device)
    p = torch.nn.functional.pad(s['p0'], (0, 1))
    q = P.gripper_points(X, p, torch.full((len(l), 2), G.TRAVEL, device=l.device)).view(len(l), -1, 3) - s['obj'][:, None]
    gap = torch.maximum(q[..., :2].norm(dim=-1) - r[:, None], q[..., 2].abs() - s['h'][:, None] / 2).amin(1)
    b = turn(-s['p0'][:, 3], s['obj'][:, :2] - s['p0'][:, :2])
    far = (s['region'] - s['obj'][:, :2]).norm(dim=-1)
    return dict(bottom_on_the_board=(edge[:, 0] - r) >= -1e-6, second_edge=(edge[:, 1] - r) >= -1e-6, height_kept=s['obj'][:, 2] == was['obj'][:, 2], gripper_clear_of_the_object=gap > .01, beam_empty=~((b[:, 0].abs() < .06) & (b[:, 1].abs() < .06)),
                exit_outside_of_the_board=GE.board(s['region'][:, None], s)[0][:, 0] >= .25 - 1e-4, exit_1_to_3_m_away=(far >= 1.) & (far <= 3.)), dict(edge_mm=1000 * (edge[:, 0] - r), second_mm=1000 * (edge[:, 1] - r), moved_mm=1000 * (s['obj'] - was['obj']).norm(dim=-1), exit_m=far)


def starts():
    s0 = {k: v.to(DEV) for k, v in torch.load(K.OLD_CACHE / 'starts_T.pt', weights_only=False).items()}
    out = {}
    for e, room in (('E0', None), *ROOM.items()):
        s = s0 if room is None else move(s0, room)
        ok, x = check(s, s0)
        out[e] = dict(starts=len(s['top']), not_valid={k: int((~v).sum()) for k, v in ok.items()}, not_valid_lanes={k: (~v).nonzero()[:, 0].tolist() for k, v in ok.items() if not bool(v.all())}, least_median_most={k: [round(float(q), 2) for q in torch.quantile(v.double(), torch.tensor([0, .5, 1.], device=DEV).double())] for k, v in x.items()})
        if room is not None:
            f = F.CACHE / f'starts_T_{e}.pt'
            assert not f.exists(), f
            torch.save({k: v.cpu() for k, v in s.items()}, f)
    json.dump(out, open(F.RESULTS / 'place_starts.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


def starts_E3():
    """The 128 development starts with 5 .. 20 mm."""
    s0 = {k: v.to(DEV) for k, v in torch.load(K.OLD_CACHE / 'starts_T.pt', weights_only=False).items()}
    f = F.CACHE / 'starts_T_E3.pt'
    assert not f.exists(), f
    s = mixed(s0, dict(E3=1.), 1000)
    ok, x = check(s, s0)
    torch.save({k: v.cpu() for k, v in s.items()}, f)
    o = dict(starts=128, not_valid={k: int((~v).sum()) for k, v in ok.items()}, least_median_most={k: [round(float(q), 2) for q in torch.quantile(v.double(), torch.tensor([0, .5, 1.], device=DEV).double())] for k, v in x.items()})
    json.dump(o, open(F.RESULTS / 'place_starts_E3.json', 'w'), indent=1)
    print(json.dumps(o))


def scene(e):
    import train5 as T5
    return T5.ready(torch.load(K.OLD_CACHE / 'starts_T.pt' if e == 'E0' else F.CACHE / f'starts_T_{e}.pt', weights_only=False))


def cands(run, u, variants='V0,V1', places='E1,E2'):
    from .train import observe
    for v in variants.split(','):
        z = torch.load(F.CACHE / f'{run}_{v}_u{u}.pt', map_location=DEV, weights_only=False)
        a, form = PO.load(z)
        old = K.OLD_CACHE / f'cand_G_{run}_{v}_{u}.pt'
        for e in (*(['E0'] if old.exists() and 'E0' not in places else []), *places.split(',')):
            s = scene(e)
            with torch.no_grad():
                k, _, x = a.most_likely(observe(F.VARIANTS[v], s))
                P = T.plans(s, k, x, form)
            if e == 'E0' and old.exists():                                   # the way from the start to the motion is the one of the evaluation
                print('E0 again', v, 'largest difference of the reference [m, rad]', float((torch.load(old, weights_only=False)['motion']['pref'].to(DEV) - P['R'][0]).abs().max()))
                continue
            f = F.CACHE / f'cand_{run}_{v}_{u}_{e}.pt'
            assert not f.exists(), f
            torch.save(dict(motion={h: q.cpu() for h, q in zip(('pref', 'vref', 'aref', 'jref'), P['R'])}, ticks=P['ticks'].cpu(), t_grasp=P['tg'].cpu(), scene={h: q.cpu() for h, q in s.items() if torch.is_tensor(q) and q.dim() and len(q) == 128}, action=x.cpu(), kind=k.cpu(), some=P['fine'].cpu(), form=form, alpha=P['alpha'].cpu()), f)
            print('CANDS', v, e, 'within the limits', int(P['fine'].sum()), 'of 128', flush=True)


def phys(run, u, variants='V0,V1', places='E1,E2'):
    from ee_grasp_field import sim as S
    from .train import World
    import train5 as T5
    names = [f'{run}_{v}_{u}_{e}' for v in variants.split(',') for e in places.split(',')]
    assert not any((F.CACHE / f'phys_{n}.pt').exists() for n in names)
    C = [torch.load(F.CACHE / f'cand_{n}.pt', weights_only=False) for n in names]
    s = T5.ready({k: torch.cat([c['scene'][k] for c in C]) for k in C[0]['scene'] if k != 'room'})
    L = max(c['motion']['pref'].shape[1] for c in C)
    R = [torch.cat([torch.nn.functional.pad(c['motion'][q], (0, 0, 0, L - c['motion'][q].shape[1])) for c in C]).to(DEV) for q in ('pref', 'vref', 'aref', 'jref')]
    w = World(s)
    w.series = torch.arange(len(s['top']), device=DEV)
    j = w.run(s, R, torch.cat([c['ticks'] for c in C]).to(DEV))
    for i, n in enumerate(names):
        a = slice(128 * i, 128 * (i + 1))
        torch.save(dict(judged={k: v[a].cpu() for k, v in j.items()}, grip=F.GRIP, series={k: v[a].clone() for k, v in w.kept.items() if torch.is_tensor(v)}), F.CACHE / f'phys_{n}.pt')
        print('PHYS', n, 'grasp', round(float((C[i]['some'] & j['held_after'][a].bool().cpu()).float().mean()), 3), flush=True)
    S.leave()


if __name__ == '__main__':
    dict(starts=starts, starts_E3=starts_E3, cands=cands, phys=phys)[sys.argv[1]](*[int(a) if a.isdigit() else a for a in sys.argv[2:]])
