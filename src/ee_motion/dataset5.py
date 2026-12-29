"""python dataset5.py       -> data/motions_v1.pt (not in git), data/manifest.json: every motion of the TCP with a finished physical judgement and a finished whole-body search, for a later evaluator or generator.

One row = one motion. path [T, 5] x, y, z, yaw, pitch every 0.05 s (float16 of the offsets from the first pose, first pose in float32); scene: table (centre, yaw, half sizes, top, thickness), object (place, d, h, m), exit, speed limit;
start: pose, speed, acceleration; action: numbers of motion.py where the motion was made from them. Labels:
  physical   success, strict (held through the second behind the end), speed at the hold, slowest speed around the grasp, turn; `rules`: judge5 (common judgement) or official (ee_trajectory_far, the same rules, no strict label)
  whole      found: a continuous whole-body motion was FOUND by the kinematic, geometric search, beginning of the base free. 0 means NOT FOUND, never `impossible`: use it as a noisy negative (the same search repeated with more beginnings changes about
             3 % of the verdicts: P0 against P0w). conditions broken by the best attempt, smallest distance, contact by part, slowest base speed in the grasp; tilt: allowance of the gripper (cone 5 deg | planned pitch +-5, roll +-5)
split        by start, never by motion: all motions of one start are in the same part (train 70 %, validation 15 %, test 15 %). The 512 starts of the evaluation (common 258 - 769) are marked `seen`; the 2,048 starts kept for the last test are not in here."""
import hashlib
import json
import subprocess
import sys

import torch

import evaluate5 as E
from pose import HERE

OLD = HERE.parent / 'ee_reachability/cache'
KIND = ('position', 'yaw', 'tilt', 'slip', 'speed', 'acceleration', 'table', 'itself', 'balance', 'limits')
SCENE = ('centre', 'tyaw', 'half', 'top', 'thick', 'obj', 'd', 'h', 'region', 'v_max')
five = lambda x: torch.nn.functional.pad(x, (0, 5 - x.shape[-1]))


def rows(name, pref, ticks, scene, whole, phys, group, rules, tilt, action=None, lanes=None):
    n = len(ticks)
    k = torch.arange(5, pref.shape[1] + 1, 5) - 1
    p = five(pref)[:, k]
    on = torch.arange(p.shape[1])[None] * 5 + 4 < ticks[:, None]
    p0 = five(pref[:, 0])
    d = torch.where(on[..., None], p - p0[:, None], 0.)
    return dict(name=[name] * n, path=[d[i, :int(on[i].sum())].half() for i in range(n)], first=p0, seconds=ticks * .01, scene={q: scene[q][:n].float() for q in SCENE}, whole={q: v.float() for q, v in whole.items()}, phys={q: v.float() for q, v in phys.items()},
                group=group, rules=[rules] * n, tilt=[tilt] * n, action=action if action is not None else torch.full((n, 37), float('nan')))


def main():
    out, man = [], {}
    for q in ('S1b', 'S3a', 'N1', 'N2', 'N1r', *E.SINGLE):
        f, g = HERE / f'cache/whole_{q}.pt', HERE / f'cache/phys_{q}.pt'
        if not (f.exists() and g.exists()):
            continue
        fig, c, W = E.figures(q)
        n = fig['ee'].numel()
        v = lambda k: fig[k].reshape(-1)
        out.append(rows('candidates_' + q, c['motion']['pref'][:n], c['ticks'][:n], c['scene'], dict(found=v('whole'), clearance=v('clearance'), base_slowest=v('base_slowest'), **{f'broken_{k}': 1 - W['kinds'][:n, i].float() for i, k in enumerate(KIND)}, **{f'contact_{p}': v(f'contact_{p}') for p in ('base', 'upper_arm', 'elbow', 'forearm', 'gripper')}),
                        dict(success=v('ee'), strict=v('ee_strict'), v_hold=v('v_hold'), slowest=v('slowest'), turn=v('turn')), 1_000_000 + torch.arange(n) % c['starts'], 'judge5', 'pitch+-5 roll+-5' if q.startswith('N2') else 'cone 5', c['action'][:n] if 'action' in c else None))
    for f in sorted([*OLD.glob('ahead_[VL]_*.pt'), *OLD.glob('paths15_S*.pt'), OLD / 'paths15_R3.pt']):
        name = f.stem.split('_', 1)[1]
        m = OLD / f'motion_{name}.pt'
        if 'film' in name or not m.exists():
            continue
        D, mo = torch.load(f, weights_only=False, map_location='cpu'), torch.load(m, weights_only=False, map_location='cpu')
        i, C, k = torch.as_tensor(D['lanes']), D['C2'], mo['stats']
        if len(i) < 100:
            continue
        parts = ('base', 'lidar', 'slides', 'shoulder', 'upper_arm', 'elbow', 'wrist', 'forearm', 'gripper', 'camera')
        t = C['table']
        z = lambda x: torch.nan_to_num(k[x][i].float(), 0.) if x in k else torch.full((len(i),), float('nan'))
        common = f.stem.startswith('paths15')
        out.append(rows(name, mo['motion']['pref'][i], mo['ticks'][i], {q: v[i] for q, v in mo['scene'].items()}, dict(found=C['ok'], clearance=t.amin(1), base_slowest=torch.full((len(i),), float('nan')), **{f'broken_{q}': 1 - C['kinds'][:, a].float() for a, q in enumerate(KIND)}, **{f'contact_{p}': (t[:, parts.index(p)] < 0) for p in ('base', 'upper_arm', 'elbow', 'forearm', 'gripper')}),
                        dict(success=z('true_success') > 0, strict=torch.full((len(i),), float('nan')), v_hold=z('v_at_hold'), slowest=z('v_min_grasp'), turn=torch.nan_to_num(k['turn_grasp'][i], 180.)), (0 if common else 100_000) + i, 'official', 'cone 5'))
    cat = lambda f: torch.cat([f(o) for o in out])
    flat = lambda k: [x for o in out for x in o[k]]
    group = cat(lambda o: o['group'])
    h = torch.tensor([int(hashlib.md5(str(int(g)).encode()).hexdigest()[:6], 16) / 16 ** 6 for g in group])
    split = torch.where(h < .7, 0, torch.where(h < .85, 1, 2))
    data = dict(name=flat('name'), path=flat('path'), first=cat(lambda o: o['first']), seconds=cat(lambda o: o['seconds']), action=cat(lambda o: o['action']), group=group, split=split, seen=(group >= 258) & (group < 770), rules=flat('rules'), tilt=flat('tilt'), **{a: {q: cat(lambda o: o[a][q]) for q in out[0][a]} for a in ('scene', 'whole', 'phys')}, about=__doc__)
    (HERE / 'data').mkdir(exist_ok=True)
    torch.save(data, HERE / 'data/motions_v1.pt')
    n, r = len(group), lambda x: round(float(x), 4)
    for q in dict.fromkeys(data['name']):
        m = torch.tensor([x == q for x in data['name']])
        man[q] = dict(motions=int(m.sum()), starts=int(group[m].unique().numel()), success=r(data['phys']['success'][m].mean()), whole_found=r(data['whole']['found'][m].mean()), both=r((data['phys']['success'] * data['whole']['found'])[m].mean()), rules=data['rules'][int(m.float().argmax())], tilt=data['tilt'][int(m.float().argmax())])
    info = dict(file='data/motions_v1.pt (kept on the experiment machine, not in git)', bytes=(HERE / 'data/motions_v1.pt').stat().st_size, commit=subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=HERE).stdout.strip(), motions=n, starts=int(group.unique().numel()), split={k: int((split == i).sum()) for i, k in enumerate(('train', 'validation', 'test'))}, fields={k: (sorted(v) if isinstance(v, dict) else type(v).__name__) for k, v in data.items()}, sets=man, about=__doc__)
    json.dump(info, open(HERE / 'data/manifest.json', 'w'), indent=1)
    print(json.dumps({k: info[k] for k in ('bytes', 'motions', 'starts', 'split', 'sets')}, indent=1))


if __name__ == '__main__':
    main()
