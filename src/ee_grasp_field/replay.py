"""The stored motions of g2 and g3 (128 development starts, most likely motion) once more in physics, only the gripper changed. python -m ee_grasp_field.replay GRIP  -> cache/replay_<GRIP>.pt; `report` -> results/replay.json"""
import json
import sys

import torch

from . import HERE, OLD
from . import sim as S

NAMES = ('G_g2_25', 'G_g3_25')


def run(grip):
    import train5 as T5
    C = [torch.load(OLD / f'cache/cand_{n}.pt', map_location='cpu', weights_only=False) for n in NAMES]
    keys = [k for k in C[0]['scene'] if all(k in c['scene'] for c in C)]
    s = {k: torch.cat([c['scene'][k] for c in C]).to(S.DEV) for k in keys}
    L = max(c['motion']['pref'].shape[1] for c in C)
    full = lambda q: torch.cat([torch.nn.functional.pad(c['motion'][q], (0, 5 - c['motion'][q].shape[-1], 0, L - c['motion'][q].shape[1])) for c in C]).to(S.DEV)
    w = object.__new__(T5.World)
    w.N = len(s['top'])
    w.cfg = S.config(grip, w.N, seed=T5.SIZES)
    w.back = S.backend(grip, w.cfg, {k: s[k].cpu() for k in ('half', 'thick', 'd', 'h', 'm')})
    j = w.run(s, [full(q) for q in ('pref', 'vref', 'aref', 'jref')], torch.cat([c['ticks'] for c in C]).to(S.DEV))
    torch.save({k: v.cpu() for k, v in j.items()} | dict(fine=torch.cat([c['some'] for c in C]), d=s['d'].cpu()), HERE / f'cache/replay_{grip}.pt')
    print('DONE replay', grip)
    S.leave()


def report():
    import evaluator5 as V
    out = dict(note=__doc__)
    Z = {g: torch.load(HERE / f'cache/replay_{g}.pt', weights_only=False) for g in ('old', 'v040')}
    f = {g: dict(grasp=z['fine'] & (z['held_after'] > 0)) for g, z in Z.items()}
    for g, z in Z.items():
        f[g]['no_stop'] = f[g]['grasp'] & (z['slowest'] >= .2) & (z['turn'] <= 90)
    for i, n in enumerate(NAMES):
        k = slice(128 * i, 128 * i + 128)
        q = lambda v, m: [round(float(x), 3) for x in v[m].float().quantile(torch.tensor([.1, .5, .9]))]
        out[n] = {g: {a: round(100 * float(f[g][a][k].float().mean()), 1) for a in f[g]} | dict(beam_to_hold_s=q((Z[g]['hold'] - Z[g]['beam'])[k] * .01, f[g]['grasp'][k]), speed_at_the_hold=q(Z[g]['v_hold'][k], f[g]['grasp'][k]), why={['ok', 'table', 'pushed', 'empty', 'drop', 'outside', 'time', 'no beam'][w]: int((Z[g]['why'][k][Z[g]['fine'][k]] == w).sum()) for w in range(8)}) for g in Z}
        out[n]['new minus old'] = {a: [round(100 * x, 1) for x in V.ci(f['v040'][a][k].float() - f['old'][a][k].float())] for a in ('grasp', 'no_stop')}
    json.dump(out, open(HERE / 'results/replay.json', 'w'), indent=1)
    print(json.dumps(out, indent=0))


if __name__ == '__main__':
    report() if sys.argv[1] == 'report' else run(sys.argv[1])
