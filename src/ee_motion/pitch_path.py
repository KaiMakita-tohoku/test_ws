"""Phase A: do the recorded motions have a whole-body motion once the gripper may pitch? No learning. x, y, z, yaw of the TCP stay as recorded, joints, slides and base are looked for anew, continuous in time.

  python pitch_path.py run S1b|S3a [n=256] [CONDITION ..]     -> cache/pitch_<policy>_<condition>.pt
  python pitch_path.py warm S1b|S3a [n=256]                   -> cache/pitch_<policy>_<condition>w_<n>.pt: P2r, P3r, P4 begun at the best attempts of P0 and P0w (a wider search space must not lose by finding other beginnings)
  python pitch_path.py report [n=256]                         -> results/pitch_path.json, figures/pitch_path.png

Conditions (limits of the gripper, + 1 deg in the check as before):
  P0      the old one: cone of 5 deg around the vertical, pitch AND roll (ee_reachability/path.py, same seeds)
  P0w     the same with twice as many whole-body poses to begin with (control: the pitched conditions begin with twice as many too)
  L0      strictly level: pitch 0, roll 0          P1, P2, P3   pitch +-5, +-15, +-30 deg, roll 0
  P2r, P3r   pitch +-15, +-30 deg with roll +-5 deg (what P0 allows for roll): the fair partner of P0
  P3g     as P3r, but 0 .. +15 deg from 0.3 s before the beam to 0.3 s after the hold: what the physical grasp allows up to 0.5 m/s (grasp.py); added after that test, before any figure of this search beyond P0 was seen
  P4      cone of 30 deg, pitch and roll (diagnosis)"""
import json
import sys
import time

import torch

import whole as B
from pose import HERE
from whole import D, DEV, P_

SOURCE = dict(S1b='V_S1b', S3a='V_S3a1_S3a')
CONDITIONS = dict(P0=None, P0w=None, L0=(0., 0.), P1=(5., 0.), P2=(15., 0.), P3=(30., 0.), P2r=(15., 5.), P3r=(30., 5.), P3g=(30., 5., 0., 15.), P4=None)
PART = 128


def cpu(v):
    return {k: cpu(x) for k, x in v.items()} if isinstance(v, dict) else v.cpu() if torch.is_tensor(v) else v


def search(cond, make, n, name, part=PART):
    """make(lanes, limits or None) -> motions. -> per motion the measures and the search result."""
    c = CONDITIONS[cond]
    if c is None:
        P = P_.Path(B.Reach5(more=True) if cond == 'P0w' else B.Reach5(-30 * D, 30 * D) if cond == 'P4' else B.tables.Reach(), 30. if cond == 'P4' else 5.)
    else:
        P = B.Path5(B.Reach5(-c[0] * D, c[0] * D))
    out, t0 = [], time.time()
    for a in range(0, n, part):
        torch.manual_seed(0)
        lanes = list(range(a, min(a + part, n)))
        M = make(lanes, (0., 0., 0.) if c is None else (-c[0] * D, c[0] * D, c[1] * D, (c[2] * D, c[3] * D) if len(c) > 2 else None))
        if c is None:
            M.goal, M.fine = M.goal[..., :4], M.fine[..., :4]
        A = P_.solve(P, M, 'C2')
        if 'pitch' not in A:
            y = A['fine']
            ang = [torch.stack(B.angles(B.from_g(P.r.stand(x[:, :3], x[:, 3:5].clamp(0, .252))[:, :3, :3] @ P.r.arm(x[:, 5:])[:, :3, :3])), 1) for x in y.reshape(-1, 10).split(60_000)]
            A['pitch'], A['roll'] = (z.view(*y.shape[:2]) for z in torch.cat(ang)[:, 1:].T)
        out.append(cpu(dict(measures=B.measures(P.r, M, A), kinds=A['kinds'], x=A['x'], live=M.live, dist=A['dist'], pitch=A['pitch'], roll=A['roll'], held=M.held, beam=M.beam, share=A['share_of_starts'])))
        torch.cuda.empty_cache()
    m = {k: torch.cat([o['measures'][k] for o in out]) for k in out[0]['measures']}
    print('SEARCH', name, cond, 'found', round(float(m['ok'].mean()), 4), 'of', len(m['ok']), round(time.time() - t0), 's', flush=True)
    return dict(measures=m, kinds=torch.cat([o['kinds'] for o in out]), parts=out, seconds=time.time() - t0)


def run(policy, n, conds):
    for c in conds or CONDITIONS:
        f = HERE / f'cache/pitch_{policy}_{c}_{n}.pt'
        if f.exists():
            continue
        r = search(c, lambda lanes, l: B.Goal(SOURCE[policy], lanes, *l), n, policy)
        torch.save(r, f)


def warm(policy, n):
    old = [torch.load(HERE / f'cache/pitch_{policy}_{c}_{n}.pt', weights_only=False)['parts'] for c in ('P0', 'P0w')]
    for cond in ('P2r', 'P3r', 'P3g', 'P4'):
        c, t0, out = CONDITIONS[cond], time.time(), []
        P = P_.Path(B.tables.Reach(), 30.) if c is None else B.Path5(B.tables.Reach())
        for k, a in enumerate(range(0, n, PART)):
            M = B.Goal(SOURCE[policy], list(range(a, min(a + PART, n))), *((0., 0., 0.) if c is None else (-c[0] * D, c[0] * D, c[1] * D, (c[2] * D, c[3] * D) if len(c) > 2 else None)))
            if c is None:
                M.goal, M.fine = M.goal[..., :4], M.fine[..., :4]
            box, one, best = M.boxes(), torch.full((len(M.live),), .1, device=DEV), None
            for o in old:
                x, _ = P.optimise(o[k]['x'].to(DEV), M.goal, M.live, box, one, 'C2', 60, first=8)
                q = P.check(x, M.live, M.fine, box, one)[0]
                g = q['ok'].cpu()
                best = g if best is None else best | g
            out.append(best)
            torch.cuda.empty_cache()
        ok = torch.cat(out)
        torch.save(ok, HERE / f'cache/pitch_{policy}_{cond}warm_{n}.pt')
        print('WARM', policy, cond, 'found', round(float(ok.float().mean()), 4), round(time.time() - t0), 's', flush=True)


def report(n):
    R = {p: {c: torch.load(f, weights_only=False) for c in CONDITIONS if (f := HERE / f'cache/pitch_{p}_{c}_{n}.pt').exists()} for p in SOURCE}
    out = dict(rule='knowledge/tasks/ee_motion_plan.md', starts=n, note='kinematic and geometric search; not found is not impossible. Conditions are nested: `union` counts a motion as found if a stricter condition found it', policies={})
    inside = dict(P0=('L0', 'P1'), P0w=('P0', 'L0', 'P1'), P1=('L0',), P2=('L0', 'P1'), P3=('L0', 'P1', 'P2'), P2r=('L0', 'P1', 'P2'), P3g=('L0',), P3r=('L0', 'P1', 'P2', 'P3', 'P2r', 'P3g'), P4=('P0', 'P0w', 'L0', 'P1', 'P2', 'P3', 'P2r'), L0=())
    for p, z in R.items():
        if 'P0' not in z:
            continue
        ok = {c: z[c]['measures']['ok'] > 0 for c in z}
        uni = {c: torch.stack([ok[c], *(ok[k] for k in inside[c] if k in ok)]).any(0) for c in z}
        for c in ('P2r', 'P3r', 'P3g', 'P4'):
            if (f := HERE / f'cache/pitch_{p}_{c}warm_{n}.pt').exists() and c in uni:
                w = torch.load(f)
                for k in uni:
                    if k == c or c in inside.get(k, ()) or (c != 'P4' and k == 'P4'):
                        uni[k] = uni[k] | w
        base = ok['P0'] | ok.get('P0w', ok['P0'])
        q = {}
        for c in z:
            m = z[c]['measures']
            good = ok[c]
            d = uni[c].float() - base.float()
            q[c] = dict(found=round(float(good.float().mean()), 4), union=round(float(uni[c].float().mean()), 4), of_the_failures_of_P0_now_found=round(float((uni[c] & ~base).sum() / (~base).sum().clamp_min(1)), 4), union_minus_P0=[round(float(d.mean()), 4), round(float(1.96 * d.std() / n ** .5), 4)], seconds=round(z[c]['seconds']),
                        conditions_kept={k: round(float(v), 3) for k, v in zip(P_.KINDS, z[c]['kinds'].float().mean(0))}, best_attempt={k: round(float(v.mean()), 4) for k, v in m.items() if k.startswith('contact')}, where_found={k: round(float(v[good].median()), 4) for k, v in m.items() if not k.startswith('contact') and k != 'ok'},
                        base_keeps_rolling_005=round(float((good & (m['base_slowest_in_grasp'] >= .05)).float().mean()), 4))
        # which part is freed: best attempts of the same motions, with P0 (or P0w where only that found one) against each condition; the difference start by start
        parts = [k for k in z['P0']['measures'] if k.startswith('contact_') and k[8:] not in ('approach', 'grasp', 'leave')]
        for c in z:
            a, b = z['P0']['measures'], z[c]['measures']
            q[c]['contact_change_by_part'] = {k[8:]: [round(float(a[k].mean()), 4), *(lambda d: [round(float(d.mean()), 4), round(float(1.96 * d.std() / n ** .5), 4)])(b[k] - a[k])] for k in parts + ['contact_approach', 'contact_grasp', 'contact_leave']}
            r = ok[c] & ~base
            q[c]['parts_in_contact_with_P0_in_the_motions_freed'] = {k[8:]: int((a[k][r] > 0).sum()) for k in parts} | dict(motions=int(r.sum()))
        out['policies'][p] = q
        print(p)
        for c, r in q.items():
            print(f"  {c:4s} found {r['found']:.3f} union {r['union']:.3f} rescued {r['of_the_failures_of_P0_now_found']:.3f} diff {r['union_minus_P0']} {r['seconds']} s  contact a/g/l", [r['best_attempt'][f'contact_{k}'] for k in ('approach', 'grasp', 'leave')], 'pitch', [r['where_found'].get(f'pitch_largest_{k}_deg') for k in ('approach', 'grasp', 'leave')])
    json.dump(out, open(HERE / 'results/pitch_path.json', 'w'), indent=1)
    for p, q in out['policies'].items():
        for c in ('P0w', 'P2r', 'P3r', 'P3g', 'P4'):
            if c in q:
                print(p, c, 'contact by part [P0, change, 95 %]', {k: v for k, v in q[c]['contact_change_by_part'].items() if v[0] > .01 or abs(v[1]) > .01}, 'freed', q[c]['parts_in_contact_with_P0_in_the_motions_freed'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    col = dict(S1b='#eb6834', S3a='#2a78d6')
    for i, (p, q) in enumerate(out['policies'].items()):
        x = [j + .38 * (i - .5) for j in range(len(q))]
        b = ax[0].bar(x, [100 * r['found'] for r in q.values()], .35, color=col[p], label=p)
        ax[0].bar_label(b, fmt='%.0f', fontsize=8)
        ax[0].set_xticks(range(len(q)), q)
        b = ax[1].bar(x, [100 * r['of_the_failures_of_P0_now_found'] for r in q.values()], .35, color=col[p], label=p)
        ax[1].bar_label(b, fmt='%.0f', fontsize=8)
        ax[1].set_xticks(range(len(q)), q)
    ax[0].set(ylabel=f'whole-body motion found [% of {n}]', ylim=(0, 100))
    ax[1].set(ylabel='failures of P0 found now [%]', ylim=(0, 100))
    for z in ax:
        z.legend(frameon=False), z.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(), fig.savefig(HERE / 'figures/pitch_path.png', dpi=130)


if __name__ == '__main__':
    a = sys.argv[2:]
    n = next((int(x[2:]) for x in a if x.startswith('n=')), 256)
    a = [x for x in a if not x.startswith('n=')]
    if sys.argv[1] == 'run':
        run(a[0], n, a[1:])
    elif sys.argv[1] == 'warm':
        warm(a[0], n)
    else:
        report(n)
