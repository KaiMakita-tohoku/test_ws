"""python sections.py    where along the motion is the whole body lost? -> results/sections.json, cache/sections.pt

Five sections: far (TCP more than 1 m from the object), prepare (last metre up to the beam), closing (beam to hold), lift (hold to 0.5 s later), leave (the rest).
1. Contact of the best attempt of the full solution by section and part. The solver spreads what does not fit, so this alone does not show the cause.
2. Cuts, the solver again: only the motion up to the hold / only from the beam on. A motion that is found once a piece is taken away was lost by that piece or by joining the two."""
import json
import time

import torch

import path as P_
import tables
from chain import load
from collision import FACES, PARTS
from compare import Some
from model import HERE

DEV, SECTIONS = 'cuda:0', ('far', 'prepare', 'closing', 'lift', 'leave')


def section_of(name, D, sub=.02):
    """Section of every fine time [N, F] (-1: over), and ticks of the beam and the hold."""
    d = torch.load(HERE / f'cache/motion_{name}.pt', weights_only=False, map_location='cpu')
    i = torch.as_tensor(D['lanes'])
    m, n = d['motion'], d['ticks'][i]
    F = D['C2']['dist'].shape[1]
    t = (torch.arange(F) * round(sub / .01))[None]
    p = m['pref'][i][:, t[0].clamp_max(m['pref'].shape[1] - 1)]
    st, ir = m['state'][i], m['ir'][i]
    live = m['live'][i]
    hold = torch.where(((st == 2) & live).any(1), ((st == 2) & live).float().argmax(1), n - 1)
    beam = torch.where((ir & live).any(1), (ir & live).float().argmax(1), n - 1)
    beam = torch.minimum(beam, hold)
    far = (p[..., :2] - d['scene']['obj'][i][:, None, :2]).norm(dim=-1) > 1.
    s = torch.where(t < beam[:, None], torch.where(far, 0, 1), torch.where(t < hold[:, None], 2, torch.where(t < hold[:, None] + 50, 3, 4)))
    # 'far' ends for good at the first moment inside 1 m
    first = torch.where((~far).any(1), (~far).float().argmax(1), F)
    s = torch.where((s == 0) & (torch.arange(F)[None] >= first[:, None]), 1, s)
    return torch.where(t <= (n - 1)[:, None], s, -1), beam, hold


class Cut(Some):
    def cut(self, lo, hi):
        """Only the knots lo .. hi of every motion."""
        N, K = self.live.shape
        last = self.live.sum(1) - 1
        lo, hi = lo.clamp_min(0).to(DEV), torch.minimum(hi.to(DEV), last)
        lo = torch.minimum(lo, hi - 3).clamp_min(0)
        L = int((hi - lo).max()) + 1
        a = torch.arange(N, device=DEV)[:, None]
        k = torch.minimum(lo[:, None] + torch.arange(L, device=DEV)[None], hi[:, None])
        f = torch.minimum(lo[:, None] * 5 + torch.arange((L - 1) * 5 + 1, device=DEV)[None], hi[:, None] * 5)
        self.goal, self.fine = self.goal[a, k], self.fine[a, f]
        self.live, self.kh = torch.arange(L, device=DEV)[None] <= (hi - lo)[:, None], (self.kh - lo).clamp_min(0)
        self.kh = torch.minimum(self.kh, hi - lo)
        return self


def main():
    out, keep = {}, {}
    P = P_.Path(tables.Reach())
    for name in ('R3', 'D4', 'D3G', 'E3'):
        t0, D = time.time(), load(name)
        S, beam, hold = section_of(name, D)
        no = ~D['C2']['ok']
        c = D['C2']['dist'] < 0                                             # [N, F, parts]
        r = dict(misses=int(no.sum()), contact_seconds={}, share_of_misses_in_contact={}, part={}, face={})
        for j, q in enumerate(SECTIONS):
            h = c[no] & (S[no] == j)[..., None]
            r['contact_seconds'][q] = round(.02 * float(h.any(-1).sum(1).float().mean()), 2)
            r['share_of_misses_in_contact'][q] = round(float(h.any(-1).any(1).float().mean()), 2)
            r['part'][q] = {p: round(float(h[..., i].any(1).float().mean()), 2) for i, p in enumerate(PARTS) if h[..., i].any()}
            f = D['C2']['face'][no][h]
            r['face'][q] = {w: round(float((f == i).float().mean()), 2) for i, w in enumerate(FACES)} if len(f) else {}
        lanes = [int(x) for x, y in zip(D['lanes'], no) if y]
        if name in ('R3', 'D4'):
            z = {}
            kb, kh = beam[no] // 10, hold[no] // 10
            for what, lo, hi in (('up_to_the_hold', 0 * kb, kh + 1), ('from_the_beam_on', kb, kb * 0 + 10 ** 6), ('one_second_around', kb - 5, kh + 5)):
                torch.manual_seed(0)
                z[what] = P_.solve(P, Cut(name, lanes).cut(lo, hi), 'C2')['ok'].cpu()
            a, b, m = z['up_to_the_hold'], z['from_the_beam_on'], z['one_second_around']
            f = lambda v: round(float(v.float().mean()), 3)
            r['cuts'] = dict({k: f(v) for k, v in z.items()}, both_halves_but_not_together=f(a & b), only_the_way_in_fails=f(~a & b), only_the_way_out_fails=f(a & ~b), both_fail=f(~a & ~b), grasp_itself_fails=f(~m))
            keep[name] = dict(lanes=lanes, **z)
            if name == 'R3':
                r['lanes'] = {q: {k: bool(v[lanes.index(q)]) for k, v in z.items()} for q in (104, 993)}
        if name == 'R3':
            L = [int(x) for x in D['lanes']]
            r['examples'] = {}
            for q in (833, 104, 993):
                i = L.index(q)
                r['examples'][q] = dict(found=bool(D['C2']['ok'][i]), yaw_side=round(float(D['stats']['side_ir'][i])), depth_cm=round(100 * float(D['stats']['depth_max'][i]), 1), v_hold=round(float(D['stats']['v_at_hold'][i]), 2), turn=round(float(D['stats']['turn_grasp'][i]), 1),
                                        sections={w: dict(seconds=round(.02 * int((S[i] == j).sum()), 2), smallest_distance_mm={p: round(1000 * float(D['C2']['dist'][i][S[i] == j][:, k].min())) for k, p in enumerate(PARTS) if float(D['C2']['dist'][i][S[i] == j][:, k].min()) < .03}) for j, w in enumerate(SECTIONS) if (S[i] == j).any()})
        out[name] = r
        print('SECTIONS', name, json.dumps(r), round(time.time() - t0), 's', flush=True)
        json.dump(out, open(HERE / 'results/sections.json', 'w'), indent=1)
        torch.save(keep, HERE / 'cache/sections.pt')


def f1():
    """python sections.py f1    does the share of fitting poses alone (F1, chain.py) point to the same section and predict the cuts? -> results/sections_f1.json"""
    from evaluator import auc
    S, C, out = torch.load(HERE / 'cache/sections.pt', weights_only=False), torch.load(HERE / 'cache/chain.pt', weights_only=False), {}
    pre, y_pre, post, y_post = [], [], [], []
    for n in ('R3', 'D4', 'D3G', 'E3'):
        D, c = load(n), C[n]
        sec, beam, hold = section_of(n, D)
        s2 = sec[:, ::10]
        K = min(s2.shape[1], c['share'].shape[1])
        sh, s2 = torch.where(c['on'], c['share'], 1.)[:, :K], s2[:, :K]
        no, k, low = ~D['C2']['ok'], sh.argmin(1), sh.amin(1)
        w = s2[torch.arange(len(k)), k]
        out[n] = {'worst_moment_by_section_in_misses': {q: round(float((w[no] == j).float().mean()), 2) for j, q in enumerate(SECTIONS)}, 'misses_with_share_below_2_percent': round(float((low[no] < .02).float().mean()), 2), 'found_with_share_below_2_percent': round(float((low[~no] < .02).float().mean()), 2)}
        if n in S:
            L = D['lanes'].tolist()
            i, t = torch.tensor([L.index(q) for q in S[n]['lanes']]), torch.arange(K)[None] * 20
            pre.append(torch.where(t <= hold[i][:, None] + 10, sh[i], 1.).amin(1)), y_pre.append(S[n]['up_to_the_hold'])
            post.append(torch.where(t >= beam[i][:, None], sh[i], 1.).amin(1)), y_post.append(S[n]['from_the_beam_on'])
    out['auc_of_F1_on_the_cuts'] = dict(up_to_the_hold=round(auc(torch.cat(pre), torch.cat(y_pre)), 3), from_the_beam_on=round(auc(torch.cat(post), torch.cat(y_post)), 3), motions=len(torch.cat(pre)))
    json.dump(out, open(HERE / 'results/sections_f1.json', 'w'), indent=1)
    print(json.dumps(out))


if __name__ == '__main__':
    import sys
    f1() if 'f1' in sys.argv else main()
