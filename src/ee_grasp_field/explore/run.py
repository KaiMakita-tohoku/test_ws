"""The automatic search. python -m ee_grasp_field.explore.run RUN [--config FILE] [--max-trials N] [--max-seconds S] [--plan]

RUN is a name (src/ee_grasp_field/cache/explore/RUN) or a folder. The same command goes on where it was stopped; finished batches are never run again; a file STOP in the folder ends it after the present shard. --plan only says what would come.
Order: grid -> the same grid with 1000 Hz (gate: at least 95 % the same outcome, else stop) -> Sobol -> independent check -> the old gripper on the check -> rounds of places in question, from time to time a new check. A shard = one simulator with fixed objects per lane and many batches."""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from .. import HERE
from .model import DEV, Model, neighbours, scores
from .space import Space, load

GATE = .95


def folder(run):
    return Path(run) if os.sep in run else HERE / 'cache/explore' / run


def shards(run):
    """All planned shards in order: name, stage, batches, lanes, finished batches."""
    out = []
    for f in sorted((run / 'shards').glob('*.json')):
        z = json.load(open(f))
        out.append(z | dict(name=f.stem, done=len(list((run / f'data/{f.stem}').glob('*.pt')))))
    return out


def read(run, stages, grip='v040', hz=None):
    """X, success, why, shard number of all finished trials of these stages."""
    X, y, w, s = [], [], [], []
    conf = load(run / 'config.json') if (run / 'config.json').exists() else {}
    for other in conf.get('reuse', []):                                      # finished runs with the same ranges
        r = folder(other)
        assert load(r / 'config.json')['variables'] == conf['variables'], 'other ranges'
        a = read(r, stages, grip, hz)
        if len(a[1]):
            X.append(a[0]), y.append(a[1]), w.append(a[2]), s.append(-1 - a[3])
    for k, z in enumerate(shards(run)):
        if z['stage'] in stages and z['grip'] == grip and (hz is None or z['hz'] == hz):
            for f in sorted((run / f'data/{z["name"]}').glob('*.pt')):
                b = torch.load(f, weights_only=False)
                X.append(b['X']), y.append(b['result']['success']), w.append(b['result']['why']), s.append(torch.full((len(b['X']),), k))
    return (torch.cat(X), torch.cat(y).float(), torch.cat(w), torch.cat(s)) if X else (torch.zeros(0, 16), torch.zeros(0), torch.zeros(0), torch.zeros(0))


LEARN = ('grid', 'sobol', 'adapt')


class Plan:
    def __init__(self, run, conf):
        self.run, self.conf, self.sp = run, conf, Space(conf)
        self.N, self.K = conf['lanes'], conf['batches_per_shard']

    def write(self, stage, X, grip='v040', hz=None, **more):
        n = len(shards(self.run))
        name = f'{n:04d}_{stage}'
        (self.run / 'shards').mkdir(exist_ok=True)
        torch.save(dict(X=X.float(), stage=stage, seed=self.conf['seed'] * 10_000 + n if 'seed' not in more else more['seed'], grip=grip, hz=hz), self.run / f'shards/{name}.pt')
        json.dump(dict(stage=stage, batches=len(X), lanes=X.shape[1], grip=grip, hz=hz or self.conf['physics_hz']), open(self.run / f'shards/{name}.json', 'w'))
        return name

    def sizes(self, X, S):
        """Every lane keeps the sizes S [N, 3] in all batches."""
        X = X.clone()
        for k, n in enumerate(self.conf['sizes_of_a_lane']):
            X[..., self.sp.i[n]] = S[:, k]
        return X

    def of(self, X):
        return X[..., [self.sp.i[n] for n in self.conf['sizes_of_a_lane']]]

    def by_speed(self, X, S):
        """[K * N, variables] -> [K, N, variables]: batches of one kind of speed (a batch lasts as long as its slowest)."""
        o = X[:, self.sp.i['v']].argsort(descending=True)
        return self.sizes(X[o].view(-1, self.N, X.shape[1]), S)

    def sobol(self, seed, number, stage):
        X = self.sp.sobol(self.K * self.N, seed, skip=number * self.K * self.N)
        g = torch.Generator().manual_seed(seed + number)
        return self.write(stage, self.by_speed(X, self.of(X[torch.randperm(len(X), generator=g)[:self.N]])))

    def pick(self, model, S, k, K, g, weight):
        """One point per lane out of random candidates with its sizes, speeds of the k-th of K bands."""
        C = self.conf['stages']['candidates_per_lane']
        u = torch.rand(self.N * C, len(self.sp.names), generator=g)
        u[:, self.sp.i['v']] = 1 - (k + u[:, self.sp.i['v']]) / K
        X = self.sizes(self.sp.scale(u).view(self.N, C, -1).transpose(0, 1), S).transpose(0, 1).reshape(self.N * C, -1)
        w = weight(X).view(self.N, C).cpu()
        i = torch.multinomial(w.clamp_min(0) + 1e-9, 1, generator=g)[:, 0]
        return X.view(self.N, C, -1)[torch.arange(self.N), i]

    @staticmethod
    def border(p):
        """Weight of a predicted rate: largest around 0.8, where a grasp becomes safe enough."""
        z = torch.logit(p.clamp(1e-4, 1 - 1e-4))
        return torch.exp(-.5 * ((z - 1.4) / 1.3).square())

    def adapt(self, number):
        """Places in question: near the border; where the function and the trials beside disagree; far from all trials; the border again with 0.5 .. 2 deg between the trials."""
        a, g = self.conf['adapt'], torch.Generator().manual_seed(self.conf['seed'] * 7919 + number)
        X, y, _, _ = read(self.run, LEARN)
        m = Model(self.conf).fit(X, y)
        p, U = m(X).cpu(), self.sp.unit(X)
        n = {k: max(1, round(self.K * a[k])) for k in ('misfit', 'thin', 'fine_angle')}
        n['border'] = self.K - sum(n.values())
        # lanes take the sizes of trials at the border
        base = torch.multinomial(self.border(p) + 1e-9, self.N, replacement=len(p) < 4 * self.N, generator=g)
        S, out = self.of(X[base]), []
        for k in range(n['border']):
            out.append(self.pick(m, S, k, n['border'], g, lambda x: self.border(m(x))))
        # disagreement: mean residual of the 12 nearest trials
        q = torch.randperm(len(X), generator=g)[:40_000]
        _, j = neighbours(U[q].to(DEV), U.to(DEV), 13)
        r = (y - p).to(DEV)[j[:, 1:]].mean(1).abs().cpu()
        for k in range(n['misfit']):
            c = q[torch.multinomial(r.clamp_min(1e-6).square(), self.N, replacement=True, generator=g)]
            V = U[c] + .03 * torch.randn(self.N, U.shape[1], generator=g)
            out.append(self.sizes(self.sp.wrap(self.sp.scale(V.clamp(0, 1))), S))
        some = U[torch.randperm(len(U), generator=g)[:30_000]].to(DEV)
        for k in range(n['thin']):
            far = lambda x: neighbours(self.sp.unit(x).to(DEV), some, 1)[0][:, 0].square() * (m(x) > .05)
            C, self.conf['stages']['candidates_per_lane'] = self.conf['stages']['candidates_per_lane'], 6
            out.append(self.pick(m, S, k, n['thin'], g, far))
            self.conf['stages']['candidates_per_lane'] = C
        st = torch.tensor(a['angle_step_deg'])
        for k in range(n['fine_angle']):
            V = X[base].clone()
            w = st[torch.randint(len(st), (self.N,), generator=g)] * torch.where(torch.rand(self.N, generator=g) < .5, -1., 1.)
            e = torch.rand(self.N, generator=g) < .5
            V[:, self.sp.i['pitch']] += w * e
            V[:, self.sp.i['al']] += w * ~e
            out.append(self.sp.wrap(V))
        return self.write('adapt', torch.stack(out))

    def check(self, number):
        """Never used for a fit: half of it even over all ranges, half near the border as the present function sees it. Own random numbers."""
        g = torch.Generator().manual_seed(self.conf['seed'] * 104_729 + number)
        X, y, _, _ = read(self.run, LEARN)
        m, K = Model(self.conf).fit(X, y), 4
        E = self.sp.sobol(K * self.N, 900_000 + self.conf['seed'], skip=number * K * self.N)
        S = self.of(E[torch.randperm(len(E), generator=g)[:self.N]])
        even = self.by_speed(E[:self.N * 2], S)
        near = torch.stack([self.pick(m, S, k, 2, g, lambda x: self.border(m(x))) for k in range(2)])
        return self.write('check', torch.cat((even, near)))

    # ---------------------------------------------------------------- main run
    def model(self, grown=1.1):
        """The function of now: fitted anew when there are a tenth more trials."""
        X, y, _, _ = read(self.run, LEARN)
        f = sorted((self.run / 'functions').glob('*.pt'))
        if f and len(X) < grown * int(f[-1].stem):
            return Model.read(f[-1]), X, y
        (self.run / 'functions').mkdir(exist_ok=True)
        m = Model(self.conf).fit(X, y)
        m.save(self.run / f'functions/{len(X):08d}.pt')
        return m, X, y

    def reach(self, X):
        """Does a static whole-body pose exist for this pitch, yaw to the edge and depth (some height of the board)?"""
        if not hasattr(self, 'poses'):
            from ..common import tables
            A, G, _ = tables()
            self.poses = (G['count'][..., list(A.CONDS).index('free')] > 0).any(1), A
        t, A = self.poses                                                    # [pitch, depth, yaw]
        i, yaw = self.sp.i, X[:, self.sp.i['edge']] - X[:, self.sp.i['al']]
        p = ((X[:, i['pitch']] + 30) / 5).round().long()
        d = ((X[:, i['depth']] - .05) / .05).round().long().clamp(0, len(A.DEPTHS) - 1)
        y = torch.remainder(torch.round((yaw + 180) / 15), 24).long()
        ok = (p >= 0) & (p < len(A.PITCHES))
        return t[p.clamp(0, len(A.PITCHES) - 1), d, y] & ok

    def focus(self, number):
        """One shard: where a grasp is 50 .. 95 % likely (by bands of speed), great angles between travel and yaw, small steps of the angles, the aim, places the whole body reaches, places where the function is wrong or knows little, and a part even over everything."""
        q, g = self.conf['focus'], torch.Generator().manual_seed(self.conf['seed'] * 15_485_863 + number)
        m, X, y = self.model()
        p, i = m(X).cpu(), self.sp.i
        def border(r):
            z = torch.logit(r.clamp(1e-4, 1 - 1e-4))
            return torch.exp(-.5 * ((z - z.clamp(0., 2.94)) / .7).square())   # flat from 50 to 95 %
        w = border(p) + 1e-9
        n = int(q['share_of_small_objects'] * self.N)
        small = X[:, i['d']] <= q['small']
        base = torch.cat((torch.multinomial(w * small, n, replacement=True, generator=g), torch.multinomial(w * ~small, self.N - n, replacement=True, generator=g)))
        S, out = self.of(X[base]), []

        def draw(weight, C=self.conf['stages']['candidates_per_lane'], **fix):
            V = self.sp.scale(torch.rand(self.N * C, len(self.sp.names), generator=g))
            for a, f in fix.items():
                V[:, i[a]] = f(torch.rand(len(V), generator=g))
            V = self.sizes(V.view(self.N, C, -1).transpose(0, 1), S).transpose(0, 1).reshape(self.N * C, -1)
            k = torch.multinomial(weight(V).cpu().view(self.N, C) + 1e-9, 1, generator=g)[:, 0]
            return V.view(self.N, C, -1)[torch.arange(self.N), k]
        v = q['speed_bands_of_the_border']
        for k in range(q['border']):
            a, b = v[len(v) - 2 - k % (len(v) - 1)], v[len(v) - 1 - k % (len(v) - 1)]
            out.append(draw(lambda x: border(m(x)), v=lambda u: a + (b - a) * u))
        for _ in range(q['slant']):
            out.append(draw(lambda x: border(m(x)) + .02, al=lambda u: torch.where(u < .5, -1., 1.) * (40 + 140 * (2 * u % 1))))
        st = torch.tensor(q['angle_step_deg'])
        for _ in range(q['angles']):
            V, d = X[base].clone(), st[torch.randint(len(st), (self.N,), generator=g)] * torch.where(torch.rand(self.N, generator=g) < .5, -1., 1.)
            e = torch.randint(3, (self.N,), generator=g)                     # pitch, direction, both
            V[:, i['pitch']] += d * (e != 1)
            V[:, i['al']] += d * (e != 0)
            out.append(self.sp.wrap(V))
        for k in range(q['aim']):                                            # one thing at a time: where along the side (or how high) does this grasp still work?
            V, u = X[base].clone(), torch.rand(self.N, generator=g)
            n_ = 'side' if k % 2 == 0 else 'clear'
            a, b = self.sp.v[n_]['range']
            V[:, i[n_]] = a + (b - a) * u
            out.append(V)
        for _ in range(q['reach']):
            out.append(draw(lambda x: self.reach(x).float() * (border(m(x)).cpu() + .03), pitch=lambda u: -15 + 45 * u, depth=lambda u: .04 + .26 * u))
        U = self.sp.unit(X)
        for _ in range(q['misfit']):
            j = torch.randperm(len(X), generator=g)[:40_000]
            ref = torch.randperm(len(X), generator=g)[:600_000]
            _, t = neighbours(U[j].to(DEV), U[ref].to(DEV), 13)
            r = (y - p)[ref].to(DEV)[t[:, 1:]].mean(1).abs().cpu()
            c = j[torch.multinomial(r.clamp_min(1e-6).square(), self.N, replacement=True, generator=g)]
            V = self.sp.scale((U[c] + .03 * torch.randn(self.N, U.shape[1], generator=g)).clamp(0, 1))
            out.append(self.sizes(self.sp.wrap(V), S))
        some = U[torch.randperm(len(U), generator=g)[:30_000]].to(DEV)
        for _ in range(q['thin']):
            out.append(draw(lambda x: neighbours(self.sp.unit(x).to(DEV), some, 1)[0][:, 0].square() * (m(x) > .05), C=6))
        for _ in range(q['wide']):
            out.append(self.sizes(self.sp.sobol(self.N, 700_000 + self.conf['seed'], skip=number * self.N), S))
        return self.write('adapt', torch.stack(out))

    def final(self):
        """The last judgement: drawn once, after the last fit, with random numbers used nowhere else. Batches: 2 even over all ranges, 2 near the border of the final function; then single conditions with 64 trials each: as many conditions drawn without asking the function and of those it calls 90 %; then the aim, step by step."""
        q, g = self.conf['final'], torch.Generator().manual_seed(self.conf['seed'] * 32_452_843 + 17)
        m, _, _ = self.model(grown=1.000001)
        E, i = self.sp.sobol(2 * self.N, 31_337 + self.conf['seed']), self.sp.i
        S = self.of(E[torch.randperm(len(E), generator=g)[:self.N]])
        near = torch.stack([self.pick(m, S, k, 2, g, lambda x: self.border(m(x))) for k in range(2)])
        self.write('final', torch.cat((self.by_speed(E, S), near)))
        u = lambda n, a, b: a + (b - a) * torch.rand(n, generator=g)

        def conditions(n):
            """As an EE motion might ask for: no function asked."""
            V = self.sp.scale(torch.rand(n, len(self.sp.names), generator=g))
            al = u(n, -75, 75)
            for a, t in dict(pitch=u(n, -20, 60), al=al, v=u(n, .2, 1.8), vz=u(n, -.15, .15), d=u(n, .018, .065), h=u(n, .06, .12), m=u(n, .05, .25), mu_f=self.sp.step('mu_f', u(n, .5, .9)), mu_t=self.sp.step('mu_t', u(n, .5, .9)), close=torch.full((n,), .4), delay=torch.full((n,), .01), torque=torch.full((n,), 1.3), side=.042 * torch.sin(al * math.pi / 180) + u(n, -.02, .02), clear=u(n, .002, .04)).items():
                V[:, i[a]] = t
            return V

        def repeat(C, n):
            """n trials around each condition: aim +-3 mm, height +-3 mm, angles +-1 deg, speed +-2 %, another table and place each time."""
            V = C.repeat_interleave(n, 0)
            k = len(V)
            V[:, i['side']] += u(k, -.003, .003)
            V[:, i['clear']] = (V[:, i['clear']] + u(k, -.003, .003)).clamp_min(.001)
            V[:, i['pitch']] += u(k, -1, 1)
            V[:, i['al']] += u(k, -1, 1)
            V[:, i['v']] *= u(k, .98, 1.02)
            V[:, i['edge']], V[:, i['depth']] = u(k, -180, 180), u(k, .03, .25)
            return V
        per, n = self.N // q['same'], q['points']
        A = conditions(n)
        B = conditions(40 * n)
        B = B[(m(B) >= .9).cpu()][:n]
        C = torch.cat((A, B))
        C = C[torch.arange(len(C)).view(2, n).T.flatten()]                   # both kinds in every batch
        rows = [repeat(C[k:k + per], q['same']) for k in range(0, len(C), per)]
        names = [self.write('final', torch.stack([r])) for r in rows]        # sizes belong to a lane: one shard each
        torch.save(dict(X=C, free=(torch.arange(len(C)) % 2 == 0), shards=names, same=q['same'], said=m(C).cpu()), self.run / 'final_points.pt')
        n = q['aim_conditions']
        C = conditions(60 * n)
        V = C.clone()
        V[:, i['side']] = .042 * torch.sin(V[:, i['al']] * math.pi / 180)
        C = C[((m(V) > .5)).cpu()][:n]                                       # conditions with some chance; the aim is then walked through, not chosen
        s = torch.linspace(-.048, .048, 32)
        X = C.repeat_interleave(64, 0)
        X[:, i['side']] = s.repeat_interleave(2).repeat(n) + u(len(X), -.0015, .0015)
        X[:, i['edge']], X[:, i['depth']] = u(len(X), -180, 180), u(len(X), .03, .25)
        name = self.write('final', X[None])
        torch.save(dict(X=C, side=s, shard=name), self.run / 'final_aim.pt')

    def next(self):
        """Plans the next shard from what is there."""
        if 'focus' in self.conf:
            return self.focus(sum(q['stage'] == 'adapt' for q in shards(self.run)))
        z, c = shards(self.run), self.conf['stages']
        n = lambda s, **k: sum(q['stage'] == s and all(q[a] == b for a, b in k.items()) for q in z)
        if not n('grid'):
            return self.write('grid', self.sp.grid(self.conf['seed'])[None])
        if not n('gate'):
            f = next(q for q in z if q['stage'] == 'grid')['name']
            o = torch.load(self.run / f'shards/{f}.pt', weights_only=False)
            return self.write('gate', o['X'], hz=1000, seed=o['seed'])
        if n('sobol') < c['sobol_shards']:
            return self.sobol(self.conf['seed'], n('sobol'), 'sobol')
        if not n('check'):
            return self.check(0)
        if not n('old'):
            f = next(q for q in z if q['stage'] == 'check')['name']
            o = torch.load(self.run / f'shards/{f}.pt', weights_only=False)
            return self.write('old', o['X'], grip='old', seed=o['seed'])
        if n('adapt') >= n('check') * c['check_every_rounds'] * c['adapt_shards_per_round']:
            return self.check(n('check'))
        return self.adapt(n('adapt'))


def gate(run):
    """Same trials with 400 and 1000 Hz."""
    a, b = read(run, ('grid',)), read(run, ('gate',))
    if not len(b[1]):
        return None
    same = float((a[1][:len(b[1])] == b[1]).float().mean())
    out = dict(trials=len(b[1]), same_outcome=round(same, 4), success_400=round(float(a[1].mean()), 4), success_1000=round(float(b[1].mean()), 4), only_400=int((a[1] > b[1]).sum()), only_1000=int((a[1] < b[1]).sum()), passed=same >= GATE)
    json.dump(out, open(run / 'gate.json', 'w'), indent=1)
    return out


def main():
    q = argparse.ArgumentParser()
    q.add_argument('run'), q.add_argument('--config', default=str(HERE / 'explore/default.json')), q.add_argument('--max-trials', type=int), q.add_argument('--max-seconds', type=float), q.add_argument('--plan', action='store_true')
    a = q.parse_args()
    run = folder(a.run)
    run.mkdir(parents=True, exist_ok=True)
    if (run / 'config.json').exists():
        conf = load(run / 'config.json')
        if '--config' in sys.argv and load(a.config) != conf:
            sys.exit('this run was begun with another configuration: use a new name')
    else:
        conf = load(a.config)
        json.dump(conf, open(run / 'config.json', 'w'), indent=1)
    trials, seconds = a.max_trials or conf['max_trials'], a.max_seconds or conf['max_seconds']
    say = lambda *w: (print(time.strftime('%H:%M:%S'), *w, flush=True), open(run / 'log.txt', 'a').write(' '.join([time.strftime('%F %T'), *map(str, w)]) + '\n'))
    if 'focus' in conf:
        return main_run(run, conf, trials, seconds, say, a.plan)
    P, t0 = Plan(run, conf), time.time()
    spent = json.load(open(run / 'state.json'))['seconds'] if (run / 'state.json').exists() else 0.
    since = 0
    while True:
        z = shards(run)
        have = sum(s['done'] * s['lanes'] for s in z)
        now = spent + time.time() - t0
        json.dump(dict(seconds=round(now), trials=have, shards=len(z)), open(run / 'state.json', 'w'))
        if (run / 'STOP').exists() or have >= trials or now >= seconds:
            say('END', 'trials', have, 'seconds', round(now), 'STOP file' if (run / 'STOP').exists() else 'budget of trials' if have >= trials else 'budget of time')
            break
        g = gate(run)
        if g and not g['passed']:
            say('STOPPED: the two rates of the physics disagree', g)
            sys.exit(3)
        open_ = [s for s in z if s['done'] < s['batches']]
        name = open_[0]['name'] if open_ else P.next()
        s = next(s for s in shards(run) if s['name'] == name)
        if a.plan:
            say('NEXT', name, s)
            break
        torch.cuda.empty_cache()
        t1 = time.time()
        with open(run / f'worker_{name}.log', 'a') as f:
            r = subprocess.run([sys.executable, '-W', 'ignore', '-m', 'ee_grasp_field.explore.worker', str(run), name], stdout=f, stderr=subprocess.STDOUT, cwd=HERE.parent, env=os.environ | dict(EE_SIM_RESTARTS='5')).returncode      # 5: the self check does not start itself again, it ends with code 3
        s = next(s for s in shards(run) if s['name'] == name)
        if r or s['done'] < s['batches']:
            say('STOPPED: worker', name, 'code', r, 'batches', s['done'], 'of', s['batches'], '- see', run / f'worker_{name}.log')
            sys.exit(3)
        say('SHARD', name, 'trials', s['batches'] * s['lanes'], round(time.time() - t1), 's', round(s['batches'] * s['lanes'] / (time.time() - t1)), 'per s')
        since += 1
        if since % conf['report_every_shards'] == 0:
            report(run, say)
    report(run, say)


def work(run, name, say):
    """One worker; anything unusual ends the run."""
    torch.cuda.empty_cache()
    t1 = time.time()
    with open(run / f'worker_{name}.log', 'a') as f:
        r = subprocess.run([sys.executable, '-W', 'ignore', '-m', 'ee_grasp_field.explore.worker', str(run), name], stdout=f, stderr=subprocess.STDOUT, cwd=HERE.parent, env=os.environ | dict(EE_SIM_RESTARTS='5')).returncode
    s = next(s for s in shards(run) if s['name'] == name)
    if r or s['done'] < s['batches']:
        say('STOPPED: worker', name, 'code', r, 'batches', s['done'], 'of', s['batches'], '- see', run / f'worker_{name}.log')
        sys.exit(3)
    say('SHARD', name, 'trials', s['batches'] * s['lanes'], round(time.time() - t1), 's', round(s['batches'] * s['lanes'] / (time.time() - t1)), 'per s')


def main_run(run, conf, trials, seconds, say, plan=False):
    """Focus shards until the budget, a STOP file or a halt of the progress on the monitor; then the final set, once."""
    from .judge import monitor
    P, t0, q = Plan(run, conf), time.time(), conf['monitor']
    spent = json.load(open(run / 'state.json'))['seconds'] if (run / 'state.json').exists() else 0.
    old = sum(s['done'] * s['lanes'] for o in conf['reuse'] for s in shards(folder(o)))
    size = P.N * P.K
    while True:
        z = shards(run)
        have, now = old + sum(s['done'] * s['lanes'] for s in z), spent + time.time() - t0
        json.dump(dict(seconds=round(now), trials=have, of_it_reused=old, shards=len(z)), open(run / 'state.json', 'w'))
        last = any(s['stage'] == 'final' for s in z)
        open_ = [s['name'] for s in z if s['done'] < s['batches']]
        if open_:
            work(run, open_[0], say)
            continue
        if last:
            break
        H = monitor(run, conf, P, have, now, say)
        g = [a['border']['log_loss'] - b['border']['log_loss'] for a, b in zip(H, H[1:])][-q['in_a_row']:]
        flat = len(g) == q['in_a_row'] and max(g) < q['least_gain_of_the_log_loss']
        rate = size / max(60., json.load(open(run / 'rate.json'))['seconds_per_shard']) if (run / 'rate.json').exists() else 290.
        room = conf['final']['points'] * 2 * conf['final']['same'] + 5 * P.N
        why = 'STOP file' if (run / 'STOP').exists() else 'no more progress on the monitor' if flat else 'budget of trials' if have + size + room > trials else 'budget of time' if now + size / rate + conf['final']['seconds_kept_for_it'] > seconds else None
        if plan:
            return say('NEXT', why or 'focus', 'trials', have, 'seconds', round(now))
        if why:
            say('END OF THE SEARCH:', why, 'trials', have, 'seconds', round(now))
            P.final()
            continue
        t1 = time.time()
        name = P.next()
        say('PLANNED', name, round(time.time() - t1), 's')
        work(run, name, say)
        json.dump(dict(seconds_per_shard=time.time() - t1), open(run / 'rate.json', 'w'))
    say('DONE', json.load(open(run / 'state.json')))


def report(run, say=print):
    r = subprocess.run([sys.executable, '-W', 'ignore', '-m', 'ee_grasp_field.explore.report', str(run)], cwd=HERE.parent, capture_output=True, text=True)
    say('REPORT', (r.stdout.strip().split('\n') or [''])[-1] if not r.returncode else 'failed: ' + r.stderr[-400:])


if __name__ == '__main__':
    main()
