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

    def next(self):
        """Plans the next shard from what is there."""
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


def report(run, say=print):
    r = subprocess.run([sys.executable, '-W', 'ignore', '-m', 'ee_grasp_field.explore.report', str(run)], cwd=HERE.parent, capture_output=True, text=True)
    say('REPORT', (r.stdout.strip().split('\n') or [''])[-1] if not r.returncode else 'failed: ' + r.stderr[-400:])


if __name__ == '__main__':
    main()
