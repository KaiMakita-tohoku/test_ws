"""Where the time goes. Nothing is trained: the weights changed by the measured updates are thrown away.

  python far_perf.py measure --envs 2048 [--rollouts 2] [--eval] [--name before]      # one process per number of environments -> one line in results/stage8/perf.jsonl
  python far_perf.py show

Two passes: 'free' (no extra synchronisation: true speed, GPU and CPU load) and 'sections' (GPU waited for at the borders of the sections: shares; slower than free)."""
import argparse
import json
import subprocess
import threading
import time

T00 = time.time()
import torch  # noqa: E402

import far_eval as FE  # noqa: E402
from far_config import HERE, run_info  # noqa: E402

OUT = HERE / 'results/stage8/perf.jsonl'


class Load:
    """GPU utilisation [%], power [W], memory [MiB], CPU per core [%], sampled every 0.5 s."""

    def __enter__(self):
        self.g, self.c, self.on = [], [], True
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()
        return self

    @staticmethod
    def _cpu():
        return [[int(x) for x in l.split()[1:9]] for l in open('/proc/stat') if l.startswith('cpu') and l[3] != ' ']

    def _run(self):
        p = subprocess.Popen(['nvidia-smi', '--query-gpu=utilization.gpu,power.draw,memory.used', '--format=csv,noheader,nounits', '-lms', '500'], stdout=subprocess.PIPE, text=True)
        a = self._cpu()
        for l in p.stdout:
            if not self.on:
                break
            self.g.append([float(x) for x in l.split(',')])
        self.c = [100 * (1 - (sum(y[3:5]) - sum(x[3:5])) / max(1, sum(y) - sum(x))) for x, y in zip(a, self._cpu())]
        p.terminate()

    def __exit__(self, *a):
        self.on = False
        self.th.join()
        g = torch.tensor(self.g)
        self.row = dict(gpu_percent=round(float(g[:, 0].mean()), 1), gpu_watt=round(float(g[:, 1].mean())), vram_mib=int(g[:, 2].max()), cpu_percent_by_core=[round(x) for x in self.c])


class Sections:
    """Exclusive time of wrapped functions (time inside an inner section is not counted in the outer one)."""

    def __init__(self):
        self.t, self.stack, self.undo = {}, [], []

    def _mark(self):
        torch.cuda.synchronize()
        return time.perf_counter()

    def wrap(self, obj, name, label):
        f = getattr(obj, name)

        def g(*a, **k):
            t = self._mark()
            if self.stack:
                self.t[self.stack[-1][0]] = self.t.get(self.stack[-1][0], 0.) + t - self.stack[-1][1]
            self.stack.append([label, t])
            try:
                return f(*a, **k)
            finally:
                t = self._mark()
                q = self.stack.pop()
                self.t[q[0]] = self.t.get(q[0], 0.) + t - q[1]
                if self.stack:
                    self.stack[-1][1] = t
        setattr(obj, name, g)
        self.undo.append((obj, name))

    def off(self):
        for o, n in self.undo:
            delattr(o, n)


def measure(a):
    import far_train4 as F
    from dataclasses import replace
    c = F.config(**F.STAGE8, **{**dict(num_envs=a.envs), **({'minibatches': a.minibatches} if a.minibatches else {})})
    t0 = time.time()
    back = FE.backend(c)
    res = dict(run=run_info(), name=a.name, envs=a.envs, start_up_s=round(time.time() - T00, 1), of_it_simulator_and_checks_s=round(time.time() - t0, 1))
    env = F.GlobalEnv(replace(c, mix=(.2, .2)), F.DEV, back)
    env.gen.manual_seed(0), torch.manual_seed(0)
    alg, _ = F.networks(env, c, 'D4')
    L = F.Learner(alg, c, 1e-5)
    L.actor.train(), L.critic.train()
    with torch.inference_mode():
        env.reset(torch.ones(env.N, dtype=torch.bool, device=F.DEV))

    def collect():
        with torch.inference_mode():
            for _ in range(c.rollout):
                _, r, d, _ = env.step(L.act(env))
                L.result(r, d)
            L.finish(env)
        torch.cuda.synchronize()
    collect(), L.update()                                                   # warm up
    n, t = c.rollout * c.num_envs, [0., 0.]
    with Load() as l:
        for _ in range(a.rollouts):
            t0 = time.perf_counter()
            collect()
            t1 = time.perf_counter()
            L.update()
            torch.cuda.synchronize()
            t[0], t[1] = t[0] + t1 - t0, t[1] + time.perf_counter() - t1
    res['free'] = dict(collect_s=round(t[0] / a.rollouts, 2), update_s=round(t[1] / a.rollouts, 2), transitions_per_s=round(a.rollouts * n / sum(t)), s_per_million=round(1e6 * sum(t) / a.rollouts / n), torch_reserved_mib=torch.cuda.max_memory_reserved() >> 20, **l.row)
    S = Sections()
    for o, f, q in ((back.sim, 'step', 'physics: simulator'), (back.scene, 'write_data_to_sim', 'physics: write commands'), (back.scene, 'update', 'physics: read state'), (back, 'advance', 'physics: python around it'), (env, 'observe', 'observation (map, rays)'), (env, 'via_obs', 'observation (via states)'),
                    (env, 'make_plan', 'plan: curves and limits'), (env, '_depart', 'plan: curves and limits'), (env, '_fallback', 'plan: curves and limits'), (env, 'set_global', 'plan: via states'), (env, 'step_plan', 'step: beam, table, reward, events'), (env, 'reset', 'reset'),
                    (L, 'act', 'policy, critic, sampling'), (L, 'finish', 'advantages'), (L, 'update', 'PPO update')):
        S.wrap(o, f, q)
    t0 = time.perf_counter()
    collect(), L.update()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    S.off()
    res['sections'] = dict(total_s=round(dt, 2), share={k: round(100 * v / dt, 1) for k, v in sorted(S.t.items(), key=lambda x: -x[1])})
    if a.eval:
        e = F.GlobalEnv(c, F.DEV, back, record=True)
        steps, active = [0], []
        f = e.step_plan

        def g(p):
            steps[0] += 1
            return f(p)
        e.step_plan = g
        L.actor.eval()
        with Load() as l:
            t0 = time.perf_counter()
            K = F.evaluate(e, L.actor, 'D4')
            t1 = time.perf_counter()
            F.summary(K)
            t2 = time.perf_counter()
        k = (K['time'].sort().values / .1)
        res['evaluation'] = dict(s=round(t1 - t0, 1), summary_s=round(t2 - t1, 2), steps=steps[0], step_ms=round(1000 * (t1 - t0) / steps[0]), steps_by_which_half_99_all_are_over=[round(float(k[int(q * (len(k) - 1))])) for q in (.5, .99, 1)], **l.row)
    print('PERF', json.dumps(res), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    open(OUT, 'a').write(json.dumps(res) + '\n')
    FE.leave()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('measure', 'show'))
    p.add_argument('--envs', type=int, default=2048)
    p.add_argument('--rollouts', type=int, default=2)
    p.add_argument('--minibatches', type=int)
    p.add_argument('--eval', action='store_true')
    p.add_argument('--name', default='before')
    a = p.parse_args()
    if a.what == 'measure':
        measure(a)
    for x in open(OUT):
        x = json.loads(x)
        print(x['name'], x['envs'], 'start', x['start_up_s'], x['free'], x['sections'], x.get('evaluation'))
