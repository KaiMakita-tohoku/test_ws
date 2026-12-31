"""How many lanes at once? python -m ee_grasp_field.explore.speed N ..  -> cache/explore/speed/speed.json: trials per second and memory for two Sobol batches of each number of lanes"""
import json
import subprocess
import sys
import time

import torch

from .. import HERE
from .run import Plan, folder
from .space import load

if __name__ == '__main__':
    run = folder('speed')
    run.mkdir(parents=True, exist_ok=True)
    f = run / 'speed.json'
    out = json.load(open(f)) if f.exists() else {}
    for n in map(int, sys.argv[1:]):
        c = load(HERE / 'explore/default.json') | dict(lanes=n, batches_per_shard=2)
        json.dump(c, open(run / 'config.json', 'w'))
        name = Plan(run, c).sobol(1, 0, 'sobol')
        t = time.time()
        with open(run / f'worker_{name}.log', 'w') as g:
            r = subprocess.run([sys.executable, '-W', 'ignore', '-m', 'ee_grasp_field.explore.worker', str(run), name], stdout=g, stderr=subprocess.STDOUT, cwd=HERE.parent).returncode
        b = [torch.load(p, weights_only=False) for p in sorted((run / f'data/{name}').glob('*.pt'))]
        out[str(n)] = dict(exit=r, batches=len(b), start_s=round(time.time() - t - sum(x['seconds'] for x in b)), batch_s=[round(x['seconds'], 1) for x in b], trials_per_s=round(n * len(b) / sum(x['seconds'] for x in b)) if b else None, memory_gb_all_programs=round(max(x['memory_gb'] for x in b), 1) if b else None)
        json.dump(out, open(f, 'w'), indent=1)
        print(n, out[str(n)], flush=True)
