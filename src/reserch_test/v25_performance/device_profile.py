"""Opt-in matched benchmarks built on the existing v25 device harness."""
from collections import defaultdict
from pathlib import Path
import statistics
import time
import numpy as np
import torch
from profile_environment import V25,OUT,environment,json_out,csv_out,actions,base
from benchmark_device25 import benchmark

SOURCE=V25/'runs/gpu/V25-C'

def fixed_policy(device,iterations=30):
    """Preloaded fixed 64 observations/actions, excluding transfer and setup."""
    d=torch.device(device)
    model=base.StablePPO.load(SOURCE/'checkpoint_0.zip',device=d)
    with np.load(SOURCE/'rollouts/000004096.npz') as f:
        obs=model.policy.obs_to_tensor(f['observations'][0])[0]
        action=torch.as_tensor(f['actions'][0],device=d)
    sync=lambda: torch.cuda.synchronize(d) if d.type=='cuda' else None
    with torch.inference_mode():
        for _ in range(5): model.policy.evaluate_actions(obs,action)
        sync()
        start=time.perf_counter()
        for _ in range(iterations):
            values,logp,_=model.policy.evaluate_actions(obs,action)
        sync()
        elapsed=time.perf_counter()-start
    return dict(ms_per_64=elapsed*1000/iterations,values=values.cpu().tolist(),log_prob=logp.cpu().tolist())

def matched_devices(repeats=3,threads=1,cuda='cuda:0'):
    # Caller runs this only when the device and CPU are idle.
    if not torch.cuda.is_available():
        return archival_reference()
    torch.set_num_threads(threads)
    devices=['cpu',cuda]
    grouped=defaultdict(list)
    for trial in range(repeats):
        for d in devices if trial%2==0 else devices[::-1]:
            grouped[d].append(benchmark(SOURCE,d,64))
    fixed={d:fixed_policy(d) for d in devices}
    rows=[]
    for d,runs in grouped.items():
        rows.append(dict(mode='matched',device=d,n=64,steps=64,threads=threads,repeats=len(runs),
            median_transitions_s=statistics.median(r['transitions_per_second'] for r in runs),
            fixed_policy_ms_per_64=fixed[d]['ms_per_64']))
    comparison=dict(status='paired' if len(devices)==2 else 'CUDA unavailable',rows=rows,
                    runs=dict(grouped),fixed=fixed)
    if len(devices)==2:
        comparison['fixed_max_abs_diff']={k:float(np.max(abs(np.asarray(fixed['cpu'][k])-np.asarray(fixed[cuda][k]))))
                                          for k in ('values','log_prob')}
    json_out('paired_device.json',comparison)
    csv_out('device_comparison.csv',rows)
    return comparison

def update_candidates(steps=8,repeats=3):
    """Compare only the two leading environment configurations, with PPO."""
    import json
    from telemetry25 import instrument
    ranking=json.loads((OUT/'parallel_scaling_details.json').read_text())['rows']
    if not ranking: raise RuntimeError('Run the environment scaling first')
    rows=[]
    for group in sorted(ranking,key=lambda r:r['transitions_s'],reverse=True)[:2]:
        n,t=group['lanes'],group['torch_threads']
        torch.set_num_threads(t)
        samples=[]
        for _ in range(repeats):
            env=environment(n)
            try:
                model=base.StablePPO.load(SOURCE/'checkpoint_0.zip',env=env,device='cpu',n_steps=steps)
                env.seed(42)
                with instrument(model,env) as cost:
                    model.learn(n*steps,reset_num_timesteps=False,callback=base.Capture23())
                samples.append(cost['wall_seconds'])
            finally: env.close()
        seconds=statistics.median(samples)
        rows.append(dict(lanes=n,torch_threads=t,steps=steps,repeats=repeats,seconds=seconds,
                         transitions_s=n*steps/seconds,notes='Diagnostic only. Rollout size differs between candidates.'))
    csv_out('ppo_candidate_comparison.csv',rows)
    return rows

def archival_reference():
    historical=base.read(V25/'runs/results/device_benchmark.json')
    cpu=historical['runs']['cpu']
    gpu=historical['archived_gpu']['V25-C']['first_rollout']
    rows=[dict(mode='historical unmatched',device='cpu',n=64,steps=8,threads=cpu['threads'],
               repeats=1,median_transitions_s=cpu['transitions_per_second'],fixed_policy_ms_per_64=None),
          dict(mode='historical unmatched',device='cuda',n=64,steps=64,threads=None,
               repeats=1,median_transitions_s=gpu['transitions_per_second'],fixed_policy_ms_per_64=None),
          dict(mode='current matched',device='cuda',n=64,steps=64,threads=None,repeats=0,
               median_transitions_s=None,fixed_policy_ms_per_64=None)]
    csv_out('device_comparison.csv',rows)
    result=dict(status='paired benchmark not run',cuda_available=torch.cuda.is_available(),rows=rows)
    json_out('device_reference.json',result)
    return result
