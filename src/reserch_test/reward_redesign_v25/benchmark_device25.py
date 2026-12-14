"""Read-only v25 device benchmark. Run from a separate, idle kernel."""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
import statistics
import subprocess
import threading
import time
import traceback
from unittest.mock import patch
import warnings

import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.logger import configure
from runner25 import HERE, ROOT, SPEC, load, env_for, augmented, setup, StablePPO, Capture23, read, write
from telemetry25 import instrument
import algorithm23

def warning_probe():
    original=OnPolicyAlgorithm._maybe_recommend_cpu
    rows=[]
    _,cfg,region,sensors,_=load()
    def probe(model,*args,**kwargs):
        # Execute the installed warning predicate with a simulated CUDA device
        # only inside the check. The models and all computation remain on CPU.
        device=model.device
        model.device=torch.device('cuda:0')
        try:
            with warnings.catch_warnings(record=True) as observed:
                warnings.simplefilter('always')
                original(model,*args,**kwargs)
            rows.append(dict(model=f'{type(model).__module__}.{type(model).__name__}',
                policy=model.policy_class.__name__,messages=[str(w.message) for w in observed],
                path=[f'{f.filename}:{f.lineno} {f.name}' for f in traceback.extract_stack()[:-1]
                      if f.filename.endswith(('runner25.py','runner23.py','experiment.py','training.py','on_policy_algorithm.py'))]))
        finally:
            model.device=device
    with patch.object(OnPolicyAlgorithm,'_maybe_recommend_cpu',probe):
        _,env=setup('V25-C',cfg,region,sensors,2,'cpu',42,64)
        env.close()
    return rows

def archived():
    output={}
    for folder in sorted((ROOT/'gpu').glob('V25-*')):
        path=folder/'rollouts.jsonl'
        if not path.exists(): continue
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        p=rows[-1]['ppo']
        first=rows[0]['ppo'].get('runtime',{})
        runtimes=[r['ppo'].get('runtime',{}) for r in rows]
        output[folder.name]=dict(device=read(folder/'config.json')['device'],rollouts=len(rows),
            steps=rows[-1]['steps'],critic_heads=len(p['critic_after']['mse']),
            popart_updates=p['critic_fit']['popart_updates'],popart_scale=p['critic_fit']['scale'],
            mixing=rows[-1]['normalization'],pcgrad=p['surgery']['mode'],
            projected_batches=p['surgery']['batches_changed'],
            first_rollout={k:v for k,v in first.items() if k!='observations'},
            median={k:statistics.median(t[k] for t in runtimes if k in t)
                    for k in ('environment','actor_inference','ppo_update','wall_seconds','added_observation_seconds',
                              'peak_cuda_allocated_bytes','transitions_per_second') if any(k in t for t in runtimes)})
    return output

@contextmanager
def gpu_monitor(enabled):
    samples=[]
    stop=threading.Event()
    def poll():
        while not stop.is_set():
            try:
                result=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.used',
                    '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3,check=True)
                for line in result.stdout.splitlines():
                    idx,uuid,util,mem=(x.strip() for x in line.split(','))
                    samples.append(dict(t=time.monotonic(),index=int(idx),uuid=uuid,
                         utilization_pct=int(util) if util.isdigit() else None,
                         total_device_memory_used_mib=int(mem) if mem.isdigit() else None))
            except (OSError,subprocess.SubprocessError,ValueError):
                pass
            stop.wait(1)
    worker=threading.Thread(target=poll,daemon=True) if enabled else None
    if worker: worker.start()
    try: yield samples
    finally:
        stop.set()
        if worker: worker.join()

@contextmanager
def stages(device):
    sync=lambda: torch.cuda.synchronize(device) if device.type=='cuda' else None
    times=dict(critic_update_seconds=0.,h2d_seconds=0.,d2h_seconds=0.,h2d_calls=0,d2h_calls=0)
    fitter=algorithm23.fit_critic
    def critic(*args,**kwargs):
        sync()
        t=time.perf_counter()
        try: return fitter(*args,**kwargs)
        finally:
            sync()
            times['critic_update_seconds']+=time.perf_counter()-t
    def transfer(original,method):
        def measured(value,*a,**kw):
            source=value.device.type if torch.is_tensor(value) else 'cpu'
            requested=kw.get('device')
            if method=='to' and requested is None and a:
                requested=a[0].device if torch.is_tensor(a[0]) else a[0]
            if method=='cpu': requested='cpu'
            target=('cuda' if isinstance(requested,int) else torch.device(requested).type
                    if isinstance(requested,(str,torch.device)) else source)
            if source==target or {source,target}!={'cpu','cuda'}:
                return original(value,*a,**kw)
            key='h2d' if target=='cuda' else 'd2h'
            sync()
            t=time.perf_counter()
            out=original(value,*a,**kw)
            sync()
            times[key+'_seconds']+=time.perf_counter()-t
            times[key+'_calls']+=1
            return out
        return measured
    with ExitStack() as scope:
        scope.enter_context(patch.object(algorithm23,'fit_critic',critic))
        if device.type=='cuda':
            for owner,name in ((torch,'as_tensor'),(torch.Tensor,'cpu'),(torch.Tensor,'to')):
                scope.enter_context(patch.object(owner,name,transfer(getattr(owner,name),name)))
        yield times

def benchmark(folder,device_name,steps):
    device=torch.device(device_name)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    settings=read(folder/'config.json')
    condition=settings['condition']
    _,cfg,r,s,_=load()
    env=augmented(env_for('V22-D',cfg,r,s,settings['n'],str(device),True,SPEC),condition)
    from single_pickplace.training import rng_snapshot,rng_restore
    state=rng_snapshot()
    try:
        # Override only the diagnostic rollout length before the buffer is built.
        model=StablePPO.load(folder/'checkpoint_0.zip',env=env,device=device,n_steps=steps)
        snapshot=torch.load(folder/'checkpoint_0.rng',map_location='cpu',weights_only=False)
        rng_restore(snapshot if device.type=='cuda' else (*snapshot[:3],None))
        env.seed(settings['seed'])
        with np.load(folder/'rollouts/000004096.npz') as data:
            fixed_obs=data['observations'][0].copy()
            fixed_action=data['actions'][0].copy()
        with torch.no_grad():
            x=model.policy.obs_to_tensor(fixed_obs)[0]
            action=torch.as_tensor(fixed_action,device=device)
            distribution=model.policy.get_distribution(x).distribution
            fixed=dict(mean=distribution.mean.cpu().tolist(),std=distribution.stddev.cpu().tolist(),
                       log_prob=model.policy.evaluate_actions(x,action)[1].cpu().tolist(),
                       values=model.policy.component_values(x).cpu().tolist())
        # Measure normal v25 learn, including environment, callbacks and updates.
        callback=Capture23()
        with gpu_monitor(device.type=='cuda') as samples:
            # Primary throughput with existing v25 instrumentation. Extra
            # synchronized boundary probes are a separate replay of the work.
            with instrument(model,env) as runtime:
                model.learn(steps*settings['n'],reset_num_timesteps=False,callback=callback)
        del model
        # Attribute costs using the same checkpoint, seed and work schedule.
        model=StablePPO.load(folder/'checkpoint_0.zip',env=env,device=device,n_steps=steps)
        rng_restore(snapshot if device.type=='cuda' else (*snapshot[:3],None))
        env.seed(settings['seed'])
        with stages(device) as timings, instrument(model,env) as breakdown:
            model.learn(steps*settings['n'],reset_num_timesteps=False,callback=Capture23())
        timings['actor_update_and_ppo_overhead_seconds']=breakdown['ppo_update']-timings['critic_update_seconds']
        return dict(device=str(device),condition=condition,lanes=settings['n'],steps=steps,seed=settings['seed'],
            threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
            wall_seconds=runtime['wall_seconds'],transitions_per_second=steps*settings['n']/runtime['wall_seconds'],
            collection_seconds=runtime['wall_seconds']-runtime['ppo_update'],
            phases={k:runtime[k] for k in ('environment','added_observation_seconds','actor_inference','ppo_update',
                           'peak_cuda_allocated_bytes')},attribution=timings,gpu_samples=samples,
            peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None,
            fixed_input=fixed)
    finally:
        env.close()
        rng_restore(state)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition',default='V25-C',choices=('V25-A','V25-B','V25-C','V25-D'))
    parser.add_argument('--steps',type=int,default=8)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--cuda',default='cuda:0')
    parser.add_argument('--output',default='device_benchmark.json')
    args=parser.parse_args()
    if not 1<=args.steps<=64 or args.threads<1: parser.error('steps 1–64 and positive threads required')
    torch.set_num_threads(args.threads)
    folder=ROOT/'gpu'/args.condition
    checkpoint=folder/'checkpoint_0.zip'
    with checkpoint.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    report=dict(sb3=sb3.__version__,torch=torch.__version__,cuda_build=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),cpu_affinity=sorted(os.sched_getaffinity(0)),
        checkpoint=str(checkpoint),checkpoint_sha256=digest,warning_probe=warning_probe(),
        archived_gpu=archived(),runs={})
    report['runs']['cpu']=benchmark(folder,'cpu',args.steps)
    with np.load(folder/'rollouts/000004096.npz') as original:
        cpu=report['runs']['cpu']['fixed_input']
        report['cpu_vs_archived_gpu_first_step_max_abs']={
            key:float(np.max(np.abs(np.asarray(cpu[key])-original[field][0])))
            for key,field in [('mean','actor_mean'),('std','actor_std'),('values','head_values'),('log_prob','log_probs')]}
    if torch.cuda.is_available():
        gpu=report['runs']['cuda']=benchmark(folder,args.cuda,args.steps)
        report['fixed_input_cpu_cuda_max_abs']={key:float(np.max(np.abs(np.asarray(v)-np.asarray(gpu['fixed_input'][key]))))
                                                for key,v in report['runs']['cpu']['fixed_input'].items()}
        report['paired_speed_ratio_cuda_over_cpu']=gpu['transitions_per_second']/report['runs']['cpu']['transitions_per_second']
    else:
        report['cuda_status']='Unavailable in this kernel; archived GPU timings are not a matched experiment.'
    write(ROOT/'results'/args.output,report)
    print({k:v['transitions_per_second'] for k,v in report['runs'].items()})

if __name__=='__main__':
    main()
