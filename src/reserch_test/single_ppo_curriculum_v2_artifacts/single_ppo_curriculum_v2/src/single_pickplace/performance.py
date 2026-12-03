"""Bounded runtime profiling, including actual CUDA synchronization operations."""
import time,resource
from pathlib import Path
import numpy as np
import torch
from .env import MixedTaskEnv,Phase
from .state import dump

def profile_steps(config,directory,device='cpu'):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    activities=[torch.profiler.ProfilerActivity.CPU]
    if str(device).startswith('cuda'):activities.append(torch.profiler.ProfilerActivity.CUDA)
    env=MixedTaskEnv(config,64,device,Phase('profile',(1.,0.,0.)),(),seed=81)
    try:
        if str(device).startswith('cuda'):torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        with torch.profiler.profile(activities=activities,profile_memory=True,record_shapes=True) as profiler:
            for _ in range(4):env.step(np.c_[np.full(64,-1.),np.zeros((64,4))])
        if str(device).startswith('cuda'):torch.cuda.synchronize()
        wall=time.perf_counter()-started
        profiler.export_chrome_trace(str(directory/'trace.json'))
        events=profiler.key_averages()
        sync=[{'name':x.key,'self_cpu_time_us':x.self_cpu_time_total,'count':x.count} for x in events if 'synchroniz' in x.key.lower() or 'memcpy' in x.key.lower() or '_to_copy' in x.key.lower()]
        result={'device':str(device),'robots':64,'steps':4,'profiled_wall_seconds':wall,'profiled_transitions_per_second':256/wall,
          'cpu_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None,
          'transfer_and_sync_events':sync,'profile':env.profile,
          'note':'profiling includes instrumentation overhead; no speedup claim from this run'}
        dump(directory/'profile.json',result);return result
    finally:env.close()


def benchmark_suite(config,directory,device='cpu',runtime_package='single_pickplace',reference_samples=()):
    """128 actual PPO transitions + two-seed eval + three held resets; bounded."""
    import importlib
    from dataclasses import replace,asdict
    from stable_baselines3.common.callbacks import BaseCallback
    env_module=importlib.import_module(runtime_package+'.env')
    training=importlib.import_module(runtime_package+'.training')
    states=importlib.import_module(runtime_package+'.state')
    config_class=importlib.import_module(runtime_package+'.rl.planar_grasp.config').TwistConfig
    scalar=importlib.import_module(runtime_package+'.rl.planar_grasp.env').PlanarGraspEnv
    base=config_class(**asdict(config));small=replace(base,duration=.2,n_epochs=1,batch_size=64)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    is_cuda=str(device).startswith('cuda')
    def sync():
        if is_cuda:torch.cuda.synchronize()
    def measure(fn):
        sync();start=time.perf_counter();value=fn();sync();return value,time.perf_counter()-start
    class Clock(BaseCallback):
        def _on_step(self):return True
        def _on_rollout_start(self):sync();self.started=time.perf_counter()
        def _on_rollout_end(self):sync();self.collection=time.perf_counter()-self.started
    if is_cuda:torch.cuda.reset_peak_memory_stats()
    env=env_module.MixedTaskEnv(small,64,device,env_module.Phase('bench',(1.,0.,0.),pickup_only=True),(),seed=81)
    try:
        model=training.make_model(env,small,81,device,rollout_steps=2);clock=Clock();updates=[];original=model.train
        def timed_update():
            _,seconds=measure(original);updates.append(seconds)
        model.train=timed_update;_,learning=measure(lambda:model.learn(128,callback=clock))
        _,evaluation=measure(lambda:training.evaluate(model,small,(),[80000,80001],device,components=False,pickup_probe=True,include_original_start=False))
        result={'runtime_package':runtime_package,'device':str(device),'seed':81,'robots':64,'transitions':128,
          'rollout_collection_seconds':clock.collection,'steps_per_second':128/clock.collection,
          'ppo_update_seconds':updates[0],'learn_seconds':learning,'independent_evaluation_2_seeds_seconds':evaluation,
          'cpu_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if is_cuda else None,'held_resets':[]}
        if reference_samples:
            state=states.reference_state(reference_samples[0],base);validator=scalar(base)
            try:
                for seed,distance in ((81,.3),(82,.7),(83,1.5)):
                    kwargs={'validator':validator} if runtime_package=='single_pickplace' else {}
                    _,seconds=measure(lambda:states.relocate(state,base,distance,np.random.default_rng(seed),**kwargs))
                    result['held_resets'].append({'distance':distance,'seconds':seconds})
            finally:validator.close()
        result['note']='Short test settings, not a learning-success measurement; first CUDA compile can dominate; compare warm and cold separately'
        dump(directory/'benchmark.json',result);return result
    finally:env.close()
