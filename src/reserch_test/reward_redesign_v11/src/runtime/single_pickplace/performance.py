"""Bounded runtime profiling, including actual CUDA synchronization operations."""
import time,resource,json
from pathlib import Path
import numpy as np
import torch
from .env import MixedTaskEnv,Phase
from .state import dump
from .experiment_logs import recorded,save_json,memory_snapshot,runtime_info,scope,emit

@recorded('profile')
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
        trace_data=json.loads((directory/'trace.json').read_text());transfer_activity={}
        for event in trace_data.get('traceEvents',[]):
            if 'memcpy' in str(event.get('cat','')).lower():
                name=event.get('name','unknown');transfer_activity[name]=transfer_activity.get(name,0.)+event.get('dur',0.)/1e6
        trace_versions={key:trace_data.get(key) for key in ('cuda_driver_version','cuda_runtime_version','cupti_version')}
        del trace_data
        events=profiler.key_averages()
        sync=[{'name':x.key,'self_cpu_time_us':x.self_cpu_time_total,'count':x.count} for x in events if 'synchroniz' in x.key.lower() or 'memcpy' in x.key.lower() or '_to_copy' in x.key.lower()]
        result={'device':str(device),'robots':64,'steps':4,'profiled_wall_seconds':wall,'profiled_transitions_per_second':256/wall,
          'cpu_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None,
          'transfer_and_sync_events':sync,'profile':env.profile,'memory':memory_snapshot(),
          'cpu_gpu_sync_host_seconds':sum(x['self_cpu_time_us'] for x in sync if 'synchroniz' in x['name'].lower())/1e6 if str(device).startswith('cuda') else None,
          'transfer_host_seconds':sum(x['self_cpu_time_us'] for x in sync if 'memcpy' in x['name'].lower())/1e6 if str(device).startswith('cuda') else None,
          'transfer_device_seconds_by_name':transfer_activity if str(device).startswith('cuda') else None,
          'cpu_gpu_transfer_device_seconds':sum(v for k,v in transfer_activity.items() if 'HtoD' in k or 'DtoH' in k) if str(device).startswith('cuda') else None,
          'trace_cuda_versions':trace_versions,
          'transfer_device_seconds':sum(transfer_activity.values()) if str(device).startswith('cuda') else None,
          'timing_semantics':'host sync wait and host memcpy call time are separate from device memcpy activity; aten::_to_copy also includes dtype conversions',
          'note':'profiling includes instrumentation overhead; no speedup claim from this run'}
        dump(directory/'profile.json',result);return result
    finally:env.close()


@recorded('benchmark')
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
        def _on_rollout_end(self):
            sync();self.collection=time.perf_counter()-self.started
            save_json(directory/'benchmark_progress.json',{'rollout_collection_seconds':self.collection,'transitions':self.num_timesteps,'memory':memory_snapshot()})
    if is_cuda:torch.cuda.reset_peak_memory_stats()
    env=env_module.MixedTaskEnv(small,64,device,env_module.Phase('bench',(1.,0.,0.),pickup_only=True),(),seed=81)
    try:
        model=training.make_model(env,small,81,device,rollout_steps=2);clock=Clock();updates=[];original=model.train
        def timed_update():
            _,seconds=measure(original);updates.append(seconds)
            save_json(directory/'benchmark_progress.json',{'rollout_collection_seconds':clock.collection,'ppo_update_seconds':seconds,'memory':memory_snapshot()})
        model.train=timed_update;_,learning=measure(lambda:model.learn(128,callback=clock))
        _,evaluation=measure(lambda:training.evaluate(model,small,(),[80000,80001],device,components=False,pickup_probe=True,include_original_start=False))
        result={'runtime_package':runtime_package,'device':str(device),'seed':81,'robots':64,'transitions':128,
          'rollout_collection_seconds':clock.collection,'steps_per_second':128/clock.collection,
          'ppo_update_seconds':updates[0],'learn_seconds':learning,'independent_evaluation_2_seeds_seconds':evaluation,
          'cpu_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if is_cuda else None,'held_resets':[],
          'effective_test_config':asdict(small),'runtime':runtime_info(),'memory':memory_snapshot(),
          'ppo_update_metrics':{k:float(v) for k,v in model.logger.name_to_value.items() if k.startswith('train/') and np.isscalar(v)}}
        dump(directory/'benchmark.json',result)
        if reference_samples:
            state=states.reference_state(reference_samples[0],base);validator=scalar(base)
            try:
                for seed,distance in ((81,.3),(82,.7),(83,1.5)):
                    kwargs={'validator':validator} if runtime_package=='single_pickplace' else {}
                    kind='B' if distance<=.7 else 'C'
                    with scope(requested_kind=kind,evaluation_seed=seed,phase='benchmark_reset'):
                        emit('reset_attempt',requested_kind=kind,attempt=1)
                        candidate,seconds=measure(lambda:states.relocate(state,base,distance,np.random.default_rng(seed),**kwargs))
                    remaining=base.duration-float(candidate['drive']['time'])
                    result['held_resets'].append({'distance':distance,'seconds':seconds,'initial_time_s':candidate['drive']['time'],'remaining_time_s':remaining,'kind':kind})
                    emit('initial_reset',requested_kind=kind,actual_kind=kind,phase='benchmark_reset',evaluation_seed=seed,template_id=state['seed'],remaining_time_s=remaining,fallback=False,source='benchmark',initial_state_hash=None)
                    dump(directory/'benchmark.json',result)
            finally:validator.close()
        result['note']='Short test settings, not a learning-success measurement; first CUDA compile can dominate; compare warm and cold separately'
        dump(directory/'benchmark.json',result);return result
    finally:env.close()
