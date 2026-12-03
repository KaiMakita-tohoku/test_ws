"""Small fixed-work benchmark, optionally loading the immutable v1 archive."""
import argparse,json,sys,time,resource,tracemalloc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
def run(baseline=False,device='cpu'):
    import torch,numpy as np
    torch.set_num_threads(1)
    if baseline:
        archive=json.loads((ROOT/'baseline/archive.json').read_text());namespace={}
        exec(archive['loader'],namespace)
        namespace['NotebookBundleLoader'](archive['sources'],archive['packages']).install()
    from single_pickplace.rl.planar_grasp.config import TwistConfig
    from single_pickplace.env import MixedTaskEnv,Phase
    from single_pickplace.training import make_model,evaluate
    from dataclasses import replace
    c=TwistConfig(**json.loads((ROOT/'configs/default_config.json').read_text()))
    c=replace(c,duration=.2,n_epochs=1,batch_size=64)
    def measure(fn):
        if device.startswith('cuda'):torch.cuda.synchronize()
        t=time.perf_counter();v=fn()
        if device.startswith('cuda'):torch.cuda.synchronize()
        return v,time.perf_counter()-t
    tracemalloc.start();env,setup=measure(lambda:MixedTaskEnv(c,64,device,Phase('bench',(1.,0.,0.),pickup_only=True),(),seed=81))
    try:
        model=make_model(env,c,81,device,rollout_steps=2)
        action=np.full((64,5),-1.,np.float32)
        def collect():
            for _ in range(4):env.step(action)
        _,collect_s=measure(collect)
        _,learn_s=measure(lambda:model.learn(128))
        _,update_s=measure(model.train)
        _,eval_s=measure(lambda:evaluate(model,c,(),[80000,80001],device,components=False,pickup_probe=True,include_original_start=False))
        result={'version':'v1' if baseline else 'v2','device':device,'seed':81,'robots':64,
          'setup_seconds':setup,'steps_per_second':256/collect_s,'collection_4_steps_seconds':collect_s,
          'one_rollout_collection_estimate_seconds':collect_s/2,'learn_128_seconds':learn_s,
          'ppo_update_seconds':update_s,'independent_evaluation_2_seeds_seconds':eval_s,
          'cpu_peak_tracemalloc_bytes':tracemalloc.get_traced_memory()[1],
          'process_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if device.startswith('cuda') else None,
          'profile':env.profile,'cpu_gpu_sync_seconds':None,'sync_measurement_note':'CPU has no CUDA sync; CUDA profiler cell required',
          'held_reset_seconds':None,'held_reset_note':'separate state generation test/benchmark; .2s benchmark horizon cannot admit held resets'}
        return result
    finally:env.close();tracemalloc.stop()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--baseline',action='store_true');p.add_argument('--device',default='cpu');p.add_argument('--output',required=True);a=p.parse_args()
    result=run(a.baseline,a.device);Path(a.output).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
