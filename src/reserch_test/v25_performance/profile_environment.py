"""Read-only v25 performance investigation; call from an idle separate kernel."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch
import cProfile
import csv
import hashlib
import json
import os
import pstats
import statistics
import sys
import time

HERE=Path(__file__).resolve().parent
V25=HERE.parent/'reward_redesign_v25'
OUT=HERE/'results'
sys.path.insert(0,str(V25))
import numpy as np
import psutil
import torch
import runner25 as base
import risk25

SEED=42
SOURCE_FILES=('runner25.py','risk25.py','telemetry25.py','benchmark_device25.py',
              'planar_grasp_single_ppo_reward_redesign_v25.ipynb','runs/configs/selected_observation.json')

def fingerprints():
    return {name:hashlib.sha256((V25/name).read_bytes()).hexdigest() for name in SOURCE_FILES}

def json_out(name,payload):
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/name).write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def csv_out(name,rows):
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)

def environment(n,device='cpu'):
    _,cfg,region,sensors,_=base.load()
    env=base.augmented(base.env_for('V22-D',cfg,region,sensors,n,device,True,base.SPEC),'V25-C')
    env.seed(SEED)
    env.reset()
    return env

def actions(n,count):
    # Repeat the recorded input lanes for n>64, while retaining independent
    # reset seeds. This uses no checkpoint weights and performs no learning.
    source=V25/'runs/gpu/V25-C/rollouts/000004096.npz'
    with np.load(source) as f:
        raw=f['actions']
        return np.clip(raw[np.arange(count)%len(raw)][:,np.arange(n)%raw.shape[1]],-1,1)

def quota():
    root=Path('/sys/fs/cgroup')
    proc=Path('/proc/self/cgroup').read_text().splitlines()
    matches=[line.split(':',2)[-1] for line in proc if line.startswith('0::')]
    values={}
    for relative in matches:
        path=root/relative.lstrip('/')
        for p in (path,*path.parents):
            if p!=root and root not in p.parents: continue
            f=p/'cpu.max'
            if f.exists(): values[str(f)]=f.read_text().strip()
    return dict(cgroup=proc,cpu_max=values or None)

def resources():
    proc=psutil.Process()
    output=dict(logical=psutil.cpu_count(),physical=psutil.cpu_count(logical=False),
        affinity=proc.cpu_affinity(),quota=quota(),threads_current=proc.num_threads(),
        torch_intra=torch.get_num_threads(),torch_inter=torch.get_num_interop_threads(),
        env_threads={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')},
        memory_rss_bytes=proc.memory_info().rss,cuda=torch.cuda.is_available())
    try:
        from threadpoolctl import threadpool_info
        output['loaded_native_pools']=threadpool_info()
    except ImportError: output['loaded_native_pools']=None
    return output

@dataclass
class Frame:
    start: float
    children: float=0.

class Timer:
    def __init__(self,sync=lambda: None):
        self.sync=sync
        self.stack=[]
        self.values=defaultdict(list)
    def wrap(self,name,real):
        def timed(*args,**kwargs):
            self.sync()
            f=Frame(time.perf_counter())
            self.stack.append(f)
            try: return real(*args,**kwargs)
            finally:
                self.sync()
                elapsed=time.perf_counter()-f.start
                self.stack.pop()
                self.values[name].append((elapsed,max(0.,elapsed-f.children)))
                if self.stack: self.stack[-1].children+=elapsed
        return timed
    def rows(self,mode):
        out=[]
        for name,samples in self.values.items():
            inc,exc=np.asarray(samples).T
            row=dict(mode=mode,stage=name,calls=len(samples))
            for key,v in [('inclusive',inc),('exclusive',exc)]:
                row.update({f'{key}_s':float(v.sum()),f'{key}_mean_ms':float(v.mean()*1000),
                    f'{key}_median_ms':float(np.median(v)*1000),f'{key}_p95_ms':float(np.quantile(v,.95)*1000)})
            out.append(row)
        return sorted(out,key=lambda r:r['exclusive_s'],reverse=True)

@contextmanager
def instrumentation(env,timer,detail=False):
    import single_pickplace.transport as transport
    from single_pickplace.rl.planar_grasp import twist_arm
    with ExitStack() as stack:
        def add(obj,name,label):
            if hasattr(obj,name):
                stack.enter_context(patch.object(obj,name,timer.wrap(label,getattr(obj,name))))
        for attr,name in [('step','step_total'),('step_wait','step_wait'),('step_async','action_queue_tensor_conversion'),
            ('_update_arm','arm_update'),('_update_drive','drive_update'),('_sense','sensor_update'),
            ('_audit_grasp','finger_collision_and_grasp_audit'),('_update_grasp_state','grasp_state_update'),
            ('_compute_rewards','reward'),('_build_infos','build_info_and_log_payload'),
            ('_reset_indices','reset'),('observation','observation'),('_decode_actions','decode_actions')]:
            add(env,attr,name)
        for attr,name in [('collision','vehicle_collision'),('fk','batched_arm_fk'),('predict','drive_pose_prediction')]:
            add(env.geometry,attr,name)
        for attr,name in [('lidar','lidar'),('camera','wrist_camera'),('ir_break','ir_sensor'),
                          ('dual_estimate','holding_estimator')]:
            add(transport,attr,name)
        add(risk25,'prediction','dynamic_risk')
        add(risk25,'static','static_clearance')
        if detail:
            arm=type(env.references[0].arm)
            for attr,name in [('replan','c2_replan'),('prepare_replan','c2_project_target'),('certify','c2_verify'),
                              ('advance','c2_advance'),('full','joint_kinematic_expansion'),('fk','arm_scalar_fk')]:
                add(arm,attr,name)
            if env.arm_certifier is not None:
                add(env.arm_certifier,'replan_many','c2_batched_replan')
            for attr,name in [('at','c2_polynomial_eval'),('bounds','c2_interval_bounds')]:
                for cls in vars(twist_arm).values():
                    if isinstance(cls,type) and cls.__module__==twist_arm.__name__ and attr in vars(cls):
                        add(cls,attr,name)
        yield

def measure(env,series):
    proc=psutil.Process()
    before=proc.num_ctx_switches()
    cpu0=proc.cpu_times()
    cores0=psutil.cpu_times(percpu=True)
    wall=time.perf_counter()
    for action in series: env.step(action)
    elapsed=time.perf_counter()-wall
    cpu1=proc.cpu_times()
    after=proc.num_ctx_switches()
    cores1=psutil.cpu_times(percpu=True)
    core_percent=[]
    for a,b in zip(cores0,cores1):
        total=sum(b)-sum(a)
        idle=(b.idle-a.idle)+(getattr(b,'iowait',0)-getattr(a,'iowait',0))
        core_percent.append(100*(total-idle)/total if total else None)
    return dict(seconds=elapsed,process_cpu_seconds=cpu1.user+cpu1.system-cpu0.user-cpu0.system,
        per_core_system_busy_pct=core_percent,rss_bytes=proc.memory_info().rss,
        peak_note='RSS sampled at end of run',threads=proc.num_threads(),
        voluntary_switches=after.voluntary-before.voluntary,involuntary_switches=after.involuntary-before.involuntary)

def profile(n=64,steps=8,threads=1,device="cpu"):
    torch.set_num_threads(threads)
    d=torch.device(device)
    if d.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable for environment profiling')
    sync=lambda: torch.cuda.synchronize(d) if d.type=='cuda' else None
    before=fingerprints()
    series=actions(n,steps+1)
    all_rows=[]
    timing={}
    modes=('unprofiled','coarse','detail','cProfile') if d.type=='cpu' else ('unprofiled','coarse','detail')
    for mode in modes:
        env=environment(n,str(d))
        try:
            env.step(series[0])
            timer=Timer(sync)
            if mode=='cProfile':
                profiler=cProfile.Profile()
                profiler.enable()
                try: timing[mode]=measure(env,series[1:])
                finally: profiler.disable()
                OUT.mkdir(exist_ok=True,parents=True)
                profiler.dump_stats(OUT/'environment.pstats')
                stats=pstats.Stats(profiler).sort_stats('cumulative')
                crows=[dict(file=f,line=line,function=name,total_calls=v[1],primitive_calls=v[0],
                           exclusive_s=v[2],inclusive_s=v[3]) for (f,line,name),v in stats.stats.items()]
                csv_out('environment_cprofile.csv',sorted(crows,key=lambda x:x['inclusive_s'],reverse=True))
            elif mode=='unprofiled':
                timing[mode]=measure(env,series[1:])
            else:
                with instrumentation(env,timer,detail=mode=='detail'):
                    timing[mode]=measure(env,series[1:])
                all_rows.extend(timer.rows(mode))
        finally: env.close()
    suffix='' if d.type=='cpu' else '_cuda'
    csv_out(f'environment_profile{suffix}.csv',all_rows)
    result=dict(device=str(d),lanes=n,steps=steps,warmup=1,seed=SEED,timing=timing,hardware=resources(),issues=[
         'No child process or IPC in this VecEnv; step_async queues a tensor for step_wait.',
         'Exclusive times subtract measured nested spans. Untimed work remains assigned to the nearest timed parent.',
         'CUDA timed spans synchronize at boundaries and can perturb execution. CPU cProfile is independent.'],
         top=[r for r in all_rows if r['mode']=='detail'][:8],code_unchanged=before==fingerprints(),code_sha256=before)
    json_out(f'profile{suffix}.json',result)
    return result

def scaling(lanes=(1,4,8,16,32,64,128),threads=(1,2,4,8),repeats=3,steps=8):
    old=torch.get_num_threads()
    rows=[]
    try:
        for n in lanes:
            series=actions(n,steps+1)
            for t in sorted(set(threads)):
                torch.set_num_threads(t)
                samples=[]
                for _ in range(repeats):
                    env=environment(n)
                    try:
                        env.step(series[0])
                        samples.append(measure(env,series[1:]))
                    finally: env.close()
                elapsed=statistics.median(x['seconds'] for x in samples)
                row=dict(lanes=n,torch_threads=t,repeats=repeats,steps=steps,warmup=1,median_seconds=elapsed,
                         transitions_s=n*steps/elapsed,
                         process_cpu_core_equivalents_median=statistics.median(a['process_cpu_seconds']/a['seconds'] for a in samples),
                         actual_threads_max=max(a['threads'] for a in samples),
                         rss_mib_max=max(a['rss_bytes'] for a in samples)/2**20,
                         context_switches_median=statistics.median(a['voluntary_switches']+a['involuntary_switches'] for a in samples))
                rows.append(row)
                print(row,flush=True)
        csv_out('parallel_scaling.csv',rows)
        json_out('parallel_scaling_details.json',dict(rows=rows,hardware=resources(),
            scope='Environment only. Changing batch size changes PPO sample count; these are not learning comparisons.'))
        return rows
    finally: torch.set_num_threads(old)


def check_profile_equivalence(n=4,steps=4):
    tolerance=1e-7
    outputs=[]
    for instrumented in (False,True):
        env=environment(n)
        pick=[]
        try:
            with ExitStack() as stack:
                if instrumented: stack.enter_context(instrumentation(env,Timer(),detail=True))
                for action in actions(n,steps):
                    obs,reward,done,info=env.step(action)
                    pick.append(dict(observation=obs.copy(),reward=reward.copy(),done=done.copy(),
                        pose=env.pose.cpu().numpy().copy(),joint_angles=env.q.cpu().numpy().copy(),
                        joint_velocities=env.qd.cpu().numpy().copy(),joint_acceleration=env.qdd.cpu().numpy().copy(),
                        ee_pose=np.asarray([x['ee_xyz']+[x['ee_yaw_rad']] for x in info]),
                        lidar=env.rays.cpu().numpy().copy(),ir=np.asarray([x['ir_break_detected'] for x in info]),
                        collision=np.array([x['collision_parts'] for x in info],dtype=object).tolist(),
                        held=np.asarray([x['sensor_grasp'] for x in info]),reason=[x['reason'] for x in info],
                        time=np.asarray([x['duration_s'] for x in info])))
        finally: env.close()
        outputs.append(pick)
    result={}
    for name in outputs[0][0]:
        largest=0.
        mismatches=0
        for a,b in zip(*outputs):
            x,y=a[name],b[name]
            if isinstance(x,np.ndarray) and x.dtype.kind in 'fiu':
                delta=np.abs(x-y)
                largest=max(largest,float(delta.max()))
                mismatches+=int((delta>tolerance).sum())
            else:
                mismatches+=int(not np.array_equal(x,y))
        result[name]=dict(max_abs_error=largest,mismatches=mismatches)
    report=dict(status='passed' if not any(v['mismatches'] for v in result.values()) else 'failed',
        seed=SEED,lanes=n,steps=steps,atol=tolerance,comparison='instrumentation transparency; no optimized implementation',
        measures=result,termination_events=sum(int(a['done'].sum()) for a in outputs[0]))
    json_out('numerical_equivalence.json',report)
    return report

if __name__=='__main__':
    torch.set_num_threads(1)
    print(profile(n=64,steps=2)['timing'],flush=True)
    print(check_profile_equivalence(),flush=True)
    scaling(lanes=(1,4,16),threads=(1,2),repeats=3,steps=2)
