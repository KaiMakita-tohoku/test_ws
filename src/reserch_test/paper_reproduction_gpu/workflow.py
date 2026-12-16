"""Notebook entry point, CPU smoke tests, evaluations and opt-in training."""
import csv
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter
import zipfile

import numpy as np
import torch

from checks import kernels, ppo, trajectories, c2_profile
from environment import Environment
from learning import Config, Trainer
from robot_model.arm_torch import ArmKinematics


def synchronize(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def run(ctx):
    cfg = Config(**json.loads((ctx['root']/'config.json').read_text()))
    mode, seed = cfg.mode, ctx['SEED']
    backend, device = ctx['ENV_BACKEND'], ctx['DEVICE']
    if ctx['PHYSICS_DTYPE'] != 'float64':
        raise ValueError('Only float64 physics is validated')
    def create(n, backend, device):
        if backend not in ('reference','grouped_cpu','torch_cpu','hybrid'):
            raise ValueError(f'{backend} unavailable: full tensor simulator and certification parity are pending')
        if backend == 'torch_cpu' and device != 'cpu':
            raise ValueError('The torch_cpu partial backend requires DEVICE=cpu')
        if torch.device(device).type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; select CPU explicitly')
        vec = ctx['make_vec'](n,'grouped_cpu' if backend=='grouped_cpu' else 'serial',.1 if mode=='A' else 1.)
        kin = ArmKinematics().to(device) if backend in ('hybrid','torch_cpu') else None
        if kin is not None and mode=='C':
            vec.set_attr('preconverted', True)
        return Environment(vec,backend,device,mode=mode,kin=kin)

    report = {}
    if ctx['RUN_REGRESSION_TESTS']:
        ref = create(1,'reference','cpu')
        try:
            report['cpu_regression'] = dict(kernels=kernels(ctx,ArmKinematics()), ppo=ppo(ref,cfg))
        finally:
            ref.close()
    for flag, dev, be in [('RUN_CPU_SMOKE_TEST','cpu','torch_cpu'),('RUN_CUDA_SMOKE_TEST', device, backend)]:
        if ctx[flag]:
            if flag=='RUN_CUDA_SMOKE_TEST' and torch.device(dev).type!='cuda':
                raise ValueError('Set DEVICE to a CUDA device for CUDA smoke')
            env = create(2,be,dev)
            try:
                result = kernels(ctx,ArmKinematics().to(dev),dev)
                trainer = Trainer(env,replace(cfg,steps=4,batch=8,epochs=1),dev,seed)
                synchronize(dev)
                start = perf_counter()
                buffer, a, r, _ = trainer.collect()
                synchronize(dev)
                collected = perf_counter()
                trainer.update(buffer,a,r)
                synchronize(dev)
                assert torch.isfinite(a).all() and torch.isfinite(r).all()
                report[flag] = dict(transitions=trainer.steps,rollout_s=collected-start,
                                    update_s=perf_counter()-collected,kernels=result,
                                    ppo=ppo(env,cfg,dev))
            finally:
                env.close()

    if ctx['RUN_BENCHMARK']:
        report['trajectory'] = trajectories(ctx, create, mode)
        report['profile'] = c2_profile(ctx)
        report['benchmark'] = []
        for n in ctx.get('NUM_ENVS_LIST',[1,16,32,64,128,256,512,1024,2048]):
            for be,dev in dict.fromkeys((('reference','cpu'),('grouped_cpu','cpu'),(backend,device))):
                env = create(n,be,dev)
                try:
                    action = torch.from_numpy(np.random.default_rng(seed).uniform(
                        -.2,.2,size=(5,n,*env.action_space.shape)).astype(np.float32)).to(dev)
                    samples = []
                    for _ in range(3):
                        env.reset(seed)
                        env.step(action[0])
                        synchronize(dev)
                        start=perf_counter()
                        for a in action[1:]:
                            env.step(a)
                        synchronize(dev)
                        samples.append(4*n/(perf_counter()-start))
                    report['benchmark'].append(dict(backend=be,device=dev,lanes=n,
                      median=float(np.median(samples)),samples=samples,
                      allocated_bytes=torch.cuda.max_memory_allocated(dev) if torch.device(dev).type=='cuda' else None))
                finally:
                    env.close()
    out = None
    if ctx['RUN_TRAINING']:
        if torch.device(device).type == 'cuda' and not ctx['APPROVE_GPU_TRAINING']:
            raise PermissionError('GPU training requires APPROVE_GPU_TRAINING')
        env = create(ctx['NUM_ENVS'],backend,device)
        out = Path('paper_reproduction_gpu_runs')/f"{mode}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        out.mkdir(parents=True,exist_ok=False)
        try:
            trainer = Trainer(env,cfg,device,seed)
            report['training'] = dict(backend=backend,device=device,seed=seed,lanes=env.num_envs,
                                      config=vars(cfg),budget=ctx['TOTAL_STEPS'])
            with (out/'episodes.jsonl').open('w') as log, (out/'rollouts.jsonl').open('w') as timings:
                while trainer.steps < ctx['TOTAL_STEPS']:
                    synchronize(device)
                    started = perf_counter()
                    buffer, adv, ret, rows = trainer.collect()
                    synchronize(device)
                    collected = perf_counter()
                    trainer.update(buffer,adv,ret)
                    synchronize(device)
                    finished = perf_counter()
                    timings.write(json.dumps(dict(steps=trainer.steps,collect_s=collected-started,
                        update_s=finished-collected,transitions_per_second=(env.num_envs*cfg.steps)/(finished-started)))+'\n')
                    timings.flush()
                    for row in rows:
                        log.write(json.dumps(row)+'\n')
                    log.flush()
                    if trainer.rollouts%10==0:
                        trainer.checkpoint(out/f'checkpoint_{trainer.steps}.pt')
            trainer.checkpoint(out/'final.pt')
            report['training']['actual_steps'] = trainer.steps
        finally:
            env.close()
    if ctx['RUN_EVALUATION']:
        if out is None:
            raise ValueError('Evaluation requires a trained policy in the current run')
        rows=[]
        trainer.policy.set_training_mode(False)
        for stochastic in (False,True):
            for i in range(ctx['EVAL_EPISODES']):
                ev=ctx['make_env'](record=(i==0 and not stochastic),level=1.)
                try:
                    obs,_=ev.reset(seed=31000+i)
                    torch.manual_seed(41000+i)
                    while True:
                        with torch.no_grad():
                            action=trainer.policy(torch.as_tensor(obs,device=device)[None],deterministic=not stochastic)[0]
                        obs,_,terminated,truncated,info=ev.step(action[0].clamp(-1,1).cpu().numpy())
                        if terminated or truncated:
                            break
                    info.pop('reward_terms',None)
                    keys=('success','reason','pickup','hold_seconds','grasp_speed','min_distance',
                          'phase','mean_speed','stopped_seconds','c2_fallback_fraction','episode_time')
                    rows.append(dict(seed=31000+i,stochastic=stochastic,**{k:info[k] for k in keys}))
                    if i==0 and not stochastic and ctx['RUN_VIDEO_EXPORT']:
                        ctx['movie'](ev.e,out/'trajectory.mp4')
                finally:
                    ev.close()
        with (out/'evaluation.csv').open('w') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report['evaluation'] = dict(episodes=len(rows), simulator='reference')
    report['cuda_available'] = torch.cuda.is_available()
    if ctx['RUN_EXPORT']:
        if out is None:
            out = Path('paper_reproduction_gpu_runs')/f"{mode}_validation_{datetime.now():%Y%m%d_%H%M%S_%f}"
            out.mkdir(parents=True,exist_ok=False)
        (out/'execution_status.json').write_text(json.dumps(report,indent=2)+'\n')
        with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
            for f in out.iterdir():
                if f.is_file():
                    archive.write(f,f.name)
    print(json.dumps(report,indent=2))
    return report
