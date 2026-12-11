import argparse
from pathlib import Path
import os
import subprocess
import sys

from common import BASE, CONFIG, HERE, read, write


def main():
    parser=argparse.ArgumentParser(description='Local v21 reward research')
    parser.add_argument('command',choices=('audit','collect','prepare','validate-reward','optimize-offline',
        'benchmark','optimize-ppo','resume-trial','compare-finalists','evaluate','report','export-video'))
    parser.add_argument('--config',type=Path,default=CONFIG/'default.json')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--device')
    parser.add_argument('--trials',type=int)
    parser.add_argument('--workers',type=int)
    parser.add_argument('--worker-id',type=int,default=0)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--trial-directory',type=Path)
    parser.add_argument('--candidates',type=Path)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--budget',type=int)
    parser.add_argument('--retry-trial',type=int)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--random',action='store_true')
    args=parser.parse_args()
    settings=read(CONFIG/'default.json') | read(args.config)
    root=(args.output or HERE/settings['output']).resolve()
    root.mkdir(parents=True,exist_ok=True)
    database=settings['storage'] or f'sqlite:///{root/"optuna.sqlite3"}'
    dataset=root/'datasets'
    space=read(CONFIG/'search_space_weights.json')|settings.get('search_space',{})
    if set(space)!=set(read(CONFIG/'search_space_weights.json')):
        parser.error('Study W only permits the nine configured weight parameters')
    sets=[set(settings[k]) for k in ('stage2_seeds','stage3_seeds','test_seeds')]
    if any(sets[i]&sets[j] for i,j in ((0,1),(0,2),(1,2))):
        parser.error('Optimization, selection and final evaluation seeds must be disjoint')
    name=settings['study']
    module=args.command
    default_candidates=dataset/f'{name}_weights_pareto.json'
    curated=CONFIG/'pareto_candidates.json'
    if root==(HERE/'runs').resolve() and name=='v21' and curated.exists():
        default_candidates=curated
    if module=='audit':
        from analysis import audit
        audit(root)
    elif module=='prepare':
        from dataset import prepare
        print(len(prepare(dataset)), 'trajectories')
    elif module=='optimize-offline':
        from offline import study
        result=study(dataset,database,name+('_random' if args.random else '_weights'),
            space,args.trials or settings['offline_trials'],settings['sampler_seed'],settings['startup_trials'],args.random)
        print({k:result[k] for k in ('trials','feasible')})
    elif module=='report':
        from analysis import report
        report(database,root/'figures')
    else:
        import torch
        from learning import hardware, run, ppo_study, evaluate
        torch.set_num_threads(settings['threads'])
        device=args.device or settings['device']
        if device=='auto':
            device='cuda:0' if torch.cuda.is_available() else 'cpu'
        if device.startswith('cuda') and not torch.cuda.is_available():
            parser.error('CUDA is unavailable')
        settings['worker_id']=args.worker_id
        if module=='validate-reward':
            from analysis import validation
            validation(root)
        elif module=='collect':
            from dataset import collect
            print(collect(dataset,args.checkpoint, 50 if args.smoke else 450), 'collected trajectories')
        elif module=='optimize-ppo':
            if args.retry_trial is not None:
                settings['retry_trial']=args.retry_trial
            if args.smoke:
                settings.update(smoke=True,envs=64,rollout=4,budget=512,
                    evaluation_every=512,checkpoint_every=256,stage2_seeds=settings['stage2_seeds'][:2])
            if args.budget:
                settings['budget']=args.budget
            workers=args.workers or settings['workers']
            trials=args.trials or (2 if args.smoke else settings['ppo_trials'])
            name += '_ppo_smoke' if args.smoke else '_ppo'
            candidates=args.candidates or default_candidates
            if workers>1:
                if not device.startswith('cuda') or workers>torch.cuda.device_count() or workers>trials:
                    parser.error('Multi-worker mode requires a separate visible GPU and a trial per worker')
                if args.retry_trial is not None:
                    parser.error('Re-enqueue failed trials in single-worker mode')
                # Enqueue in the parent before workers claim waiting trials.
                ppo_study(root/'checkpoints',database,name,space,settings,device,0,candidates if candidates.exists() else None)
                children=[]
                for index in range(workers):
                    command=[sys.executable,__file__,module,'--config',str(args.config),'--output',str(root),
                        '--device',f'cuda:{index}','--workers','1','--worker-id',str(index+1),
                        '--trials',str(trials//workers+(index<trials%workers))]
                    if args.budget:
                        command.extend(['--budget',str(args.budget)])
                    if args.smoke:
                        command.append('--smoke')
                    children.append(subprocess.Popen(command))
                try:
                    failures=[p.wait() for p in children]
                except KeyboardInterrupt:
                    for p in children:
                        p.terminate()
                    for p in children:
                        p.wait()
                    raise
                if any(failures):
                    raise SystemExit(f'Worker exit codes {failures}')
            else:
                ppo_study(root/'checkpoints',database,name,space,settings,device,trials,candidates if candidates.exists() else None)
        elif module=='resume-trial':
            previous=read(args.trial_directory/'provenance.json')
            resumed=previous['settings']|{'budget':args.budget or previous['settings']['budget']}
            run(args.trial_directory,previous['weights'],resumed,previous['device'],previous['seed'],resume=True)
        elif module=='benchmark':
            import time
            import numpy as np
            from runtime import load
            from reward import environment
            _,config,region,sensors,_=load()
            measurements=[]
            for n in (16,32,64,128):
                env=environment(config,region,sensors,n,device,BASE,True)
                try:
                    env.reset()
                    rng=np.random.default_rng(42)
                    actions=rng.uniform(-.35,.35,size=(17,n,5))
                    for action in actions[:2]:
                        env.step(action)
                    profile_before=dict(env.profile)
                    begin=time.monotonic()
                    for action in actions[2:]:
                        env.step(action)
                    seconds=time.monotonic()-begin
                    profile={k:v-profile_before.get(k,0.) for k,v in env.profile.items()}
                    measurements.append(dict(envs=n,seconds=seconds,transitions=n*15,
                                             rate=n*15/seconds,profile=profile))
                finally:
                    env.close()
            write(root/'benchmark.json',dict(device=device,hardware=hardware(),environment=measurements))
        elif module=='compare-finalists':
            from offline import seeded
            chosen=[BASE,BASE|seeded(space)[1]]
            import optuna
            candidates=args.candidates or default_candidates
            if candidates.exists():
                chosen.extend(item['weights'] for item in read(candidates)['candidates'][:1])
            try:
                completed=optuna.load_study(study_name=name+'_ppo',storage=database)
            except KeyError:
                completed=None
            if completed is not None:
                top=[t for t in completed.get_trials(states=[optuna.trial.TrialState.COMPLETE])
                     if 'evaluation' in t.user_attrs]
                if top:
                    chosen.append(BASE|max(top,key=lambda t:t.value).params)
                    chosen.append(BASE|min(top,key=lambda t:(t.user_attrs['evaluation']['collision'],-t.value)).params)
            chosen=[p for i,p in enumerate(chosen) if p not in chosen[:i]]
            if args.budget:
                settings['budget']=args.budget
            for index,weights in enumerate(chosen):
                for seed in (42,43,44):
                    run(root/'finalists'/f'{index}_{seed}',weights,settings,device,seed,stage3=True)
        elif module in ('evaluate','export-video'):
            from stable_baselines3 import PPO
            from runtime import load
            _,config,region,sensors,_=load()
            model=PPO.load(args.checkpoint,device=device)
            weights=read(args.weights) if args.weights else read(args.checkpoint.parent/'provenance.json')['weights']
            video=root/'videos' if module=='export-video' else None
            if video:
                video.mkdir(exist_ok=True)
            seeds=settings['test_seeds']
            deterministic=evaluate(model,config,region,sensors,weights,device,seeds,video_path=video)
            stochastic=evaluate(model,config,region,sensors,weights,device,seeds,True)
            write(root/f'{module}_{args.checkpoint.parent.name}.json',dict(deterministic=deterministic,stochastic=stochastic))


if __name__=='__main__':
    main()
