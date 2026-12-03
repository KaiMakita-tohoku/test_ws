"""R30 U0-U3 continuation experiment preparation/evaluation; no implicit learn."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from ..manipulator_environment import Scene
from .configs import load_config
from .oscillation_diagnostics import save_csv
from .policy_tools import load_ppo,rollout_policy
from .position_experiment import snapshot,read_manifest

PRESETS=(Path(__file__).resolve().parents[3] / 'rl' / 'experiments')
SOURCE=Path('runs/task1_d_yaw/R30_run/checkpoints/ppo_170000_steps.zip')
CONDITIONS=('U0','U1','U2','U3')
ORIGIN=170000


def audit_resume():
    import stable_baselines3
    from .base_trajectory_env import BaseTrajectoryEnv
    from .train_ppo import build_ppo_model
    source=load_ppo(SOURCE,'cpu',44)
    original=source.policy.optimizer.state_dict()
    report={'sb3_version':stable_baselines3.__version__,'source':str(SOURCE),
        'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'source_steps':int(source.num_timesteps),'optimizer_state_entries':len(original['state']),
        'source_optimizer_lrs':[g['lr'] for g in original['param_groups']],
        'normalization':'No VecNormalize in existing pipeline; raw SI observations, no separate statistics.',
        'limitations':['RNG states, environment state and partial rollout buffer are not restored.',
                      'load(... seed=42) reseeds; new environment resets. This is not bitwise continuation.',
                      'Loaded optimizer param-group LR may retain old LR until first PPO train update refreshes lr_schedule.'],
        'conditions':{}}
    import torch
    for name in CONDITIONS:
        c,p,data=load_config(PRESETS/f'task1_d_update_{name.lower()}.json')
        env=BaseTrajectoryEnv(c,Scene.from_dict(data['scene']))
        try:
            model=build_ppo_model(env,p,Path('unused_diagnostic_output'),str(SOURCE))
            restored=model.policy.optimizer.state_dict()
            equal=len(restored['state'])==len(original['state']) and all(
                torch.equal(value,restored['state'][key][field]) if torch.is_tensor(value)
                else value==restored['state'][key][field]
                for key,values in original['state'].items() for field,value in values.items())
            weights_equal=all(torch.equal(v,model.policy.state_dict()[k]) for k,v in source.policy.state_dict().items())
            report['conditions'][name]={'policy_weights_equal':weights_equal,'optimizer_moments_equal':equal,
                'learning_rate_schedule':[model.lr_schedule(progress) for progress in (1.,.5,0.)],
                'clip_schedule':[model.clip_range(progress) for progress in (1.,.5,0.)],
                'loaded_optimizer_lrs':[g['lr'] for g in restored['param_groups']],
                'seed':model.seed,'loaded_steps':int(model.num_timesteps)}
        finally:env.close()
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!=report['source_sha256']:
        raise RuntimeError('Source changed')
    return report


def prepare(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    fixed=json.loads(Path('runs/task1_d_yaw_experiment/R30_states.json').read_text(encoding='utf-8'))
    fixed['states']=fixed['states'][:20]
    heldout=read_manifest('runs/task1_d_checkpoint_regression/R30_selection_states.json')
    for name,data in (('fixed20',fixed),('heldout32',heldout)):
        (out/(name+'.json')).write_text(json.dumps(data,indent=2),encoding='utf-8')
    report=audit_resume()
    (out/'resume_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


def train(condition,experiment,output,timesteps):
    from .train_ppo import main as train_main
    directory=Path(experiment)
    audit=json.loads((directory/'resume_audit.json').read_text(encoding='utf-8'))
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!=audit['source_sha256']:
        raise ValueError('Source model hash differs from prepared experiment')
    if timesteps<1:raise ValueError('additional timesteps must be positive')
    budget=directory/'budget.json'
    if budget.exists() and json.loads(budget.read_text())['additional_timesteps']!=timesteps:
        raise ValueError('All U conditions must use same additional timestep budget')
    if not budget.exists():budget.write_text(json.dumps({'additional_timesteps':timesteps}),encoding='utf-8')
    train_main(['--config',str(PRESETS/f'task1_d_update_{condition.lower()}.json'),
        '--warm-start',str(SOURCE),'--continue-timesteps','--total-timesteps',str(timesteps),
        '--output',str(output),'--save-initial-model','--position-probes',str(directory/'fixed20.json'),
        '--selection-states',str(directory/'heldout32.json')])


def plot_training(runs,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    fig,axes=plt.subplots(3,2,figsize=(13,11));loss_rows=[]
    for name in CONDITIONS:
        run=Path(runs)/(name+'_run')
        for file,style in (('fixed_probe_metrics.csv','-'),('success_selection/evaluations.csv','--')):
            with (run/file).open() as f:rows=list(csv.DictReader(f))
            for ax,key in ((axes[0,0],'success'),(axes[0,1],'translation_mean_le_minus_one_fraction')):
                ax.plot([int(r['steps'])-ORIGIN for r in rows],[float(r[key]) for r in rows],style,
                        label=name+(' fixed20' if style=='-' else ' heldout32'))
        values={}
        for path in (run/'tensorboard').rglob('*tfevents*'):
            acc=EventAccumulator(str(path),size_guidance={'scalars':0});acc.Reload()
            for tag in ('train/policy_gradient_loss','train/value_loss','train/approx_kl','train/clip_fraction','train/entropy_loss'):
                if tag not in acc.Tags().get('scalars',[]):continue
                events=acc.Scalars(tag);values.setdefault(tag,[]).extend(events)
                loss_rows.extend({'condition':name,'additional_steps':e.step-ORIGIN,'tag':tag,'value':e.value,'source':str(path)} for e in events)
        for ax,tag in ((axes[1,0],'train/approx_kl'),(axes[1,1],'train/clip_fraction'),
                       (axes[2,0],'train/policy_gradient_loss'),(axes[2,1],'train/value_loss')):
            events=sorted(values.get(tag,[]),key=lambda e:e.step)
            ax.plot([e.step-ORIGIN for e in events],[e.value for e in events],label=name);ax.set_title(tag)
    axes[0,0].set_title('success rate');axes[0,1].set_title('stop-side saturation (fixed observations)')
    for ax in axes.flat:ax.set_xlabel('additional steps');ax.grid();ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(Path(output)/'training_comparison.png',dpi=150);plt.close(fig)
    if loss_rows:save_csv(Path(output)/'training_losses.csv',loss_rows)


def evaluate(experiment,runs,output):
    import torch
    torch.set_num_threads(1)
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    manifests={name:read_manifest(Path(experiment)/(name+'.json')) for name in ('fixed20','heldout32')}
    rows=[]
    for name in CONDITIONS:
        run=Path(runs)/(name+'_run')
        best=json.loads((run/'success_selection/best.json').read_text(encoding='utf-8'))['model']
        c,_,data=load_config(PRESETS/f'task1_d_update_{name.lower()}.json');scene=Scene.from_dict(data['scene'])
        for kind,path in (('initial',run/'initial_model.zip'),('final',run/'final_model.zip'),('best',Path(best))):
            policy=load_ppo(path,'cpu',44)
            for group,manifest in manifests.items():
                metrics=snapshot(policy,c,scene,manifest,len(manifest['states']),out,f'{name}_{kind}_{group}')
                rows.append({'condition':name,'model_type':kind,'model':str(path),
                    'additional_steps':int(policy.num_timesteps)-ORIGIN,'group':group,**metrics})
                save_csv(out/'comparison.csv',rows)
        from .base_trajectory_env import BaseTrajectoryEnv
        from .checkpoint_regression import paired_plot
        env=BaseTrajectoryEnv(c,scene);state=manifests['fixed20']['states'][0]
        try:
            paths=[]
            for path in (best,run/'final_model.zip'):
                policy=load_ppo(path,'cpu',44)
                _,trajectory=rollout_policy(policy,env,state['seed'],{k:state[k] for k in ('start_pose','goal_pose')})
                paths.append(trajectory)
            paired_plot(*paths,out/(name+'_best_final_path.png'),labels=('best','final'))
        finally:env.close()
    (out/'summary.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    plot_training(runs,out)
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,group in zip(axes,manifests):
        for shift,kind in ((-.18,'final'),(.18,'best')):
            values=[next(r['success'] for r in rows if r['condition']==n and r['group']==group and r['model_type']==kind) for n in CONDITIONS]
            ax.bar(np.arange(4)+shift,values,.36,label=kind)
        ax.set_xticks(range(4),CONDITIONS);ax.set_title(group);ax.set_ylim(0,1);ax.legend()
    fig.tight_layout();fig.savefig(out/'best_final_success.png',dpi=150);plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare');q.add_argument('--output-dir',required=True)
    q=sub.add_parser('train');q.add_argument('--condition',choices=CONDITIONS,required=True);q.add_argument('--experiment-dir',required=True);q.add_argument('--output',required=True);q.add_argument('--total-timesteps',type=int,required=True)
    q=sub.add_parser('evaluate');q.add_argument('--experiment-dir',required=True);q.add_argument('--runs-dir',required=True);q.add_argument('--output-dir',required=True)
    args=p.parse_args(argv)
    if args.command=='prepare':prepare(args.output_dir)
    elif args.command=='train':train(args.condition,args.experiment_dir,args.output,args.total_timesteps)
    else:evaluate(args.experiment_dir,args.runs_dir,args.output_dir)


if __name__=='__main__':main()
