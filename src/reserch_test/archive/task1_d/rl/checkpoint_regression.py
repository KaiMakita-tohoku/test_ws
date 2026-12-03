"""R30/R60 checkpoint regression evaluation. No learning or source writes."""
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
from .task_d_core import create_task_core
from .terminal_comparison import distribution_statistics

ROOT=Path('runs/task1_d_yaw')
PRESETS=(Path(__file__).resolve().parents[3] / 'rl' / 'experiments')


def new_states(condition,count=100,seed=100000):
    c,_,data=load_config(PRESETS/f'task1_d_yaw_{condition.lower()}.json')
    core=create_task_core(c,Scene.from_dict(data['scene']))
    rows=[]
    for number in range(seed,seed+count):
        obs,_=core.reset(seed=number)
        rows.append({'seed':number,'start_pose':core.robot.base_pose.tolist(),
                     'goal_pose':list(core.scene.goal.pose),'observation':obs.tolist()})
    return rows


def evaluate_model(policy,config,scene,states):
    from .base_trajectory_env import BaseTrajectoryEnv
    env=BaseTrajectoryEnv(config,scene);rows=[];paths=[]
    try:
        for state in states:
            metrics,trajectory=rollout_policy(policy,env,state['seed'],
                {k:state[k] for k in ('start_pose','goal_pose')})
            h=trajectory.metadata['terminal_diagnostics'];samples=trajectory.samples
            p=np.array(h['position_error_m']);y=abs(np.array(h['yaw_error_rad']))
            rows.append({'seed':state['seed'],'success':metrics['success'],
                'position_condition_achieved':bool(np.any(p<config.position_tolerance)),
                'yaw_condition_achieved':bool(np.any(y<config.yaw_tolerance)),
                'final_position_condition':bool(p[-1]<config.position_tolerance),
                'final_yaw_condition':bool(y[-1]<config.yaw_tolerance),
                'final_position_error_m':float(p[-1]),'final_yaw_error_rad':float(y[-1]),
                'path_length_m':metrics['path_length_m'],'duration_s':trajectory.duration,
                'zero_speed_time_fraction':float(np.sum(np.diff(samples[:,0])*(abs(samples[:-1,4])<=1e-6))/trajectory.duration)})
            paths.append(trajectory)
    finally:
        env.close()
    return rows,paths


def training_logs(run,output,condition):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    tags={'episode_reward':['rollout/ep_rew_mean','eval/mean_reward'],
          'success_rate':['rollout/success_rate','eval/success_rate','fixed_probe/success'],
          'position_condition':['fixed_probe/position_condition_achieved'],
          'stop_saturation':['fixed_probe/translation_mean_le_minus_one_fraction'],
          'policy_loss':['train/policy_gradient_loss'], 'value_loss':['train/value_loss'],
          'entropy_loss':['train/entropy_loss'],'entropy':['train/entropy'],'approximate_kl':['train/approx_kl'],
          'clip_fraction':['train/clip_fraction']}
    rows=[];available=set()
    for path in sorted((run/'tensorboard').rglob('*tfevents*')):
        events=EventAccumulator(str(path),size_guidance={'scalars':0});events.Reload()
        scalar_tags=events.Tags().get('scalars',[])
        for metric,candidates in tags.items():
            for tag in candidates:
                if tag not in scalar_tags:
                    continue
                available.add(metric)
                for event in events.Scalars(tag):
                    rows.append({'condition':condition,'metric':metric,'tag':tag,'steps':event.step,
                                 'value':event.value,'source':str(path)})
    # Fixed CSV records actual probe steps, not TensorBoard's delayed dump step.
    with (run/'fixed_probe_metrics.csv').open() as stream:
        fixed=list(csv.DictReader(stream))
    for r in fixed:
        for key,metric in (('success','success_rate'),('position_condition_achieved','position_condition'),
                           ('translation_mean_le_minus_one_fraction','stop_saturation')):
            available.add(metric)
            rows.append({'condition':condition,'metric':metric,'tag':'csv/'+key,
                         'steps':int(r['steps']),'value':float(r[key]),'source':str(run/'fixed_probe_metrics.csv')})
    save_csv(output/(condition+'_training_scalars.csv'),rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,2,figsize=(13,12))
    ax=axes.flat[0]
    for key in ('success','position_condition_achieved','translation_mean_le_minus_one_fraction'):
        ax.plot([float(r['steps']) for r in fixed],[float(r[key]) for r in fixed],label=key)
    ax.set_title(condition+' fixed evaluation and saturation');ax.legend();ax.grid()
    for ax,metric in zip(list(axes.flat)[1:],('episode_reward','policy_loss','value_loss','entropy_loss','approximate_kl','clip_fraction','success_rate')):
        subset=[r for r in rows if r['metric']==metric and not r['tag'].startswith('csv/')]
        for tag in dict.fromkeys(r['tag'] for r in subset):
            values=sorted([r for r in subset if r['tag']==tag],key=lambda r:r['steps'])
            ax.plot([r['steps'] for r in values],[r['value'] for r in values],label=tag)
        ax.set_title(metric if subset else metric+' (not recorded)');ax.grid()
        if subset:ax.legend(fontsize=7)
    for ax in axes.flat:ax.set_xlabel('logged training steps')
    fig.tight_layout();fig.savefig(output/(condition+'_training.png'),dpi=140);plt.close(fig)
    return {'available_metrics':sorted(available),'not_recorded':sorted(set(tags)-available),
            'entropy_note':'Recorded entropy_loss is retained as-is; no missing metric is reconstructed.',
            'tensorboard_step_note':'SB3 dump steps may lag probe CSV steps. Do not infer unlogged intervening values.'}


def paired_plot(first,final,output,labels=('checkpoint','final')):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(12,11))
    for trajectory,label in ((first,labels[0]),(final,labels[1])):
        a=trajectory.samples;h=trajectory.metadata['terminal_diagnostics'];t=np.array(h['t'])
        axes[0,0].plot(a[:,1],a[:,2],label=label)
        indices=np.linspace(0,len(a)-1,min(12,len(a)),dtype=int)
        axes[0,0].quiver(a[indices,1],a[indices,2],np.cos(a[indices,3]),np.sin(a[indices,3]),angles='xy',scale_units='xy',scale=12)
        for ax,key in ((axes[0,1],'yaw_error_rad'),(axes[1,0],'position_error_m'),
                       (axes[1,1],'v_applied_m_s'),(axes[2,0],'omega_applied_rad_s')):
            ax.plot(t,np.array(h[key]),label=label);ax.set_title(key);ax.set_xlabel('time [s]')
        axes[2,1].plot(a[:,0],np.rad2deg(a[:,3]),label=label)
    goal=np.array(first.metadata['scene']['goal']['pose'])
    axes[0,0].plot(*goal[:2],'gx',label='goal');axes[0,0].arrow(*goal[:2],.12*np.cos(goal[2]),.12*np.sin(goal[2]),width=.004,color='green')
    axes[0,0].set_aspect('equal',adjustable='datalim');axes[0,0].set_title('XY trajectory / heading')
    axes[2,1].axhline(np.rad2deg(goal[2]),color='green',linestyle='--',label='goal Yaw')
    axes[2,1].set_title('body Yaw [deg]');axes[2,1].set_xlabel('time [s]')
    for ax in axes.flat:ax.legend();ax.grid()
    fig.tight_layout();fig.savefig(output,dpi=150);plt.close(fig)


def plot_distributions(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (Path(output)/'distributions.csv').open() as f:rows=list(csv.DictReader(f))
    keys=('translation_raw_mean','translation_gaussian_std','translation_mean_le_minus_one_fraction',
          'deterministic_forward_fraction','angular_raw_mean','angular_gaussian_std')
    fig,axes=plt.subplots(3,2,figsize=(12,10))
    for ax,key in zip(axes.flat,keys):
        for condition in ('R30','R60'):
            values=sorted([r for r in rows if r['condition']==condition],key=lambda r:int(r['steps']))
            ax.plot([int(r['steps']) for r in values],[float(r[key]) for r in values],'-o',label=condition)
        ax.set(xlabel='training steps',ylabel=key);ax.legend();ax.grid()
    fig.tight_layout();fig.savefig(Path(output)/'distribution_comparison.png',dpi=150);plt.close(fig)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--states',default='runs/task1_d_yaw_experiment/states.json')
    args=parser.parse_args(argv)
    import torch
    torch.set_num_threads(1)
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(Path(args.states).read_text(encoding='utf-8'))
    summaries=[];episode_rows=[];distribution_rows=[];report={}
    for condition,step in (('R30',170000),('R60',160000)):
        run=ROOT/(condition+'_run')
        c,_,data=load_config(PRESETS/f'task1_d_yaw_{condition.lower()}.json');scene=Scene.from_dict(data['scene'])
        fixed=manifest['conditions'][condition][:20];fresh=new_states(condition)
        selection=new_states(condition,32,900000)
        (out/(condition+'_states.json')).write_text(json.dumps({'fixed':fixed,'new100':fresh},indent=2),encoding='utf-8')
        (out/(condition+'_selection_states.json')).write_text(json.dumps({'schema':'position-p1-p2-v1','condition':condition,'states':selection},indent=2),encoding='utf-8')
        models={'checkpoint':run/'checkpoints'/f'ppo_{step}_steps.zip','final':run/'final_model.zip'}
        missing=[str(p) for p in models.values() if not p.exists()]
        report[condition]={'missing_models':missing,'training_logs':training_logs(run,out,condition),'hashes':{}}
        paths={};outcomes={}
        for name,path in models.items():
            if not path.exists():continue
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            policy=load_ppo(path,'cpu',44)
            for group,states in (('fixed20',fixed),('new100',fresh)):
                rows,trajectories=evaluate_model(policy,c,scene,states)
                episode_rows.extend({'condition':condition,'model':name,'group':group,**r} for r in rows)
                summaries.append({'condition':condition,'model':name,'steps':int(policy.num_timesteps),'group':group,'episodes':len(rows),
                    **{key:float(np.mean([r[key] for r in rows])) for key in rows[0] if key!='seed'}})
                if group=='fixed20':paths[name]=trajectories;outcomes[name]=rows
                save_csv(out/'episodes.csv',episode_rows);save_csv(out/'comparison.csv',summaries)
                print(condition,name,group,'success',summaries[-1]['success'],flush=True)
            # Same original 32 observations, including nearby checkpoints.
            distribution_rows.append({'condition':condition,'model':str(path),'steps':int(policy.num_timesteps),
                **distribution_statistics(policy,[np.array(r['observation'],dtype=np.float32) for r in manifest['conditions'][condition]])})
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise RuntimeError('source model modified')
            report[condition]['hashes'][str(path)]=digest
        for neighbor in (step-10000,step+10000):
            path=run/'checkpoints'/f'ppo_{neighbor}_steps.zip'
            if path.exists():
                policy=load_ppo(path,'cpu',44)
                distribution_rows.append({'condition':condition,'model':str(path),'steps':int(policy.num_timesteps),
                    **distribution_statistics(policy,[np.array(r['observation'],dtype=np.float32) for r in manifest['conditions'][condition]])})
        if 'checkpoint' in paths and 'final' in paths:
            indices=[]
            for success in (True,False):
                match=next((i for i,r in enumerate(outcomes['checkpoint']) if r['success']==success),None)
                if match is not None:indices.append(match)
            for i in indices:
                paired_plot(paths['checkpoint'][i],paths['final'][i],out/f'{condition}_seed_{fixed[i]["seed"]}_paired.png')
                for name in ('checkpoint','final'):
                    paths[name][i].save(out/f'{condition}_seed_{fixed[i]["seed"]}_{name}.csv')
    save_csv(out/'distributions.csv',distribution_rows)
    plot_distributions(out)
    report.update(summary=summaries,new_states_note='Independent reset seeds 100000..100099; stochastic training used continuous resets, exact prior visitation cannot be certified. Not used for parameter updates.',
                  selection_note='Separate future selection seeds 900000..900031; disjoint from fixed and new100 diagnostic sets.',
                  neighbors_note='Neighbor models compared offline on fixed observations; success traces are existing training probes, not newly evaluated 100-state estimates.')
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
