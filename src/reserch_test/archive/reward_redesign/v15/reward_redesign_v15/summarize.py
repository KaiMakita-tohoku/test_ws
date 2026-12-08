"""Merge measured CPU trials, and visualize the raw controlled comparisons."""
from collections import Counter
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
from statistics import mean


def read(name):
    return json.loads((HERE/name).read_text())


def save_fig(name,fig):
    fig.savefig(HERE/name,dpi=140)
    plt.close(fig)


configs={}
files={}
for w in (0,1):
    for s in (0,1):
        for k in (0,1):
            stem=f'explore-{w}-{s}-{k}'
            filenames=[stem+'_selected.json',stem+':selected.json'] if w else [stem+'.json']
            match=next((f for f in filenames if (HERE/f).is_file()),None)
            if not match:
                continue
            row=read(match)
            tag=('workspace' if w else 'joint')+('_gsde' if s else '_gaussian')
            files.setdefault(tag,[]).append(row)
common={r['initial']['common_weight_sha256'] for group in files.values() for r in group}
assert len(common)<=1
for tag,group in files.items():
    initial=group[0]['initial']
    trials=[r for batch in group for r in batch['results']]
    assert all(len(batch['results'])==20 for batch in group)
    groups={'full':[r['full'] for r in trials]}
    for horizon in ('.5','1.0','2.0','5.0'):
        key=str(float(horizon))
        groups[key]=[r['prefixes'][key] for r in trials]
    summary={}
    for key,tracks in groups.items():
        n=len(tracks)
        reasons=Counter(r['reason'] for r in tracks)
        summary[key]=dict(n=n,terminal=sum(r['terminal'] for r in tracks),reasons=reasons,
            safety_violation=sum(reasons[k] for k in ('body_collision','finger_penetration','out_of_bounds'))/n,
            ee_min=mean(r['ee_min'] for r in tracks),grasp_min=mean(r['grasp_min'] for r in tracks),
            ee_motion_m=mean(r['ee_motion_m'] for r in tracks),
            median_ee_min=float(np.median([r['ee_min'] for r in tracks])),
            near_counts={str(d):sum(r['ee_min']<=d for r in tracks) for d in (.30,.15,.10)},
            grasp_speed=[r['grasp_speed'] for r in tracks if r['grasp_speed'] is not None],
            action_lag1=np.mean([r['raw_action_lag1'] for r in tracks],axis=0).tolist(),
            action_correlation=np.mean([r['raw_action_correlation'] for r in tracks],axis=0).tolist(),
            directions=np.sum([r['ee_angle_counts'] for r in tracks],axis=0).tolist(),
            **{k:mean(r[k] for r in tracks) for k in ('mean_base_speed','stop_fraction','raw_saturation_rate',
                                                       'front_at_minimum','reached','entry','ir','pickup','transport')})
    configs[tag]=dict(initial=initial,summary=summary,trials=trials)
fork={}
if (HERE/'branch_exploration_selected.json').is_file():
    fork=read('branch_exploration_selected.json')
    for key,case in fork['cases'].items():
        scores=[]
        for entry in case['results']:
            rows=[r['full'] for r in entry['results']]
            scores.append(dict(n=len(rows),entered=sum(r['entry'] for r in rows),
                pickup=sum(r['pickup'] for r in rows),ir=sum(r['ir'] for r in rows),
                unsafe=sum(r['reason'] in ('body_collision','finger_penetration','out_of_bounds') for r in rows)))
        case['summary']=scores
(HERE/'exploration_validation.json').write_text(json.dumps(dict(configs=configs,fork=fork,common_actor_weights=list(common)),
                                                         indent=2,allow_nan=False))

action=read('action_space_validation.json')
toy=read('constrained_ppo_validation.json')
robot=read('robot_constraint_updates.json')
fig,axes=plt.subplots(2,2,figsize=(10,8),layout='constrained')
for kind,entry in action['results'].items():
    velocities=np.asarray([r['actual_ee'] for r in entry['rows']])
    axes[0,0].scatter(*(.1*velocities[:,:2]).T,s=6,alpha=.25,label=kind)
    angle=np.arctan2(velocities[:,1],velocities[:,0])
    axes[0,1].hist(angle,bins=18,histtype='step',label=kind)
    axes[1,0].bar([0 if kind=='joint' else 1,3 if kind=='joint' else 4],
                  [entry['joint_speed_limit_rate'],entry['joint_acceleration_limit_rate']],
                  label=kind)
    if kind=='workspace':
        request=np.asarray([r['requested'] for r in entry['rows']])
        axes[1,1].scatter(request[:,0],velocities[:,0],alpha=.3,s=7)
axes[0,0].set(xlabel='EE Δx (m)',ylabel='EE Δy (m)',aspect='equal')
axes[0,1].set(xlabel='EE direction (rad)',ylabel='Steps')
axes[1,0].set(title='Executed rate-limit occupancy',xticks=[.5,3.5],xticklabels=['Speed','Acceleration'],ylabel='Fraction')
axes[1,1].set(xlabel='Requested EE x velocity',ylabel='Actual EE x velocity (m/s)')
for ax in axes.flat[:3]:ax.legend()
save_fig('workspace_motion.png',fig)

workspace=action['results']['workspace']['rows']
fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
condition=[max(1.,r['condition']) for r in workspace]
error=[np.linalg.norm(np.array(r['tracking_error'])*[1,1,.2]) for r in workspace]
ax.scatter(condition,error,s=8,alpha=.5)
ax.set(xscale='log',xlabel='Scaled Jacobian condition number',
       ylabel='Scaled task-space tracking error (m/s)')
save_fig('workspace_condition.png',fig)

fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for budget,trial in toy['toy'].items():
    xs=[r['transitions'] for r in trial['updates']]
    axes[0,0].plot(xs,[r['multiplier_next'] for r in trial['updates']],label=budget)
    axes[0,1].plot(xs,[r['completed_cost'] for r in trial['updates']],label=budget)
r=robot['cost_updates']
axes[1,0].plot([e['transitions'] for e in r],[e['multiplier_next'] for e in r],marker='o',label='λ')
axes[1,0].plot([e['transitions'] for e in r],[e['completed_cost'] for e in r],marker='x',label='Cost')
for key in ('reward_advantage','cost_advantage','combined_advantage'):
    axes[1,1].plot([e['transitions'] for e in r],[e[key]['std'] for e in r],marker='o',label=key)
for ax,title in zip(axes.flat,('Toy λ','Toy measured cost','Robot short-run λ and cost','Robot advantage std')):
    ax.set(title=title,xlabel='Transitions')
    ax.legend()
save_fig('constraint_diagnostics.png',fig)

if configs:
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    for tag,obj in configs.items():
        full=obj['summary']['full']
        axes[0].scatter(full['safety_violation'],full['transport'],label=tag)
        horizons=(.5,1.,2.,5.)
        axes[1].plot(horizons,[obj['summary'][str(t)]['ee_min'] for t in horizons],label=tag,marker='o')
    axes[0].set(xlabel='Safety violation fraction',ylabel='Transport success fraction',title='Initial policy, full episodes')
    axes[1].set(xlabel='Prefix (s)',ylabel='Mean minimum EE distance (m)')
    for ax in axes:ax.legend()
    save_fig('exploration_comparison.png',fig)

if fork and fork.get('cases'):
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    labels=list(fork['cases'])
    for i,mode in enumerate(('joint','workspace')):
        vals=[fork['cases'][k]['summary'][i]['entered']/8 for k in labels]
        ax.bar(np.arange(len(labels))+(i-.5)*.36,vals,width=.34,label=mode)
    ax.set(xticks=np.arange(len(labels)),xticklabels=labels,ylabel='Normal entry fraction',ylim=(0,1))
    ax.legend()
    save_fig('fork_entry_rates.png',fig)

fig,axes=plt.subplots(2,1,figsize=(11,4.5),layout='constrained')
for ax,lines in zip(axes,[
    [('Observation → one Actor → 5 actions',.20),('Reward Critic → Reward GAE',.50),
     ('Cost Critic → Cost GAE',.78),('PPO clip on A_reward − λ A_cost',.50)],
    [('Joint: action → target angle',.20),('Workspace: action → local twist → DLS',.50),
     ('Certified C2 arm motion',.82),('Unchanged base drive and grasp checks',.5)]
]):
    ax.axis('off')
    for i,(label,x) in enumerate(lines):
        ax.text(x,.76 if i!=3 else .23,label,ha='center',va='center',
                bbox=dict(boxstyle='round,pad=.4',facecolor='#e3edf6',edgecolor='#527498'),fontsize=9)
    ax.annotate('',xy=(.5,.43),xytext=(.5,.63),arrowprops=dict(arrowstyle='->'))
save_fig('architecture.png',fig)

traces=[]
for key,group in files.items():
    for source in group:
        traces.append((key,source['representative']))
if traces:
    fig,axes=plt.subplots(1,3,figsize=(13,5),layout='constrained')
    for ax,sector in zip(axes,('front','side','rear')):
        qualifying=[]
        for label,trace in traces:
            for i,row in enumerate(trace):
                x,y=row['relative']
                tag='front' if x>=abs(y) else 'rear' if x<=-abs(y) else 'side'
                if tag==sector:
                    qualifying.append((row['ee'],label,trace,i))
        if not qualifying:
            ax.set(title=f'{sector} — unobserved')
            continue
        _,label,trace,i=min(qualifying,key=lambda item:item[0])
        ax.add_patch(Rectangle((-.35,-.3),1.,.6,facecolor='gray',alpha=.22))
        for key,caption in [('pose','Base'),('ee_world','EE')]:
            p=np.asarray([r[key][:2] for r in trace[:i+1]])
            ax.plot(*p.T,label=caption)
        row=trace[i]
        ax.scatter(*row['object_world'],label='Object')
        ax.quiver(*row['ee_world'][:2],np.cos(row['ee_yaw']),np.sin(row['ee_yaw']),
                   scale_units='xy',scale=4,color='black')
        ax.set(title=sector+' / '+label,aspect='equal',xlabel='World x (m)')
        ax.legend()
    save_fig('approach_trajectories.png',fig)
print({k:v['summary']['full']['n'] for k,v in configs.items()},'forks',list(fork.get('cases',{})))

if fork.get('cases'):
    examples=[]
    for label,case in fork['cases'].items():
        for batch in case['results']:
            trace=batch['representative']
            indices=[i for i,step in enumerate(trace) if step['entry']]
            if indices:
                examples.append(('Normal entry',label,trace,indices[0]))
            for tag in ('Side','Rear'):
                viable=[i for i,step in enumerate(trace) if
                        ((abs(step['relative'][0])<abs(step['relative'][1])) if tag=='Side' else
                         (step['relative'][0]<=-abs(step['relative'][1])))]
                if viable:
                    examples.append((tag,label,trace,min(viable,key=lambda i:trace[i]['ee'])))
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,tag in zip(axes,('Normal entry','Side','Rear')):
        rows=[r for r in examples if r[0]==tag]
        if not rows:
            ax.set(title=tag+' – no example')
            continue
        _,category,trace,i=min(rows,key=lambda row:row[2][row[3]]['ee'])
        ax.add_patch(Rectangle((-.35,-.3),1.,.6,facecolor='gray',alpha=.2))
        for key,label in [('pose','Base'),('ee_world','EE')]:
            points=np.asarray([r[key][:2] for r in trace[:i+1]])
            ax.plot(*points.T,label=label)
        row=trace[i]
        ax.scatter(*row['object_world'],label='Object')
        ax.quiver(*row['ee_world'][:2],np.cos(row['ee_yaw']),np.sin(row['ee_yaw']),
                   scale_units='xy',scale=8,color='black')
        ax.set(title=tag+' / '+category,xlabel='World x (m)',aspect='equal')
        ax.legend()
    save_fig('branch_trajectories.png',fig)
