"""Merge v16 CPU receipts and render diagnostics without replaying saved actions."""
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

HERE=Path(__file__).resolve().parent
NAMES={'angle':'V16-A','joint_rate':'V16-B','dls':'V16-C','qp':'V16-D'}


def read(name):
    return json.loads((HERE/name).read_text())


def save(name,fig):
    fig.savefig(HERE/name,dpi=135)
    plt.close(fig)


def describe(rows):
    n=len(rows)
    reasons=Counter(r['reason'] for r in rows)
    return dict(n=n,completed=sum(r['terminal'] for r in rows),reasons=reasons,
        unsafe=sum(reasons[k] for k in ('body_collision','finger_penetration','out_of_bounds'))/n,
        eecm_counts=[sum(row['ee_min']<=d for row in rows) for d in (.30,.15,.10)],
        tracking_error_mean=float(np.mean([x['tracking_error_mean'] for x in rows if x['tracking_error_mean'] is not None]))
                            if any(x['tracking_error_mean'] is not None for x in rows) else None,
        **{k:float(np.mean([r[k] for r in rows])) for k in (
            'ee_min','grasp_min','entry','ir','pickup','transport','reached','ee_motion_m','local_ee_velocity_mean',
            'mean_base_speed','stop_fraction','raw_saturation_rate','projection_rate','fallback_rate')})

runs={}
examples={}
for mode,name in NAMES.items():
    batches=[read(f'explore_{mode}_{trial}.json') for trial in range(2)
             if (HERE/f'explore_{mode}_{trial}.json').exists()]
    if not batches:
        continue
    trials=[r for batch in batches for r in batch['results']]
    runs[name]=dict(initial_hash=batches[0]['initial']['common_weight_sha256'],trials=trials,
                    initial_action_std=batches[0]['initial']['action_std_rms'],
                    full=describe([r['full'] for r in trials]),
                    prefixes={k:describe([r['prefixes'][k] for r in trials]) for k in ('0.5','1.0','2.0','5.0')})
    examples[name]=min(batches,key=lambda b:min(r['ee'] for r in b['representative']))['representative']
assert len({r['initial_hash'] for r in runs.values()})<=1
branches={}
if (HERE/'branch_exploration.json').exists():
    for tag,case in read('branch_exploration.json').items():
        branches[tag]=dict(start=case['witness'],statistics={
            NAMES[r['mode']]:describe([a['full'] for a in r['results']]) for r in case['modes'] if 'results' in r},
            hashes=[r.get('prefix_hash') for r in case['modes']])
(HERE/'exploration_validation.json').write_text(json.dumps(dict(modes=runs,branches=branches),indent=2))

tracking=read('velocity_control_validation.json')
s=tracking['summary']
traces=tracking['traces']
fig,ax=plt.subplots(2,3,figsize=(13,7),layout='constrained')
for axes,key,title in zip(ax.flat,('ee_rms_m_s','yaw_rms_rad_s','projection_rate','fallback_rate','saturated','joint_rms'),
                          ('EE speed RMS','EE yaw RMS','C2 projection or rejection','Retained certified reference','Preprojection saturation','Joint velocity RMS')):
    axes.bar([NAMES[k] for k in s],[s[k][key] if s[k][key] is not None else 0. for k in s])
    for i,k in enumerate(s):
        if s[k][key] is None:axes.text(i,0.,'N/A',ha='center')
    axes.set_title(title)
save('adapter_comparison.png',fig)

fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
for mode,cases in NAMES.items():
    points=np.asarray([r['action']['actual_ee'][:2] for t in traces if t['mode']==mode for r in t['rows']])
    axes[0,0].scatter(*points.T,s=7,alpha=.20,label=cases)
    if mode in ('dls','qp'):
        samples=[r['action'] for t in traces if t['mode']==mode for r in t['rows']]
        direction=[]
        for row in samples:
            requested=np.array(row['requested'][:2])
            actual=np.array(row['actual_ee'][:2])
            magnitude=np.linalg.norm(requested)*np.linalg.norm(actual)
            if magnitude>1e-9:
                direction.append(np.arccos(np.clip(np.dot(requested,actual)/magnitude,-1,1)))
        weights=np.asarray([1.,1.,.2])
        error=[np.linalg.norm(np.asarray(r['tracking_error'])*weights) for r in samples]
        axes[0,1].scatter([max(1.,r['condition']) for r in samples],error,label=cases,s=8,alpha=.3)
        axes[1,0].hist(direction,bins=18,histtype='step',label=cases)
    near=[r['action'] for t in traces if t['mode']==mode and t['case']=='away_from_limit' for r in t['rows']]
    if 'reference_velocity' in near[0]:
        axes[1,1].plot([n['reference_velocity'][0] for n in near[:24]],label=cases)
axes[0,0].set(xlabel='EE x speed (m/s)',ylabel='EE y speed (m/s)',aspect='equal')
axes[0,1].set(xlabel='Jacobian condition (scaled)',ylabel='Weighted twist error',xscale='log')
axes[1,0].set(xlabel='Planar EE direction error (rad)',ylabel='Samples')
axes[1,1].set(xlabel='Step',ylabel='Swivel velocity near limit (rad/s)')
for ax in axes.flat:ax.legend()
save('velocity_scatter.png',fig)

fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
for i,mode in enumerate(('joint_rate','qp')):
    for j,case in enumerate(('constant','reverse')):
        ax=axs[i,j]
        rows=next(t['rows'] for t in traces if t['mode']==mode and t['case']==case and not t['moving'])
        ax.plot([r['action']['requested'][0] for r in rows],label='Actor velocity')
        ax.plot([(r['action']['reference_velocity'] if mode=='joint_rate' else r['action']['actual_ee'])[0] for r in rows],label='Measured')
        ax.set(title=f'{NAMES[mode]} / {case}',xlabel='Control step',ylabel='rad/s' if mode=='joint_rate' else 'm/s')
        ax.legend()
save('velocity_tracking.png',fig)

b=read('solver_benchmark.json')
fig,ax=plt.subplots(figsize=(6.5,4),layout='constrained')
ax.hist(np.array(b['seconds'])*1e3,bins=12)
ax.set(xlabel='64-lane solve and kinematics (ms)',ylabel='Calls')
save('solver_times.png',fig)

fig,ax=plt.subplots(figsize=(10,3.1),layout='constrained')
ax.axis('off')
for y,text in [(0.7,'C · EE velocity → DLS → 1.8 s angle target → C2 rest endpoint'),
               (0.3,'D · EE velocity → joint-safe QP → nonzero-velocity C2 ramp → certified braking suffix')]:
    ax.text(.5,y,text,ha='center',va='center',bbox=dict(boxstyle='round,pad=.55',facecolor='#e3edf6'))
save('ik_architecture.png',fig)

if examples:
    fig,axs=plt.subplots(1,4,figsize=(14,4),layout='constrained')
    for ax,(name,trace) in zip(axs,examples.items()):
        ax.add_patch(Rectangle((-.35,-.3),1,.6,facecolor='gray',alpha=.2))
        for field,label in [('pose','Base'),('ee_world','EE'),('object_world','Object')]:
            coord=np.asarray([r[field][:2] for r in trace])
            ax.plot(*coord.T,label=label)
        row=min(trace,key=lambda r:r['ee'])
        ax.scatter(*row['object_world'])
        ax.quiver(*row['ee_world'][:2],np.cos(row['ee_yaw']),np.sin(row['ee_yaw']),scale=8)
        ax.set(title=name,aspect='equal')
        ax.legend(fontsize=7)
    save('exploration_trajectories.png',fig)

if runs:
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for name,row in runs.items():
        vals=[row['prefixes'][k]['ee_min'] for k in ('0.5','1.0','2.0','5.0')]
        axes[0].plot([.5,1,2,5],vals,marker='o',label=name)
        full=row['full']
        axes[1].scatter(full['mean_base_speed'],full['reasons'].get('body_collision',0)/full['n'],label=name)
    axes[0].set(xlabel='Prefix (s)',ylabel='Mean minimum EE distance (m)')
    axes[1].set(xlabel='Mean base speed (m/s)',ylabel='Body collision rate (CPU)')
    for ax in axes:ax.legend()
    save('exploration_comparison.png',fig)

if branches:
    fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
    keys=[k for k in branches if not branches[k]['start']['starts_held']]
    for i,name in enumerate(NAMES.values()):
        ax.bar(np.arange(len(keys))+(i-1.5)*.19,
               [branches[k]['statistics'].get(name,{}).get('entry',0.) for k in keys],width=.18,label=name)
    ax.set(xticks=np.arange(len(keys)),xticklabels=keys,ylabel='Observed finger entry',ylim=(0,1))
    ax.legend()
    save('branch_entry.png',fig)
print('exploration',dict((k,v['full']['n']) for k,v in runs.items()),'branches',list(branches))
