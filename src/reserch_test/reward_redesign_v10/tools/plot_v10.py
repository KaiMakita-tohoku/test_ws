import json
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from check import ROOT

rows=json.loads((ROOT/'reward_validation.json').read_text())
modes=list(rows[0]['returns'])
labels=['EE record signed','EE signed','EE record positive','Grasp record signed',
        'Grasp signed','Grasp record positive','R9c reference']
example=max((r for r in rows if r['behavior']=='retreat_reapproach'),
            key=lambda r:r['recovery_totals'][2])
trace=example['trace']
t=np.asarray([r['t'] for r in trace])
a=np.asarray([r['approach'] for r in trace])
fig,axs=plt.subplots(3,1,figsize=(11,9),layout='constrained',sharex=True)
axs[0].plot(t,[r['ee_distance'] for r in trace],label='EE')
axs[0].plot(t,[r['grasp_distance'] for r in trace],label='Grasp')
axs[0].legend()
axs[0].set(ylabel='Distance (m)',title=f'Retreat and reapproach, seed {example["seed"]}')
for i,label in enumerate(labels):
    axs[1].plot(t,np.cumsum(a[:,i]),label=label)
axs[1].legend(ncol=2,fontsize=8)
axs[1].set(ylabel='Cumulative approach reward')
recovery=np.asarray([r['recovery'] for r in trace])
axs[2].plot(t,np.cumsum(recovery[:,2]),label='EE recovered below record')
axs[2].plot(t,np.cumsum(recovery[:,5]),label='Grasp recovered below record')
axs[2].legend()
axs[2].set(xlabel='Simulation time (s)',ylabel='Unpaid recovery (m)')
fig.savefig(ROOT/'progress_timeseries.png',dpi=150)
cases=('stop','reach','retreat_reapproach','avoid','yaw_reapproach','high_tangent','cycle','direct_fast')
fig,ax=plt.subplots(figsize=(12,6),layout='constrained')
for i,m in enumerate(modes):
    y=[mean(r['returns'][m]['full'] for r in rows if r['behavior']==b) for b in cases]
    ax.bar(np.arange(len(cases))+(i-3)*.12,y,.12,label=labels[i])
ax.set(xticks=range(len(cases)),xticklabels=cases,ylabel='Full discounted return')
ax.tick_params(axis='x',rotation=23)
ax.legend(ncol=2)
fig.savefig(ROOT/'avoidance_reapproach_comparison.png',dpi=150)
fig,axs=plt.subplots(2,1,figsize=(11,8),layout='constrained')
r=[row for row in rows if row['behavior']=='random']
for ax,key in zip(axs,('5.0','full')):
    y=[[z['returns'][m]['prefix'][key] if key!='full' else z['returns'][m]['full'] for z in r] for m in modes]
    ax.boxplot(y,showmeans=True,whis=(5,95))
    ax.set(xticks=np.arange(1,8),xticklabels=labels,ylabel='Discounted return',
           title='Random exploration, 5-second prefix' if key!='full' else 'Random exploration, full episode')
    ax.tick_params(axis='x',rotation=18)
fig.savefig(ROOT/'random_exploration_distribution.png',dpi=150)
