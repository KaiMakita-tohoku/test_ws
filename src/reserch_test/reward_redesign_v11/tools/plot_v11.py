from pathlib import Path
from statistics import mean
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from check import ROOT,activate

activate()
from single_pickplace.progress_v11 import LABELS
rows=json.loads((ROOT/'reward_validation.json').read_text())
summary=json.loads((ROOT/'cpu_comparison_summary.json').read_text())
figdir=ROOT/'figures'
figdir.mkdir(exist_ok=True)
names=summary['shortlist'] or ['R11_ee_b_0.1_1','R11_grasp_a_1.5_0']
names=list(dict.fromkeys([f'R11_{n.split("_")[1]}_control_0_0' for n in names]+names))
b=[r for r in rows if r['behavior'].startswith('branch_') and r['seed']==20006]
fig,ax=plt.subplots(figsize=(8,6),layout='constrained')
p=ROOT/'branch_world_paths.json'
if p.exists():
    for name,points in json.loads(p.read_text()).items():
        x,y,_=np.asarray(points).T
        ax.plot(x,y,label=name)
    from matplotlib.patches import Polygon
    config=json.loads((ROOT/'config.json').read_text())
    for pose in (config['table_pose'],config['destination_table_pose']):
        x,y,yaw=pose
        transform=np.array([[np.cos(yaw),np.sin(yaw)],[-np.sin(yaw),np.cos(yaw)]])
        corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*np.asarray(config['table_size'])/2
        ax.add_patch(Polygon(corners@transform+[x,y],color='gray',alpha=.2))
    ax.scatter(.15,-.275,marker='*',label='Object')
    ax.set(xlabel='World x (m)',ylabel='World y (m)',aspect='equal',title='Seed 20006, first 21 seconds')
else:
    for r in b:
        ax.plot([v['t'] for v in r['trace']],[v['ee_distance'] for v in r['trace']],label=r['behavior'])
    ax.set(xlabel='Time (s)',ylabel='EE distance (m)')
ax.legend()
fig.savefig(figdir/'branch_trajectories.png',dpi=145)
fig,axs=plt.subplots(2,1,figsize=(10,8),layout='constrained')
metric='grasp_distance' if '_grasp_' in names[-1] else 'ee_distance'
for r in b:
    t=[v['t'] for v in r['trace']]
    axs[0].plot(t,[v[metric] for v in r['trace']],label=r['behavior'])
    label=names[-1]
    values=np.asarray([v['approach'][LABELS.index(label)]+v['other'] for v in r['trace']])
    axs[1].plot(t,np.cumsum(values*.995**np.arange(len(values))),label=r['behavior'])
for ax,y in zip(axs,(metric.replace('_',' ')+' (m)','Discounted cumulative reward')):
    ax.axvline(4,color='gray',ls=':')
    ax.set(xlabel='Time (s)',ylabel=y)
    ax.legend(fontsize=8)
fig.savefig(figdir/'distance_reward_timeseries.png',dpi=145)
fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
ax.boxplot([[r['returns'][n]['prefix']['5.0'] for r in rows if r['behavior']=='random'] for n in names],showmeans=True)
ax.set(xticks=range(1,len(names)+1),xticklabels=names,ylabel='5 s discounted return')
ax.tick_params(axis='x',rotation=15)
fig.savefig(figdir/'random_exploration.png',dpi=145)
fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
fig2,ax2=plt.subplots(figsize=(10,5),layout='constrained')
for freq,item in summary['exploration'].items():
    p=ROOT/'validation'/f'exploration_{freq}'/'action_sequences.jsonl'
    x=np.array(json.loads(p.read_text().splitlines()[0])['applied_lane0'])
    ax.plot(np.arange(len(x))*.1,x[:,0],label=freq)
    lag=item['metrics']['action_lag1_within_episode']
    ax2.plot(range(5),[np.nan if z is None else z for z in lag],'-o',label=freq)
ax.set(xlabel='Time (s)',ylabel='Lane 0 forward command')
ax2.set(xlabel='Action axis',ylabel='Within-episode lag-1 correlation',xticks=range(5))
ax.legend(title='gSDE frequency, 0=Gaussian')
ax2.legend(title='gSDE frequency')
fig.savefig(figdir/'exploration_action_timeseries.png',dpi=145)
fig2.savefig(figdir/'exploration_autocorrelation.png',dpi=145)
