import json
from collections import defaultdict
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from check import ROOT

figures=ROOT/'figures'
figures.mkdir(exist_ok=True)
fig,axes=plt.subplots(5,1,figsize=(9,10),layout='constrained',sharex=True)
lagfig,lagax=plt.subplots(figsize=(9,4),layout='constrained')
for name in ('V12-A','V12-B','V12-C','V12-D'):
    p=ROOT/'validation'/name
    action=np.asarray(json.loads((p/'action_sequences.jsonl').read_text().splitlines()[0])['applied_lane0'])
    for i,ax in enumerate(axes):
        ax.plot(np.arange(len(action))*.1,action[:,i],marker='.',label=name)
        ax.set(ylabel=f'Action {i+1}')
    lag=json.loads((p/'value_advantage.jsonl').read_text().splitlines()[0])['action_lag1_within_episode']
    lagax.plot(np.arange(1,6),lag,'-o',label=name)
axes[0].legend(ncol=4)
axes[-1].set(xlabel='Time (s), first rollout, lane 0')
lagax.set(xticks=range(1,6),ylabel='Within-episode lag-1 correlation',xlabel='Action axis')
lagax.legend()
fig.savefig(figures/'exploration_action_timeseries.png',dpi=145)
lagfig.savefig(figures/'exploration_autocorrelation.png',dpi=145)
data=json.loads((ROOT/'reward_validation.json').read_text())
labels=('R11_grasp_control_0_0','R11_grasp_b_0.2_0.5')
groups=defaultdict(list)
for row in data['records']:
    groups[row['branch']].append(row)
fig,axs=plt.subplots(2,1,figsize=(10,8),layout='constrained')
names=list(groups)
for i,label in enumerate(labels):
    values=[[r['returns'][label]['full'] for r in groups[group]] for group in names]
    axs[0].bar(np.arange(len(names))+(i-.5)*.33,[mean(v) for v in values],.33,label='Reward '+('A','B')[i])
axs[0].set(xticks=range(len(names)),xticklabels=[n.removeprefix('branch_') for n in names],ylabel='Full discounted return')
axs[0].legend()
for i,b in enumerate(('branch_leave','branch_bounds','branch_short')):
    pairs=data['comparisons'][b][labels[1]]['pairs']
    axs[1].scatter([r['seed'] for r in pairs],[r['delta'] for r in pairs],label=b)
axs[1].axhline(0,color='gray')
axs[1].set(xlabel='Evaluation seed',ylabel='Reward B: continue minus branch')
axs[1].legend()
fig.savefig(figures/'branch_reward_comparison.png',dpi=145)
