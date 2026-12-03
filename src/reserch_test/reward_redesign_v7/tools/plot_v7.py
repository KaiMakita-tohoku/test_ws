"""Matched reward ranking and stationary clearance breakdown."""
import json
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from check import ROOT

rows=json.loads((ROOT/'reward_validation.json').read_text())
summary=json.loads((ROOT/'cpu_comparison_summary.json').read_text())
behaviors=('stop','reach','near_stop','direct_fast','direct_slow','direct_late','avoid','goal','slow_goal','hold_stop')
modes=list(rows[0]['returns'])
fig,ax=plt.subplots(3,1,figsize=(12,11),layout='constrained')
for i,mode in enumerate(modes):
    ax[0].bar(np.arange(len(behaviors))+(i-2)*.16,
              [summary['by_behavior'][b]['mean_returns'][mode] for b in behaviors],.16,label=mode)
ax[0].set(xticks=range(len(behaviors)),xticklabels=behaviors,ylabel='Full discounted return')
ax[0].tick_params(axis='x',rotation=24)
ax[0].legend()
trace=np.array(next(r['clearance_trace'] for r in rows if r['behavior']=='reach' and r['seed']==20000))
for i,label in ((4,'Legacy static'),(5,'Legacy linear'),(6,'Legacy angular')):
    ax[1].plot(trace[:,0],trace[:,i],label=label)
ax[1].plot(trace[:,0],trace[:,7:9].sum(-1),label='R7c motion')
ax[1].set(xlabel='Episode time (s), seed 20000',ylabel='Cost per control step')
ax[1].legend()
for mode in modes:
    ax[2].plot([.5,1.,2.,5.],
               [mean(r['returns'][mode]['prefix'][str(t)] for r in rows if r['behavior']=='reach')
                for t in (.5,1.,2.,5.)],'-o',label=mode)
ax[2].set(xlabel='Prefix (s)',ylabel='Safe approach discounted return')
ax[2].legend()
fig.savefig(ROOT/'reward_comparison.png',dpi=150)
