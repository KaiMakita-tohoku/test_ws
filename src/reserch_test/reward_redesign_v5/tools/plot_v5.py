"""Create comparison figures from the saved CPU probes."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[1]
modes=('R4a','R5a','R5b','R5c')
data={m:json.loads((root/f'validation_{m}.json').read_text())[m] for m in modes}
keys=list(data['R4a'])
fig,ax=plt.subplots(figsize=(10,7))
for i,m in enumerate(modes):
    ax.barh(np.arange(len(keys))+(i-1.5)*.19,[data[m][k]['horizons']['50']['mean'] for k in keys],
        height=.18,label=m)
ax.set_yticks(range(len(keys)),keys)
ax.axvline(0,color='black',lw=.6)
ax.set_xlabel('Mean discounted return at 5 s (20 matched seeds)')
ax.legend()
fig.tight_layout()
fig.savefig(root/'behavior_comparison.png',dpi=150)

terms=('base','ee','clearance','prediction','time','stall','terminal')
fig,axes=plt.subplots(1,2,figsize=(12,4))
for ax,behavior in zip(axes,('reach','random')):
    for i,m in enumerate(modes):
        rows=data[m][behavior]['components']
        x=np.arange(len(terms))+(i-1.5)*.19
        ax.bar(x,[rows[k]['positive']/20 for k in terms],width=.18,label=m)
        ax.bar(x,[rows[k]['negative']/20 for k in terms],width=.18)
    ax.axhline(0,color='black',lw=.6)
    ax.set(xticks=range(len(terms)),xticklabels=terms,title=behavior)
    ax.tick_params(axis='x',labelrotation=30)
    ax.legend(fontsize=8)
axes[0].set_ylabel('Undiscounted component mean, signs separated')
fig.tight_layout()
fig.savefig(root/'reward_components.png',dpi=150)
