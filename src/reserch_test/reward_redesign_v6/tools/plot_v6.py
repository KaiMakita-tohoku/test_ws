"""Plot matched reward validation and checkpoint replay results."""
from collections import defaultdict
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from check import ROOT

rows=json.loads((ROOT/'reward_validation.json').read_text())
groups=defaultdict(list)
for row in rows:
    groups[row['behavior']].append(row)
keys=list(groups)
fig,axes=plt.subplots(4,1,figsize=(12,15),layout='constrained')
for index,(condition,label) in enumerate((('base','R6a'),('discounted_0.5','R6b'),('time_20','R6c'))):
    axes[0].bar(np.arange(len(keys))+(index-1)*.24,
                [np.mean([r['returns']['0.995'][condition]['discounted'] for r in groups[k]]) for k in keys],
                width=.24,label=label)
axes[0].set(xticks=range(len(keys)),xticklabels=keys,ylabel='Full discounted return')
axes[0].tick_params(axis='x',rotation=40)
axes[0].legend()
for k in ('stop','reach','high_ee','direct_fast','direct_slow','cycle','away'):
    if k in groups:
        axes[1].plot((.5,1,2,5),[np.mean([r['returns']['0.995']['prefix'][str(t)] for r in groups[k]])
                                 for t in (.5,1.,2.,5.)],'-o',label=k)
axes[1].set(xlabel='Prefix (s)',ylabel='Discounted R6a return')
axes[1].legend()
for mode in ('R4a','R5a','R5b','R5c'):
    saved=json.loads((ROOT/f'v5_replay_{mode}_summary.json').read_text())
    axes[2].plot((.99,.995,.999),[np.mean([r['discounted'][str(g)] for r in saved])
                                for g in (.99,.995,.999)],'-o',label=mode)
axes[2].set(xlabel='Rescoring gamma',ylabel='v5 replay mean return')
axes[2].legend()
parts=('base','ee','velocity','clearance','time','stall','terminal')
drives=[k for k in ('stop','reach','direct_fast','direct_slow','direct_late','cycle') if k in groups]
for index,part in enumerate(parts):
    axes[3].bar(np.arange(len(drives))+(index-3)*.12,
                [np.mean([r['discounted_parts'][part] for r in groups[k]]) for k in drives],
                width=.12,label=part)
axes[3].set(xticks=range(len(drives)),xticklabels=drives,ylabel='Discounted component (gamma=.995)')
axes[3].legend(ncol=4)
fig.savefig(ROOT/'reward_comparison.png',dpi=150)
