import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
modes=('R2','R3','R3-stop','R3-ee')
fig,axs=plt.subplots(1,2,figsize=(11,4))
for mode in modes:
    unsafe=json.loads((ROOT/f'exploration_{mode}.json').read_text())[mode]
    safe=json.loads((ROOT/f'braked_{mode}.json').read_text())[mode]
    time=np.array([5,10,20,50])/10
    axs[0].plot(time,[v['mean'] for _,v in sorted(safe['reach']['horizons'].items(),key=lambda i:int(i[0]))],
                'o-',label=f'{mode} approach')
    axs[0].plot(time,[v['mean'] for _,v in sorted(unsafe['stop']['horizons'].items(),key=lambda i:int(i[0]))],
                ':',label=f'{mode} stop')
    metrics=unsafe['random']['components']
    x=np.arange(4)+(modes.index(mode)-1.5)*.18
    axs[1].bar(x,[metrics[k]['positive'] for k in ('base','ee','orientation','insertion')],width=.17,label=mode)
    axs[1].bar(x,[metrics[k]['negative'] for k in ('base','ee','orientation','insertion')],width=.17)
axs[0].set(xlabel='s',ylabel='Mean discounted return',title='Normal A, matched 20 seeds')
axs[1].set(xticks=range(4),xticklabels=('Base','EE','Orientation','Insertion'),title='Random actions: positive / negative totals')
for ax in axs:ax.legend(fontsize=7);ax.axhline(0,color='black',lw=.5)
fig.tight_layout();fig.savefig(ROOT/'exploration_comparison.png',dpi=160)
