"""Plots for the reproducible CPU smoke and replay diagnostics."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from report import save,read,HERE

def draw(root):
    fig,axes=plt.subplots(2,2,figsize=(9,6))
    for name in ('V17-B','V17-C','V17-D'):
        folder=root/name
        rows=[json.loads(line) for line in (folder/'sac_updates.jsonl').read_text().splitlines()]
        x=[r['update'] for r in rows]
        axes[0,0].plot(x,[r['alpha'] for r in rows],label=name)
        axes[0,1].plot(x,[r['multiplier'] for r in rows],label=name)
        axes[1,0].plot(x,[r['reward_q']['mean'] for r in rows],label=name)
        if name!='V17-B':
            axes[1,1].plot(x,[r['cost_q']['mean'] for r in rows],label=name)
    for ax,label in zip(axes.flat,('Entropy temperature','Multiplier','Reward Q','Cost Q')):
        ax.set(xlabel='Gradient update',title=label);ax.legend(fontsize=7)
    save(fig,'sac_cpu_updates')

    rows=[json.loads(line) for line in (root/'V17-D'/'sac_updates.jsonl').read_text().splitlines()]
    fig,axes=plt.subplots(2,2,figsize=(9,6))
    x=[r['update'] for r in rows]
    for ax,key in zip(axes.flat,('reward_td','cost_td','priority_quantiles','weight')):
        if key=='weight':
            ax.plot(x,[r[key]['mean'] for r in rows],label='Mean')
            ax.plot(x,[r[key]['min'] for r in rows],label='Min')
        else:
            arr=np.array([r[key] if key=='priority_quantiles' else r[key]['quantiles'] for r in rows])
            median=1 if key=='priority_quantiles' else 2
            lower=0 if key=='priority_quantiles' else 1
            upper=2 if key=='priority_quantiles' else 3
            ax.fill_between(x,arr[:,lower],arr[:,upper],alpha=.2)
            ax.plot(x,arr[:,median],label='Median')
        ax.set(xlabel='Gradient update',title=key.replace('_',' '));ax.legend()
    save(fig,'per_cpu_updates')

    fig,ax=plt.subplots()
    data=read(HERE/'per_priority_diagnostic.json')
    ix=np.arange(len(data))
    for off,k in ((-.18,'intermediate'),(.18,'terminal_violation')):
        ax.bar(ix+off,[v[k] for v in data.values()],width=.34,label=k)
    ax.set(xticks=ix,xticklabels=list(data),ylabel='Replay probability')
    ax.legend()
    save(fig,'priority_event_mixture')

    fig,ax=plt.subplots(figsize=(10,4))
    ax.axis('off')
    nodes=[(.09,.68,'Simulation'),(.31,.68,'PPO rollout\nfinite reuse'),(.56,.68,'Reward/Cost V'),(.84,.68,'PPO Actor'),
           (.09,.22,'Simulation'),(.31,.22,'Replay\nUniform or PER'),(.56,.22,'Reward/Cost Q\nTarget networks'),(.84,.22,'SAC Actor\nUniform states')]
    for x,y,label in nodes:
        ax.text(x,y,label,ha='center',va='center',bbox=dict(boxstyle='round',fc='#eaf1fb'))
    for y in (.22,.68):
        for x0,x1 in ((.16,.23),(.40,.47),(.67,.75)):
            ax.annotate('',(x1,y),(x0,y),arrowprops=dict(arrowstyle='->'))
    save(fig,'learning_structure')

if __name__=='__main__':
    import sys
    draw(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'smoke_logs')
