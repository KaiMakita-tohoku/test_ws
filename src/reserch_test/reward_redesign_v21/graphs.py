"""Diagnostics for fixed-trajectory search and historical stopping."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from common import BASE, read
from reward import FEATURES


def figures(root):
    out=root/'figures'
    out.mkdir(exist_ok=True)
    audit=read(root/'audit.json')
    fig,axes=plt.subplots(1,3,figsize=(12,3))
    for name,record in audit.items():
        evaluations=record['evaluations']
        for ax,key,label in zip(axes,('base_speed','ee_min','stop_fraction'),
                                ('Mean base speed (m/s)','Minimum EE distance (m)','Stopped fraction')):
            points=sorted((int(k),r[key]) for k,r in evaluations.items() if k.isdigit())
            ax.plot(*zip(*points),'.-',label=name)
            ax.set(xlabel='Training transitions',ylabel=label)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out/'v20_stopping.png')
    plt.close(fig)

    hardware=read(root/'benchmark.json')['environment']
    fig,axes=plt.subplots(1,2,figsize=(8,3))
    axes[0].plot([row['envs'] for row in hardware],[row['rate'] for row in hardware],'.-')
    axes[0].set(xlabel='Parallel environments',ylabel='Transitions per second')
    axes[1].plot([row['envs'] for row in hardware],
                 [row.get('profile',{}).get('cpu_arm_s',0.)/row['seconds'] for row in hardware],'.-')
    axes[1].set(xlabel='Parallel environments',ylabel='Arm processing / wall time')
    fig.tight_layout()
    fig.savefig(out/'cpu_performance.png')
    plt.close(fig)

    data=read(root/'datasets'/'v21_weights_pareto.json')
    controls=data['comparison']
    selected=controls[:1]+data['candidates']
    labels=['R20-1']+[f"Trial {r['trial']}" for r in selected[1:]]
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for n,split in enumerate(('optimization','validation')):
        axes[0].bar(np.arange(len(selected))+(n-.5)*.34,
                    [r[split]['exploration']['mean'] for r in selected],.32,label=split)
    axes[0].set_xticks(range(len(labels)),labels,rotation=25)
    axes[0].set_ylabel('Paired exploration minus stop')
    axes[0].legend()
    for k,r in enumerate(selected):
        axes[1].scatter(r['weights']['distance'],r['weights']['safety'],label=labels[k])
    axes[1].set(xscale='log',xlabel='Distance weight',ylabel='Safety cost')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out/'selected_weights.png')
    plt.close(fig)

    learning=list((root/'integration_vendored'/'checkpoints').glob('**/learning.jsonl'))
    if learning:
        fig,axes=plt.subplots(1,3,figsize=(11,3))
        for path in learning:
            records=[json.loads(line) for line in path.read_text().splitlines()]
            steps=[r['steps'] for r in records]
            for ax,serie,label in zip(axes,
                  ([r['hardware']['cpu_percent'] for r in records],
                   [r['hardware']['ram_used_bytes']/2**30 for r in records],
                   [r['transitions_per_second'] for r in records]),
                  ('CPU utilization (%)','System RAM used (GiB)','Training transitions / s')):
                ax.plot(steps,serie,'.-',label=path.parent.name)
                ax.set(xlabel='Training transitions',ylabel=label)
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(out/'ppo_cpu_monitoring.png')
        plt.close(fig)

    dataset=read(root/'datasets'/'dataset.json')
    matrix=np.load(root/'datasets'/'features.npz')['discounted']
    rows=dataset['records']
    subset=np.array([i for i,r in enumerate(rows) if r['split']=='optimization'
                     and r['kind'] in ('safe_approach','initial_stop','early_collision')])
    fig,ax=plt.subplots(figsize=(10,4))
    for offset,kind in enumerate(('safe_approach','initial_stop','early_collision')):
        data=matrix[[i for i in subset if rows[i]['kind']==kind]].mean(axis=0)
        ax.bar(np.arange(len(FEATURES))+(offset-1)*.23,
               data*np.array([BASE.get(key,1.) for key in FEATURES]),.22,label=kind)
    ax.set_xticks(range(len(FEATURES)),FEATURES,rotation=40,ha='right')
    ax.set_ylabel('R20-1 discounted component')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/'baseline_components.png')
    plt.close(fig)


if __name__=='__main__':
    figures(Path(sys.argv[1]))
