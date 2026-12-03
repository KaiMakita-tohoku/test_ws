"""Render the matched reward and collision trajectory figures."""
import gzip
import json
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
from check import ROOT

def rotation(a):
    return np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])

fig,axes=plt.subplots(1,2,figsize=(12,6),layout='constrained')
for ax,mode in zip(axes,('R7b','R7c')):
    with gzip.open(ROOT/f'v7_collision_{mode}.json.gz','rt') as stream:
        data=json.load(stream)
    m=data['map']
    for center,yaw,half in zip(m['table_centers'],m['table_yaws'],m['table_half']):
        corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*half
        ax.add_patch(Polygon(corners@rotation(yaw)+center,color='gray',alpha=.25))
    for rows in data['traces']:
        path=np.array([r['pose'] for r in rows])
        ee=np.array([r['ee_xyz'] for r in rows])
        ax.plot(*path[:,:2].T,color='tab:blue',alpha=.18)
        ax.plot(*ee[:,:2].T,color='tab:orange',alpha=.18)
    witness=data['traces'][0]
    end=witness[-1]['pose']
    for footprint in m['footprints']:
        ax.add_patch(Polygon(np.array(footprint)@rotation(end[2])+end[:2],fill=False,edgecolor='black'))
    ax.plot(*np.array([r['pose'][:2] for r in witness]).T,color='tab:blue',label='Base (first seed)')
    ax.plot(*np.array([r['ee_xyz'][:2] for r in witness]).T,color='tab:orange',label='EE (first seed)')
    ax.scatter(*m['object_xy'],marker='*',color='red',label='Object')
    ax.set(title=mode,aspect='equal',xlabel='x (m)',ylabel='y (m)')
    ax.autoscale_view()
    ax.legend()
fig.savefig(ROOT/'planar_trajectories.png',dpi=160)

rows=json.loads((ROOT/'reward_validation.json').read_text())
selection=json.loads((ROOT/'cpu_comparison_summary.json').read_text())['selected'] or [.12,5.]
distance,weight=selection
keys=('R7c','R8a',f'R8b:{distance}:{weight:g}',f'R8c:{distance}:{weight:g}')
behaviors=('stop','ee_only','reach','direct_fast','direct_slow','direct_late','avoid','high_tangent','low_tangent')
fig,axes=plt.subplots(2,1,figsize=(12,9),layout='constrained')
for i,key in enumerate(keys):
    group=lambda behavior:[r['returns'][key] for r in rows if r['behavior']==behavior]
    axes[0].bar(np.arange(len(behaviors))+(i-1.5)*.19,
                [mean(r['full'] for r in group(b)) for b in behaviors],.19,label=key)
    axes[1].plot((.5,1.,2.,5.),[mean(r['prefix'][str(t)] for r in group('reach')) for t in (.5,1.,2.,5.)],'-o',label=key)
axes[0].set(xticks=range(len(behaviors)),xticklabels=behaviors,ylabel='Episode return')
axes[0].tick_params(axis='x',rotation=25)
axes[1].set(xlabel='Prefix (s)',ylabel='Safe approach return')
for ax in axes:
    ax.legend()
fig.savefig(ROOT/'reward_comparison.png',dpi=160)
