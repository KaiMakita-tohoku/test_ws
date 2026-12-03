import gzip
import json
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon,Rectangle
import numpy as np
from check import ROOT

modes=('R8a','R8b','R8c')
fig,axes=plt.subplots(1,3,figsize=(14,5),layout='constrained')
local,loc_axes=plt.subplots(1,3,figsize=(13,5),layout='constrained')
pocket=json.loads((ROOT/'geometry_probe.json').read_text())['pocket']
def rotate(yaw):
    return np.array([[np.cos(yaw),np.sin(yaw)],[-np.sin(yaw),np.cos(yaw)]])
for ax,la,mode in zip(axes,loc_axes,modes):
    with gzip.open(ROOT/f'v8_collision_{mode}.json.gz','rt') as stream:
        d=json.load(stream)
    m=d['map']
    for center,yaw,half in zip(m['table_centers'],m['table_yaws'],m['table_half']):
        corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*half
        ax.add_patch(Polygon(corners@rotate(yaw)+center,color='gray',alpha=.25))
    for trace in d['traces']:
        ax.plot(*np.asarray([r['pose'][:2] for r in trace]).T,color='tab:blue',alpha=.18)
        ax.plot(*np.asarray([r['ee_xyz'][:2] for r in trace]).T,color='tab:orange',alpha=.18)
        rel=np.asarray([r['grasp_relative_xy'] for r in trace])
        la.plot(*rel.T,color='gray',alpha=.15)
        nearest=min(trace,key=lambda r:r['ee_distance_m'])
        la.scatter(*nearest['grasp_relative_xy'],s=18,color='tab:red',alpha=.75)
    witness=d['traces'][0]
    end=witness[-1]['pose']
    for row in witness[::max(1,len(witness)//9)]:
        arm=np.asarray(row['arm_world'])
        ax.plot(*arm[:,:2].T,color='tab:green',alpha=.35)
    for shape in m['footprints']:
        ax.add_patch(Polygon(np.asarray(shape)@rotate(end[2])+end[:2],fill=False,edgecolor='black'))
    ax.scatter(*m['object_xy'],marker='*',color='red')
    ax.set(title=mode,aspect='equal',xlabel='World x (m)',ylabel='World y (m)')
    ax.autoscale_view()
    lo,hi,w=pocket
    la.add_patch(Rectangle((lo,-w),hi-lo,2*w,color='green',alpha=.5))
    la.axhline(0,color='black',linewidth=.4)
    la.axvline(0,color='black',linewidth=.4)
    la.set(title=mode,xlabel='Forward x_g (m)',ylabel='Lateral y_g (m)',xlim=(-.7,.9),ylim=(-.8,.8),aspect='equal')
fig.savefig(ROOT/'planar_trajectories.png',dpi=150)
local.savefig(ROOT/'gripper_object_distribution.png',dpi=150)
rows=json.loads((ROOT/'reward_validation.json').read_text())
receipt=json.loads((ROOT/'cpu_comparison_summary.json').read_text())
keys=list(dict.fromkeys(('R8c','R9a',*receipt['shortlist'],'R9c_entry_07')))
behaviors=('stop','ee_only','reach','direct_fast','direct_slow','direct_late','avoid')
fig,axs=plt.subplots(2,1,figsize=(11,8),layout='constrained')
for i,mode in enumerate(keys):
    def data(behavior):
        return [r['returns'][mode] for r in rows if r['behavior']==behavior]
    axs[0].bar(np.arange(len(behaviors))+(i-(len(keys)-1)/2)*.14,[mean(r['full'] for r in data(b)) for b in behaviors],.14,label=mode)
    axs[1].plot((.5,1,2,5),[mean(r['prefix'][str(t)] for r in data('reach')) for t in (.5,1.,2.,5.)],'-o',label=mode)
axs[0].set(xticks=range(len(behaviors)),xticklabels=behaviors,ylabel='Full discounted return')
axs[1].set(xlabel='Prefix (s)',ylabel='Safe approach discounted return')
for ax in axs: ax.legend()
fig.savefig(ROOT/'reward_comparison.png',dpi=150)
