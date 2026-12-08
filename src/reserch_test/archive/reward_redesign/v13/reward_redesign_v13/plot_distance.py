"""Reproduce gripper geometry and approach comparison figures."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
nb=json.loads((HERE.parent/'planar_grasp_colab_single_ppo_reward_redesign_v13.ipynb').read_text())
scope={}
for cell in nb['cells'][1:]:
    exec(''.join(cell['source']),scope)
from single_pickplace.distance import DistanceMetric
from single_pickplace.sensors import beam_positions, ir_break

cfg,sensors=scope['CONFIG'],scope['SENSORS']
torch.set_num_threads(1)
axis=np.linspace(-.18,.18,145)
x,y=np.meshgrid(axis,axis)
xy=torch.tensor(np.stack((x,y),axis=-1))
m=DistanceMetric(cfg,'D0')
half=cfg.opening/2
fingers=[(-m.tip,half,2*m.tip,cfg.finger_thickness),
         (-m.tip,-half-cfg.finger_thickness,2*m.tip,cfg.finger_thickness),
         (-m.tip-cfg.finger_thickness,-half-cfg.finger_thickness,cfg.finger_thickness,
           2*(half+cfg.finger_thickness))]
fig,axes=plt.subplots(1,3,figsize=(13,5),layout='constrained',sharex=True,sharey=True)
for ax,mode in zip(axes,('D0','D1','D2')):
    d=DistanceMetric(cfg,mode)(xy).numpy()
    im=ax.pcolormesh(x,y,d,shading='auto',cmap='viridis',vmin=0,vmax=.28)
    for xo,yo,width,height in fingers:
        ax.add_patch(Rectangle((xo,yo),width,height,facecolor='white',edgecolor='black',zorder=4))
        ax.add_patch(Rectangle((xo-m.radius,yo-m.radius),width+2*m.radius,height+2*m.radius,
                               fill=False,edgecolor='red',ls='--',zorder=3))
    ax.add_patch(Rectangle((-m.depth,-m.width),2*m.depth,2*m.width,fill=False,edgecolor='cyan',lw=1.5))
    ax.plot([m.tip+m.radius]*2,[-m.width,m.width],color='lime',lw=2)
    for beam,color in zip(beam_positions(cfg,sensors),('orange','magenta')):
        ir=ir_break(xy,torch.zeros_like(xy[...,0]),torch.full_like(xy[...,0],cfg.opening),
                    torch.tensor(cfg.object_size,dtype=xy.dtype),sensors,beam)
        ax.contour(x,y,ir,levels=[.5],colors=[color],linewidths=1)
    dy,dx=np.gradient(d)
    skip=np.s_[4::12,4::12]
    ax.quiver(x[skip],y[skip],-dx[skip],-dy[skip],color='white',alpha=.55)
    ax.set(title=mode,xlabel='Gripper x (m), front +',aspect='equal')
axes[0].set_ylabel('Gripper y (m)')
fig.colorbar(im,ax=axes,label='Distance (m)')
fig.suptitle('Red: inflated fingers · green: entry gate · cyan: target · orange/magenta: IR · arrows: distance descent')
fig.savefig(HERE/'distance_heatmap.png',dpi=155)
plt.close(fig)

if (HERE/'matched_probes.json').is_file():
    rows=json.loads((HERE/'matched_probes.json').read_text())
    labels=[r['behavior'] for r in rows]
    modes=('D0','D1','D2')
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained',sharey=True)
    pos=np.arange(len(rows))
    for ax,key in zip(axes,('discounted','raw')):
        for i,mode in enumerate(modes):
            ax.barh(pos+(i-1)*.25,[r[mode][key] for r in rows],height=.23,label=mode)
        ax.set(yticks=pos,yticklabels=labels,xlabel=key+' return')
    axes[0].legend()
    fig.savefig(HERE/'stop_orbit_approach.png',dpi=140)
    plt.close(fig)

if (HERE/'v12_extension_analysis.json').is_file() and (HERE/'matched_probes.json').is_file():
    rescores=json.loads((HERE/'v12_extension_analysis.json').read_text())['v12_replay_rescored']
    orbit=next(r for r in rescores if r['seed']==20000 and r['checkpoint']==65536 and r['deterministic'])
    if 'prefix_5s' in orbit:
        stop=next(r for r in rows if r['behavior']=='stop')
        reach=next(r for r in rows if r['behavior']=='reach')
        fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
        for j,mode in enumerate(modes):
            ax.bar(np.arange(3)+.25*(j-1),
                   [stop[mode]['prefix']['5.0'],orbit['prefix_5s'][mode],reach[mode]['prefix']['5.0']],
                   width=.25,label=mode)
        ax.set(xticks=np.arange(3),xticklabels=['Stop','V12-D orbit replay*','Reach probe'],
               ylabel='Discounted 5 s return', title='Common initial seed 20000')
        ax.text(.01,.98,'*Control-step rescore; probes use native physics substeps.',
                transform=ax.transAxes,va='top',fontsize=8)
        ax.legend(loc='lower right')
        fig.savefig(HERE/'stop_orbit_approach_overlay.png',dpi=145)
        plt.close(fig)
