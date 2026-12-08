"""Gripper-local diagnostic sections at specified object yaw and aperture."""
from dataclasses import replace
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
nb = HERE.parent/'planar_grasp_colab_single_ppo_reward_redesign_v12_d_extension.ipynb'
scope = {}
exec(''.join(json.loads(nb.read_text())['cells'][1]['source']),scope)
exec((HERE/'cell.py').read_text(),scope)
from single_pickplace.grasp_progress import bounds, grasp_distance
from single_pickplace.rl.planar_grasp.fingers import boxes, cavity, polygon, audit, polygons_overlap
from single_pickplace.sensors import ir_break, beam_positions

config, sensors = scope['CONFIG'], scope['SENSORS']
torch.set_num_threads(1)
x = np.linspace(-.15,.17,181)
y = np.linspace(-.12,.12,151)
xx, yy = np.meshgrid(x,y)
grid = np.stack((xx,yy),axis=-1)
fig, axes = plt.subplots(2,3,figsize=(14,8),layout='constrained')
image = None
for index, ax in enumerate(axes.flat):
    size = tuple(config.object_size) if index<3 else tuple(v*.75 for v in config.object_size)
    cfg = replace(config,object_size=size)
    opening = cfg.opening if index%3!=1 else cfg.opening*.60
    yaw = np.pi/4 if index%3==2 else 0.
    space = torch.tensor(grid)
    distance = grasp_distance(space,bounds(cfg)).numpy()
    image = ax.pcolormesh(xx,yy,distance,shading='nearest',cmap='viridis',vmin=0,vmax=.18)
    shape = polygon(cfg,(0.,0.),yaw)
    hulls = boxes(cfg,opening)
    penetration = np.zeros(xx.shape,dtype=bool)
    for finger in hulls.values():
        xmin,ymin = finger.min(0)-shape.max(0)
        xmax,ymax = finger.max(0)-shape.min(0)
        for i,j in zip(*np.nonzero((xx>xmin)&(xx<xmax)&(yy>ymin)&(yy<ymax))):
            penetration[i,j] |= polygons_overlap(shape+grid[i,j],finger)
        ax.add_patch(Polygon(finger,facecolor='white',edgecolor='black',zorder=5))
    ax.add_patch(Polygon(cavity(cfg,opening),fill=False,edgecolor='white',linestyle='--',zorder=5))
    # Full containment is a static candidate. Entry, closure and speed are temporal.
    low, high = shape.min(0),shape.max(0)
    full = ((xx+low[0]>=-cfg.finger_length/2)&(xx+high[0]<=cfg.finger_length/2)&
            (yy+low[1]>=-opening/2)&(yy+high[1]<=opening/2))
    front = ((abs(xx-(cfg.finger_length/2-low[0]))<(x[1]-x[0]))&
             (yy+low[1]>=-opening/2)&(yy+high[1]<=opening/2))
    for mask,color in [(penetration,'red'),(full,'cyan'),(front,'lime')]:
        if mask.any(): ax.contour(xx,yy,mask,levels=[.5],colors=[color],linewidths=1.2)
    for beam,color in zip(beam_positions(cfg,sensors),('orange','magenta')):
        mask = ir_break(space,torch.full(xx.shape,yaw),torch.full(xx.shape,opening),
                        torch.tensor(size,dtype=space.dtype),sensors,beam)
        if mask.any(): ax.contour(xx,yy,mask,levels=[.5],colors=[color],linewidths=1.)
    ax.set(title=f'Object {size[0]*1000:.1f} × {size[1]*1000:.1f} mm | gap {opening*1000:.0f} mm | yaw {np.degrees(yaw):.0f}°',
           xlabel='gripper x (m), front +',ylabel='gripper y (m)',aspect='equal')
fig.colorbar(image,ax=axes,label='V12 grasp distance (m)')
fig.suptitle('White: gripper/cavity · red: overlap · green: front crossing · cyan: containment · orange/magenta: IR')
fig.savefig(HERE/'grasp_distance_heatmap.png',dpi=140)

cases = {
    'front':((.12,0),0,(0,0),0),
    'side':((0,.12),0,(0,0),0),
    'rear':((-.12,0),0,(0,0),0),
    'finger_blocked':((.12,.047),0,(0,.047),0),
    'rotating_front':((.12,0),np.pi/4,(0,0),0),
}
results = {}
for name,(start,angle,end,end_angle) in cases.items():
    entry, interference = audit(config,start,angle,end,end_angle,config.opening,False)
    distances = grasp_distance(torch.tensor([start,end]),bounds(config))
    results[name]=dict(start_m=float(distances[0]),end_m=float(distances[1]),
                       normal_entry=entry,interference=interference)
(HERE/'geometry_cases.json').write_text(json.dumps(results,indent=2,default=lambda x:x.item()))
