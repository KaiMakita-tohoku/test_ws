"""Generate review figures from actual rollout traces."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def draw_room(ax,config,goal,radius):
    for name in ('table_pose','destination_table_pose'):
        x,y,yaw=config[name]
        edge=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*np.array(config['table_size'])/2
        r=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        ax.add_patch(Polygon(edge@r.T+[x,y],fc='grey',alpha=.3))
    ax.add_patch(Circle(goal,radius,fc='none',ec='green',lw=2))
    ax.scatter(*config['object_xy'],color='chocolate',marker='s')
    ax.set_aspect('equal')
    ax.set(xlabel='world x [m]',ylabel='world y [m]')


def main():
    data=json.loads((ROOT/'reward_validation.json').read_text())
    config=json.loads((ROOT/'config.json').read_text())
    r=data['R1']; settings=r['sensors'];reward=r['reward']
    poses=np.array(json.loads((ROOT/'region.json').read_text()))
    fig,ax=plt.subplots(figsize=(8,5))
    draw_room(ax,config,reward['goal'],reward['radius'])
    ax.quiver(poses[:,0],poses[:,1],np.cos(poses[:,2]),np.sin(poses[:,2]),angles='xy',scale=18,width=.003)
    ax.autoscale()
    ax.set_title('Kinematic approach pose samples')
    fig.tight_layout();fig.savefig(ROOT/'grasp_region.png',dpi=150)
    plt.close(fig)
    names=list(r['cases'])
    x=np.arange(len(names))
    fig,ax=plt.subplots(figsize=(11,6))
    for label,shift in [('R0',-.18),('R1',.18)]:
        ax.barh(x+shift,[data[label]['cases'][n]['discounted'] for n in names],height=.34,label=label)
    ax.set_yticks(x,names);ax.axvline(0,color='k',lw=.6);ax.legend()
    ax.set_xlabel('Discounted trajectory return');fig.tight_layout()
    fig.savefig(ROOT/'reward_comparison.png',dpi=150);plt.close(fig)
    case=next(c for c in r['cases'].values() if c['end']=='success')
    series=case['trace']; sample=next((q for q in series if q['ir_break_detected']),series[len(series)//2])
    fig,(ax,near)=plt.subplots(1,2,figsize=(11,5))
    draw_room(ax,config,reward['goal'],reward['radius'])
    draw_room(near,config,reward['goal'],reward['radius'])
    pose=np.asarray(sample['base_pose']); ee=np.asarray(sample['ee_xyz'][:2]); angle=sample['ee_yaw_rad']
    def rot(v,a):
        c,s=np.cos(a),np.sin(a)
        return np.asarray(v)@np.array([[c,s],[-s,c]])
    lidar_origin=pose[:2]+rot(settings['lidar_offset'],pose[2])
    rays=np.array(sample['lidar_ranges_m'])
    directions=np.arange(len(rays))*2*np.pi/len(rays)+settings['lidar_yaw']+pose[2]
    for theta,distance in zip(directions,rays):
        p=lidar_origin+min(distance,1.7)*np.array([np.cos(theta),np.sin(theta)])
        ax.plot(*np.stack((lidar_origin,p)).T,color='tab:blue',alpha=.23)
    camera_origin=ee+rot(settings['camera_offset'],angle)
    camera_angles=angle+settings['camera_yaw']+np.array([-1.,1.])*settings['camera_fov']/2
    wedge=[camera_origin]+[camera_origin+.24*np.array([np.cos(x),np.sin(x)]) for x in camera_angles]
    near.add_patch(Polygon(wedge,fc='tab:blue',alpha=.15,label='camera FOV'))
    beam=ee+rot([[settings['ir_x'],-sample['opening_m']/2],[settings['ir_x'],sample['opening_m']/2]],angle)
    near.plot(*beam.T,color='tab:red',lw=2,label='IR beam')
    object_xy=np.asarray(sample['object_sensor_xy'])
    box=np.asarray([[-1,-1],[1,-1],[1,1],[-1,1]])*np.array(config['object_size'][:2])/2
    near.add_patch(Polygon(object_xy+rot(box,sample['object_shape_yaw_rad']),fc='chocolate',alpha=.6,label='object'))
    near.set(xlim=(ee[0]-.15,ee[0]+.2),ylim=(ee[1]-.15,ee[1]+.2))
    ax.set(xlim=(-1.8,3.7),ylim=(-2.8,.7),title='Planar LiDAR sample')
    ax.scatter(*pose[:2],color='black');near.set_title('Wrist camera and IR');near.legend(fontsize=8)
    fig.tight_layout();fig.savefig(ROOT/'sensors.png',dpi=150);plt.close(fig)
    t=[q['duration_s'] for q in series]
    fig,axs=plt.subplots(3,1,figsize=(9,6),sharex=True)
    axs[0].plot(t,[q['camera_u'] if q['camera_detected'] else np.nan for q in series],label='u')
    axs[0].plot(t,[q['camera_v'] if q['camera_detected'] else np.nan for q in series],label='v')
    axs[0].legend()
    for key in ('camera_detected','ir_break_detected','sensor_grasp'):
        axs[1].step(t,[int(q[key]) for q in series],label=key)
    axs[1].legend(fontsize=8)
    axs[2].plot(t,[q['reward'] for q in series],label='step reward')
    axs[2].plot(t,[q['discounted_return_to_go'] for q in series],label='return-to-go')
    axs[2].set_xlabel('Simulation time [s]');axs[2].legend()
    fig.tight_layout();fig.savefig(ROOT/'camera_timeseries.png',dpi=150)


if __name__=='__main__':
    main()
