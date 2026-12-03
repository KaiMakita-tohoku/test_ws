"""Optional T1/T2 plotting; computation never imports Matplotlib."""
from pathlib import Path
import numpy as np
from ..manipulator_environment import rotation


def draw_scene(ax,scene,config):
    from matplotlib.patches import Polygon
    if scene.table_enabled:ax.add_patch(Polygon(scene.table.polygon(),color='#c6ad86',alpha=.7,label='table'))
    ax.add_patch(Polygon(scene.object.polygon(),color='#df8c30',label='object'))
    origin=np.array(config.line_pose[:2]);R=rotation(config.line_pose[2])
    ends=np.array([[config.s_bounds[0],0],[config.s_bounds[1],0]])@R.T+origin
    ax.plot(ends[:,0],ends[:,1],'g--',label='target line (+s)')
    section=np.array([[config.pass_s,-.7],[config.pass_s,.7]])@R.T+origin
    ax.plot(section[:,0],section[:,1],'m:',label='passage section')
    marker=origin+R@np.array([config.pass_s,0.])
    ax.arrow(*marker,*(R@np.array([.25,0.])),width=.008,color='green')
    ax.set(xlabel='world x [m]',ylabel='world y [m]',aspect='equal')


def plot_paths(config,scene,trajectories,output,show=False):
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    import matplotlib
    if not show:matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,6));draw_scene(ax,scene,config)
    for i,trajectory in enumerate(trajectories):
        a=trajectory.samples;metric=trajectory.metadata['episode']
        ax.plot(a[:,1],a[:,2],label=f'{i}: {metric["outcome"]}')
        ix=np.linspace(0,len(a)-1,min(12,len(a)),dtype=int)
        ax.quiver(a[ix,1],a[ix,2],np.cos(a[ix,3]),np.sin(a[ix,3]),angles='xy',scale_units='xy',scale=9)
    ax.legend(fontsize=8);ax.grid();fig.tight_layout();fig.savefig(output,dpi=150)
    if show:plt.show()
    plt.close(fig)


def plot_trace(trajectory,output):
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=trajectory.metadata['passage_trace'];t=[r['t'] for r in rows]
    keys=('distance_to_section_m','lateral_error_m','yaw_error_rad','v','omega')
    fig,axes=plt.subplots(5,1,sharex=True,figsize=(10,10))
    for ax,key in zip(axes,keys):
        ax.plot(t,[r[key] for r in rows]);ax.set_ylabel(key);ax.grid()
        if trajectory.metadata.get('pass_event'):
            ax.axvline(trajectory.metadata['pass_event']['time_s'],color='purple',linestyle=':')
    axes[-1].set_xlabel('time [s]');fig.tight_layout();fig.savefig(output,dpi=150);plt.close(fig)


def render_core(env):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    if env._figure is None:env._figure,env._axes=plt.subplots(figsize=(10,6))
    ax=env._axes;ax.clear();core=env.core
    draw_scene(ax,core.scene,core.config)
    for name,polygon in core.robot.collision_footprints().items():
        ax.add_patch(Polygon(polygon,alpha=.7,label=name))
    a=np.array(core.pose_history);ax.plot(a[:,0],a[:,1],'b-')
    from .lidar_observation import RAY_ANGLES
    scan=core.sensor_scan();pose=core.drive.base_pose;angles=pose[2]+RAY_ANGLES
    hits=pose[:2]+scan.ranges[:,None]*np.column_stack([np.cos(angles),np.sin(angles)])
    valid=scan.ranges<5.;ax.scatter(hits[valid,0],hits[valid,1],s=6,color='magenta')
    ax.set_title(f'{core.config.task}: {core.drive.time:.2f}s {core.last_info["reason"]}')
    ax.legend(fontsize=7);env._figure.canvas.draw()
    if env.render_mode=='rgb_array':return np.asarray(env._figure.canvas.buffer_rgba())[:,:,:3].copy()
    plt.show(block=False);plt.pause(.001)


def save_trace(trajectory,path):
    import csv
    rows=trajectory.metadata['passage_trace'];fields=list(dict.fromkeys(k for r in rows for k in r))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
