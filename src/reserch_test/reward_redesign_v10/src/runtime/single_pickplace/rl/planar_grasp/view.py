"""Top-down plots/MP4 from recorded states, never advances the environment."""
from pathlib import Path
import numpy as np


def draw(ax,env,row):
    from matplotlib.patches import Polygon,Wedge
    from .fingers import boxes
    from .camera import observe
    from ...manipulator_environment import rotation
    c=env.c;ax.clear()
    for i,table in enumerate(env.tables):
        ax.add_patch(Polygon(table.polygon(),color='tan' if i==0 else 'mediumpurple',alpha=.45,label='pickup table' if i==0 else 'destination table'))
    from ...manipulator_environment import Box2D
    object_pose=row.get('object_pose_world',env.scene.object.pose)
    ax.add_patch(Polygon(Box2D(tuple(object_pose),tuple(c.object_size[:2])).polygon(),color='orange',label='object 40x40x90 mm'))
    # Existing URDF-derived body and wheel footprints at the recorded root pose.
    old_pose=env.robot.base_pose.copy();old_joints=env.robot.joint_values.copy()
    env.robot.set_state(row['base'],old_joints)
    for name,poly in env.robot.collision_footprints().items():
        ax.add_patch(Polygon(poly,facecolor='red' if name in row['collision_parts'] else '#416788',alpha=.65,edgecolor='black'))
    env.robot.set_state(old_pose,old_joints)
    points=np.array(row['arm_points']);ax.plot(points[:,0],points[:,1],'-o',color='slategrey',lw=3,ms=4,label='arm joints / links')
    ee=np.array(row['ee'][:2]);r=rotation(row['yaw']);width=row['opening']
    for part,shape in boxes(c,width).items():
        ax.add_patch(Polygon(shape@r.T+ee,color='green' if row['gripper']=='HOLD' else 'black',alpha=.8))
    tip=c.finger_length/2
    mouth=np.array([[tip,-width/2],[tip,width/2]])@r.T+ee
    ax.plot(*mouth.T,color='limegreen',lw=3,label='front entry mouth')
    approach=np.array([[tip,-width/2],[tip+.035,-width/2],[tip+.035,width/2],[tip,width/2]])@r.T+ee
    ax.add_patch(Polygon(approach,color='limegreen',alpha=.12))
    camera=row.get('camera') or observe(c,ee,row['yaw'],c.object_xy,c.object_yaw).to_dict()
    origin=np.array(camera['position']);angle=np.rad2deg(camera['yaw'])
    ax.add_patch(Wedge(origin,c.camera_max_depth,angle-c.camera_fov_degrees/2,angle+c.camera_fov_degrees/2,
        color='gold',alpha=.08,label='camera horizontal FOV'))
    ax.scatter(*origin,marker='s',s=20,color='purple')
    ax.arrow(*origin,*(.08*np.array([np.cos(camera['yaw']),np.sin(camera['yaw'])])),color='purple',width=.002)
    penetration=row.get('finger_penetration')
    if penetration:
        point=r@np.array(penetration['point_local'])+ee
        ax.scatter(*point,s=90,marker='x',color='red',label='finger penetration')
    box=np.array([[-c.detector_length/2,-width/2],[c.detector_length/2,-width/2],
                  [c.detector_length/2,width/2],[-c.detector_length/2,width/2]])@r.T+ee
    ax.add_patch(Polygon(box,fill=False,edgecolor='cyan',label='finger sensor'))
    path=np.array([x['base'][:2] for x in env.trace if x['t']<=row['t']+1e-8])
    if len(path):ax.plot(*path.T,color='blue',lw=1,label='base path')
    object_path=np.array([x['object_pose_world'][:2] for x in env.trace if x['t']<=row['t']+1e-8])
    if len(object_path):ax.plot(*object_path.T,color='darkorange',lw=2,label='object path')
    # One fixed camera for the entire episode, including out-of-bounds endings.
    # Include robot overhang, the whole arm and tabletop at every recorded time.
    all_points=np.vstack([np.array(x['arm_points'])[:,:2] for x in env.trace]+[table.polygon() for table in env.tables]+[
        np.array([np.array(x['base'][:2])+offset for x in env.trace for offset in ((-.5,-.5),(.5,.5))])])
    low=all_points.min(0)-.1;high=all_points.max(0)+.1
    ax.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),aspect='equal',xlabel='world X [m]',ylabel='world Y [m]')
    grip_label=(f"{row['gripper']} attached={row.get('object_attached',False)}" if row.get('closure_mode')=='instant_symbolic'
        else f"{row['gripper']} {100*row['progress']:.0f}%")
    ax.set_title(f"t={row['t']:.2f}s  v={row['v']:.3f}m/s  omega={row['omega']:.3f}rad/s\n"
                 f"sensor={row['detected']}  {grip_label}  phase={row.get('task_phase','pickup')}  end={row['reason']}\n"
                 f"camera={camera['camera_detected']} u={camera['camera_u']:+.2f} depth={camera['camera_depth']:.2f} "
                 f"front_entry={row.get('normal_entry',False)}")
    ax.grid();ax.legend(loc='upper right',fontsize=7)


def plot(env,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,7));draw(ax,env,env.trace[-1]);fig.tight_layout();fig.savefig(path,dpi=120);plt.close(fig)


def movie(env,path,fps=20,speed=1.):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from ..whole_body.video_encoder import encode_ffmpeg
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    directory=path.with_suffix('');directory.mkdir(exist_ok=False)
    fig,ax=plt.subplots(figsize=(8,7));frames=[];times=np.array([r['t'] for r in env.trace]);end=times[-1]
    for i,time in enumerate(np.r_[np.arange(0,end,speed/fps),end]):
        row=env.trace[min(np.searchsorted(times,time),len(times)-1)];draw(ax,env,row)
        frame=directory/f'{i:05d}.png';fig.tight_layout();fig.savefig(frame,dpi=100);frames.append(frame)
    frames.extend([frames[-1]]*(2*fps));plt.close(fig)
    result=encode_ffmpeg(frames,path,fps)
    import json
    path.with_suffix('.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result
