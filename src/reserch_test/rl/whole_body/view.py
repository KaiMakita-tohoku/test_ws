"""Synchronized recorded 2D/3D view; imports plotting only on demand."""
from pathlib import Path
import numpy as np
from ...mobile_manipulator_2d import MobileManipulator2D,ARM_JOINTS,HOME_SLIDE
from ...manipulator_environment import Scene
from .arm import ArmModel,transform
from .config import WholeBodyConfig,Rewards
from .grasp import box_corners


def config_from_metadata(data):
    values=dict(data);values['rewards']=Rewards(**values['rewards']);return WholeBodyConfig(**values)


def draw(frame,trajectory,axes,arm,config):
    from dataclasses import replace
    config=replace(config,obstacles=tuple(trajectory.metadata.get('sampled_obstacles',config.obstacles)))
    from matplotlib.patches import Polygon
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from ..lidar_observation import RAY_ANGLES
    from .geometry import WorldGeometry
    rows=trajectory.metadata['whole_body_trace'];row=rows[frame];scene=Scene.from_dict(trajectory.metadata['scene'])
    ax,spatial=axes
    ax.clear();spatial.clear()
    robot=MobileManipulator2D();robot.set_state([row['x'],row['y'],row['yaw']],
        {**dict(zip(ARM_JOINTS,row['q'])),'Gripper_Robate':row['gripper_motor'],
         'Left_Slide_Unit':HOME_SLIDE,'Right_Slide_Unit':HOME_SLIDE})
    if scene.table_enabled:ax.add_patch(Polygon(scene.table.polygon(),color='#bca888',alpha=.6))
    ax.add_patch(Polygon(scene.object.polygon(),color='orange'))
    for p in robot.collision_footprints().values():ax.add_patch(Polygon(p,alpha=.65,color='steelblue'))
    a=trajectory.samples;ax.plot(a[:,1],a[:,2],'b-',label='base trajectory')
    sensor=np.array(trajectory.metadata['diagnostics']['sensor_poses_world'][frame]);ranges=np.array(trajectory.metadata['diagnostics']['lidar_ranges_m'][frame])
    ends=sensor[:2]+ranges[:,None]*np.column_stack([np.cos(sensor[2]+RAY_ANGLES),np.sin(sensor[2]+RAY_ANGLES)])
    for end in ends:ax.plot([sensor[0],end[0]],[sensor[1],end[1]],color='gray',alpha=.2,lw=.5)
    hits=ranges<5.;ax.scatter(ends[hits,0],ends[hits,1],s=8,color='magenta')
    ax.set(aspect='equal',xlabel='world x [m]',ylabel='world y [m]',title=f'{row["t"]:.2f}s {row["reason"]} / {row["gripper"]}')
    ax.set_xlim(config.workspace[:2]);ax.set_ylim(config.workspace[2:]);ax.grid()
    base=transform([row['x'],row['y'],0.],[0.,0.,row['yaw']]);ee,points=arm.fk(row['q'],points=True)
    points=points@base[:3,:3].T+base[:3,3];ee=base@ee
    spatial.plot(*points.T,'o-',color='steelblue',label='URDF joint frames')
    path=np.array([r['ee_world'] for r in rows]);spatial.plot(*path.T,color='purple',label='actual EE')
    commands=np.array([(transform([r['x'],r['y'],0.],[0.,0.,r['yaw']])@np.r_[r['command'][:3],1.])[:3] for r in rows])
    spatial.plot(*commands.T,'--',color='green',label='smoothed EE command')
    faces=((0,1,3,2),(4,5,7,6),(0,1,5,4),(2,3,7,6),(0,2,6,4),(1,3,7,5))
    def box(centre,R,size,color,alpha=.2):
        corners=box_corners(centre,R,size)
        spatial.add_collection3d(Poly3DCollection([corners[list(f)] for f in faces],facecolors=color,alpha=alpha,edgecolors=color))
    geometry=WorldGeometry(config,scene)
    for solid in geometry.solids:
        R=transform(rpy=[0.,0.,solid.yaw])[:3,:3];box(solid.centre,R,solid.size,'tan')
    obj=transform([*scene.object.pose[:2],scene.object.z],[config.object_rpy[0],config.object_rpy[1],scene.object.pose[2]+config.object_rpy[2]])
    box(obj[:3,3],obj[:3,:3],config.object_size,'orange',.7)
    displacement=max(0.,(row['opening']-.00005)/2)
    for _,lower,upper,direction in arm.gripper_boxes:
        centre=(lower+upper)/2+direction*displacement
        box(ee[:3,3]+ee[:3,:3]@centre,ee[:3,:3],upper-lower,'gray',.4)
    for limits,height,color in ((config.detector_x,config.detector_height,'cyan'),(config.grasp_x,config.grasp_height,'lime')):
        local=np.array([sum(limits)/2,0.,0.]);box(ee[:3,3]+ee[:3,:3]@local,ee[:3,:3],
            [limits[1]-limits[0],row['opening'],height],color,.15)
    for j,color in enumerate(('r','g','b')):spatial.quiver(*ee[:3,3],*(ee[:3,j]*.12),color=color)
    spatial.set(xlim=config.workspace[:2],ylim=config.workspace[2:],zlim=(0.,1.5),xlabel='world x [m]',ylabel='world y [m]',zlabel='z [m]')
    spatial.set_title(f'gripper={row["gripper"]}; geometric={row["geometric_grasp"]}; physical=False')
    spatial.legend(fontsize=7)


def plot_trajectory(trajectory,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    config=config_from_metadata(trajectory.metadata['environment']);arm=ArmModel(config)
    fig=plt.figure(figsize=(14,6));axes=(fig.add_subplot(121),fig.add_subplot(122,projection='3d'))
    draw(-1,trajectory,axes,arm,config);fig.tight_layout();Path(output).parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=140);plt.close(fig)


def plot_timeseries(trajectory,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=trajectory.metadata['whole_body_trace'];t=[r['t'] for r in rows]
    fig,axes=plt.subplots(4,1,figsize=(11,10),sharex=True)
    for key in ('v','omega'):axes[0].plot(t,[r[key] for r in rows],label=key)
    for index,label in enumerate(('x','y','z')):
        axes[1].plot(t,[r['ee_body'][index] for r in rows],label='actual '+label)
        axes[1].plot(t,[r['command'][index] for r in rows],'--',label='command '+label)
    for index,label in ((3,'pitch'),(4,'yaw')):
        actual=np.array([r['ee_body'][index+1] for r in rows]);command=np.array([r['command'][index] for r in rows])
        if label=='yaw':
            actual=np.unwrap(actual);command=np.unwrap(command)
            actual+=2*np.pi*np.round((command[0]-actual[0])/(2*np.pi))
        axes[2].plot(t,actual,label='actual '+label)
        axes[2].plot(t,command,'--',label='command '+label)
    for key in ('clearance_m','closing_progress','reach_error_m','roll_residual_rad'):
        axes[3].plot(t,[r[key] for r in rows],label=key)
    for ax in axes:ax.legend(ncol=3,fontsize=8);ax.grid()
    axes[-1].set_xlabel('time [s]');fig.tight_layout();fig.savefig(output,dpi=140);plt.close(fig)


def render_core(env):
    import matplotlib.pyplot as plt
    if env._figure is None:
        env._figure=plt.figure(figsize=(14,6));env._axes=(env._figure.add_subplot(121),env._figure.add_subplot(122,projection='3d'))
    # render is only valid after at least one integration step (Trajectory schema).
    if not env.core.rows:
        from types import SimpleNamespace
        core=env.core
        current=SimpleNamespace(samples=np.array([[0.,*core.drive.base_pose,0.,0.]]),metadata={
            'scene':core.scene.to_dict(),'whole_body_trace':core.trace,'diagnostics':core.diagnostics,'sampled_obstacles':core.sampled_obstacles})
    else:current=env.core.trajectory()
    draw(-1,current,env._axes,env.core.arm,env.core.config)
    env._figure.canvas.draw()
    if env.render_mode=='rgb_array':return np.asarray(env._figure.canvas.buffer_rgba())[:,:,:3].copy()
    plt.show(block=False);plt.pause(.001)


def replay(trajectory):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider
    config=config_from_metadata(trajectory.metadata['environment']);arm=ArmModel(config)
    fig=plt.figure(figsize=(14,7));axes=(fig.add_subplot(121),fig.add_subplot(122,projection='3d'));fig.subplots_adjust(bottom=.16)
    slider=Slider(fig.add_axes([.15,.04,.7,.04]),'time [s]',0.,trajectory.duration,valinit=0.)
    times=np.array([r['t'] for r in trajectory.metadata['whole_body_trace']])
    def update(value):draw(int(np.clip(np.searchsorted(times,value),0,len(times)-1)),trajectory,axes,arm,config);fig.canvas.draw_idle()
    slider.on_changed(update);update(0.);plt.show()
