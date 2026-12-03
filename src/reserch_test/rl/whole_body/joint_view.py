"""Recorded joint-stage viewer with camera frustum and synthetic image plane."""
from pathlib import Path
import numpy as np
from .view import draw as draw_robot
from .arm import ArmModel,transform
from .camera import CameraConfig,PinholeCamera
from .joint_config import JointControlConfig,JointRewards
from .config import Rewards


def config_from_metadata(data):
    v=dict(data);v['camera']=CameraConfig(**v['camera']);v['joint_rewards']=JointRewards(**v['joint_rewards']);v['rewards']=Rewards(**v['rewards'])
    return JointControlConfig(**v)


def make_axes(fig):
    return [fig.add_subplot(231),fig.add_subplot(232,projection='3d'),fig.add_subplot(233),fig.add_subplot(2,3,(4,5)),fig.add_subplot(236)]


def draw(index,trajectory,axes,arm,config):
    from matplotlib.patches import Rectangle
    world,spatial,image,joint,signals=axes
    draw_robot(index,trajectory,(world,spatial),arm,config)
    rows=trajectory.metadata['whole_body_trace'];row=rows[index];camera=row['camera'];cc=config.camera
    tc=np.array(row['camera_transform_world']);origin=tc[:3,3]
    spatial.scatter(*origin,color='magenta',s=30,label='camera')
    spatial.quiver(*origin,*(tc[:3,2]*.15),color='magenta')
    fx,fy,cx,cy=cc.intrinsics();depth=.3
    rays=np.array([[(u-cx)/fx*depth,(v-cy)/fy*depth,depth] for u,v in ((0,0),(cc.width,0),(cc.width,cc.height),(0,cc.height))])
    ends=rays@tc[:3,:3].T+origin
    for end in ends:spatial.plot(*np.vstack((origin,end)).T,color='magenta',alpha=.5)
    spatial.plot(*np.vstack((ends,ends[0])).T,color='magenta',alpha=.5)
    for line in spatial.lines:
        if line.get_label()=='smoothed EE command':line.set_visible(False);line.set_label('_unused_EE_command')
    spatial.legend(fontsize=6)
    world.scatter(*origin[:2],color='magenta',s=20);world.arrow(*origin[:2],*(tc[:2,2]*.15),color='magenta',width=.003)
    base=transform((row['x'],row['y'],0.),(0.,0.,row['yaw']));_,points=arm.fk(row['q'],points=True);points=points@base[:3,:3].T+base[:3,3]
    world.plot(points[:,0],points[:,1],'o-',color='navy',markersize=3)
    from ...manipulator_environment import Scene
    scene=Scene.from_dict(trajectory.metadata['scene']);cloud=np.vstack((scene.table.polygon(),trajectory.samples[:,1:3],points[:,:2],ends[:,:2]))
    lower=cloud.min(0)-.35;upper=cloud.max(0)+.35
    world.set(xlim=(lower[0],upper[0]),ylim=(lower[1],upper[1]))
    spatial.set(xlim=(lower[0],upper[0]),ylim=(lower[1],upper[1]),zlim=(0.,1.2))
    image.clear();image.set_facecolor('#eeeeee');image.set(xlim=(0,cc.width),ylim=(cc.height,0),aspect='equal',xlabel='u [pixel]',ylabel='v [pixel]')
    image.axvline(cc.width/2,color='gray',ls=':');image.axhline(cc.height/2,color='gray',ls=':')
    if camera['detected']:
        x0,y0,x1,y1=camera['bbox'];image.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,color='orange',lw=2))
        image.scatter(*camera['center_uv'],color='red')
    image.set_title(f"Synthetic image plane: detected={camera['detected']}\npartial={camera['partial']}; {row['gripper']}")
    joint.clear();t=np.array([r['t'] for r in rows]);q=np.array([r['q'] for r in rows]);targets=np.array([r['joint_target'] for r in rows])
    for i in range(5):
        line,=joint.plot(t,q[:,i],label=f'q{i+1}');joint.plot(t,targets[:,i],'--',color=line.get_color(),alpha=.7)
    joint.axvline(row['t'],color='black',alpha=.5);joint.set(xlabel='time [s]',ylabel='joint angle [rad]',title='Solid: actual / dashed: absolute target');joint.legend(ncol=5,fontsize=7);joint.grid()
    signals.clear()
    for key in ('v','omega','closing_progress'):signals.plot(t,[r[key] for r in rows],label=key)
    signals.plot(t,[float(r['camera']['detected']) for r in rows],label='camera detected');signals.axvline(row['t'],color='black',alpha=.5)
    signals.set(xlabel='time [s]',title=f"Stage {config.stage}: physical grasp=False");signals.legend(fontsize=7);signals.grid()


def plot(trajectory,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c=config_from_metadata(trajectory.metadata['environment']);fig=plt.figure(figsize=(17,10));axes=make_axes(fig)
    draw(-1,trajectory,axes,ArmModel(c),c);fig.tight_layout();Path(output).parent.mkdir(parents=True,exist_ok=True);fig.savefig(output,dpi=130);plt.close(fig)


def replay(trajectory):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider
    c=config_from_metadata(trajectory.metadata['environment']);arm=ArmModel(c)
    fig=plt.figure(figsize=(17,10));axes=make_axes(fig);fig.subplots_adjust(bottom=.15,wspace=.3,hspace=.4)
    slider=Slider(fig.add_axes([.2,.04,.6,.03]),'time [s]',0.,trajectory.duration,valinit=0.)
    t=np.array([r['t'] for r in trajectory.metadata['whole_body_trace']])
    def update(value):draw(min(int(np.searchsorted(t,value)),len(t)-1),trajectory,axes,arm,c);fig.canvas.draw_idle()
    slider.on_changed(update);update(0.);plt.show()


def render_core(env):
    import matplotlib.pyplot as plt
    from types import SimpleNamespace
    if env._figure is None:env._figure=plt.figure(figsize=(17,10));env._axes=make_axes(env._figure)
    core=env.core
    current=core.trajectory() if core.rows else SimpleNamespace(samples=np.array([[0.,*core.drive.base_pose,0.,0.]]),metadata={
        'scene':core.scene.to_dict(),'whole_body_trace':core.trace,'diagnostics':core.diagnostics,'sampled_obstacles':core.sampled_obstacles})
    draw(-1,current,env._axes,core.arm,core.config);env._figure.tight_layout();env._figure.canvas.draw()
    if env.render_mode=='rgb_array':return np.asarray(env._figure.canvas.buffer_rgba())[:,:,:3].copy()
    plt.show(block=False);plt.pause(.001)
