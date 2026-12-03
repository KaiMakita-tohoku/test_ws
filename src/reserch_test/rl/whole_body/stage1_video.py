"""Stage A/C MP4 exporter. Three rollouts only; rendering never advances physics.

Uses existing FK, trajectory CSV, table/gripper geometry and recorded sensor
states. URDF visuals are simplified for display only. Qt's installed FFmpeg
backend supplies H.264 when an ffmpeg command is unavailable.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import numpy as np
from .arm import ArmModel,transform
from .grasp import box_corners,region_overlap
from .geometry import WorldGeometry
from .joint_core import JointPositionCore
from .joint_tools import export_arm
from .joint_view import config_from_metadata
from ..policy_tools import policy_experiment,load_ppo
from ...manipulator_environment import Scene
from ...mobile_manipulator_2d import MobileManipulator2D,ARM_JOINTS,HOME_SLIDE


FACES=((0,1,3,2),(4,5,7,6),(0,1,5,4),(2,3,7,6),(0,2,6,4),(1,3,7,5))
EDGES=[(i,i^bit) for i in range(8) for bit in (1,2,4) if i<(i^bit)]
_QT_APP=None


def encode_qt(frames,output,fps):
    """Encode PNG paths (duplicates allowed) with real presentation timestamps."""
    if not frames or not np.isfinite(fps) or fps<=0:raise ValueError('frames and positive fps required')
    os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
    from PySide6.QtCore import QEventLoop,QTimer,QUrl
    from PySide6.QtGui import QGuiApplication,QImage
    from PySide6.QtMultimedia import QMediaCaptureSession,QVideoFrameInput,QMediaRecorder,QMediaFormat,QVideoFrame
    global _QT_APP
    _QT_APP=QGuiApplication.instance() or QGuiApplication([]);app=_QT_APP
    loop=QEventLoop();session=QMediaCaptureSession();source=QVideoFrameInput();recorder=QMediaRecorder()
    session.setVideoFrameInput(source);session.setRecorder(recorder)
    fmt=QMediaFormat();fmt.setFileFormat(QMediaFormat.FileFormat.MPEG4);fmt.setVideoCodec(QMediaFormat.VideoCodec.H264)
    recorder.setMediaFormat(fmt);recorder.setOutputLocation(QUrl.fromLocalFile(str(Path(output).resolve())))
    image=QImage(str(frames[0]));recorder.setVideoResolution(image.size());recorder.setVideoFrameRate(float(fps))
    recorder.setQuality(QMediaRecorder.Quality.HighQuality);recorder.setAutoStop(True)
    state={'index':0,'busy':False,'eof':False,'errors':[]}
    def fail(message):state['errors'].append(str(message));recorder.stop();loop.quit()
    def feed():
        if state['busy'] or state['eof']:return
        state['busy']=True
        try:
            # Hardware encoders can accept a burst yet drop queued frames.
            # Submit at most one frame per wall-clock frame period so accepted
            # input is not mistaken for a fully encoded movie.
            if state['index']<len(frames):
                i=state['index'];image=QImage(str(frames[i]))
                if image.isNull():raise RuntimeError('Cannot read frame '+str(frames[i]))
                frame=QVideoFrame(image);frame.setStartTime(round(i*1e6/fps));frame.setEndTime(round((i+1)*1e6/fps))
                if not source.sendVideoFrame(frame):return
                state['index']+=1
                return
            if source.sendVideoFrame(QVideoFrame()):state['eof']=True;pacer.stop()
        except Exception as exc:fail(exc)
        finally:state['busy']=False
    pacer=QTimer();pacer.setInterval(max(1,int(np.ceil(1000/fps))));pacer.timeout.connect(feed)
    def changed(status):
        if status==QMediaRecorder.RecorderState.RecordingState:pacer.start();QTimer.singleShot(0,feed)
        elif status==QMediaRecorder.RecorderState.StoppedState and state['index']>0:loop.quit()
    recorder.recorderStateChanged.connect(changed)
    recorder.errorOccurred.connect(lambda error,message:fail(message))
    timer=QTimer();timer.setSingleShot(True);timer.timeout.connect(lambda:fail('Encoding timeout'));timer.start(max(60000,round(len(frames)/fps*3000+10000)))
    recorder.record();loop.exec();timer.stop();pacer.stop()
    if state['errors'] or state['index']!=len(frames):raise RuntimeError(str(state))
    path=Path(output)
    if not path.exists() or path.stat().st_size<1000:raise RuntimeError('MP4 was not produced')
    # Validate the muxed file, not just the number of accepted input frames.
    from PySide6.QtMultimedia import QMediaPlayer,QVideoSink
    player=QMediaPlayer();sink=QVideoSink();player.setVideoOutput(sink);probe_loop=QEventLoop();actual={}
    def duration_changed(duration):
        if duration>0:actual['duration_s']=duration/1000;probe_loop.quit()
    player.durationChanged.connect(duration_changed)
    probe_timer=QTimer();probe_timer.setSingleShot(True);probe_timer.timeout.connect(probe_loop.quit);probe_timer.start(10000)
    player.setSource(QUrl.fromLocalFile(str(path.resolve())));player.play();probe_loop.exec();player.stop();probe_timer.stop()
    expected=len(frames)/fps;duration=actual.get('duration_s',0.)
    if abs(duration-expected)>max(.1,2/fps):raise RuntimeError(f'MP4 duration mismatch: expected {expected:.3f}s, got {duration:.3f}s')
    return {'frames':len(frames),'fps':fps,'expected_duration_s':expected,'actual_duration_s':duration,'bytes':path.stat().st_size,'codec':'H.264 / MPEG-4 container','backend':'PySide6 Qt FFmpeg'}


def cluster_mesh(triangles,target,grid):
    """Vertex-cluster decimation, rendering only. Original collision stays intact."""
    vertices=triangles.reshape(-1,3)
    for _ in range(12):
        _,inverse=np.unique(np.floor(vertices/grid).astype(np.int64),axis=0,return_inverse=True)
        count=np.bincount(inverse);centres=np.column_stack([np.bincount(inverse,weights=vertices[:,i])/count for i in range(3)])
        indices=inverse.reshape(-1,3);valid=(indices[:,0]!=indices[:,1])&(indices[:,1]!=indices[:,2])&(indices[:,0]!=indices[:,2]);indices=indices[valid]
        if len(indices):
            _,unique=np.unique(np.sort(indices,axis=1),axis=0,return_index=True);result=centres[indices[unique]]
        else:result=np.empty((0,3,3))
        if len(result)<=target:return result
        grid*=1.4
    return result


def load_visuals(config):
    path=Path(config.urdf);root=ET.parse(path).getroot();result=[]
    for link in root.findall('link'):
        name=link.attrib['name'];visual=link.find('visual')
        if visual is None:continue
        mesh=visual.find('geometry/mesh')
        if mesh is None:continue
        data=(path.parents[1]/'meshes'/mesh.attrib['filename'].split('/')[-1]).read_bytes();count=struct.unpack('<I',data[80:84])[0]
        if len(data)!=84+count*50:raise ValueError('Expected binary STL')
        tri=np.frombuffer(data[84:],dtype=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')]))['v'].astype(float)
        scale=np.fromstring(mesh.attrib.get('scale','1 1 1'),sep=' ');tri*=scale
        finger='Finger' in name;gripper='Gripper' in name
        tri=cluster_mesh(tri,450 if finger or gripper else 650,.0008 if finger else .0025)
        origin=visual.find('origin');local=transform(np.fromstring(origin.attrib.get('xyz','0 0 0'),sep=' '),np.fromstring(origin.attrib.get('rpy','0 0 0'),sep=' ')) if origin is not None else np.eye(4)
        tri=tri@local[:3,:3].T+local[:3,3]
        color='#253447' if 'Tire' in name or 'Wheel' in name else '#416788' if 'Chasis' in name or 'Slide' in name else '#5c6870' if finger or gripper else '#a3afb9'
        result.append((name,tri,color))
    return result


def rollout(model,seed,deterministic):
    import torch
    config,_,scene,_=policy_experiment(model)
    if config.observation_mode!='joint_camera_stage1_v1':raise ValueError('Stage 1 joint model required')
    policy=load_ppo(model,'cpu',56);torch.manual_seed(seed)
    core=JointPositionCore(config,scene);obs,info=core.reset(seed=seed)
    initial={'q':core.joints.q.tolist(),'qd':core.joints.velocity.tolist(),'base':core.drive.base_pose.tolist(),'object':core.object_world().tolist()}
    core.trace[0]['video_collision_parts']=[];core.trace[0]['video_context']=None
    while True:
        with torch.no_grad():
            tensor,_=policy.policy.obs_to_tensor(obs);distribution=policy.policy.get_distribution(tensor).distribution
            mean=distribution.mean.cpu().numpy()[0];raw,_,_=policy.policy(tensor,deterministic=deterministic)
        raw=raw.cpu().numpy()[0];action=np.clip(raw,-1,1).astype(np.float32)
        context={'control_time':float(core.drive.time),'actor_mean':mean.tolist(),'raw_action':raw.tolist(),'clipped_action':action.tolist(),
                 'joint_target':core.map_joint_action(action).tolist(),'mode':'Actor mean (clipped)' if deterministic else 'Gaussian sample (clipped)'}
        start=len(core.trace);obs,_,te,tr,info=core.step(action)
        for r in core.trace[start:]:
            r['video_context']=copy.deepcopy(context);r['video_collision_parts']=list(info['collision_parts']) if 'collision' in r['reason'] else []
        if te or tr:break
    trajectory=core.trajectory();trajectory.metadata.update(policy=str(model),video_initial_state=initial,video_seed=seed,video_deterministic=deterministic)
    trajectory.validate_kinematics()
    return trajectory


def segment_box(a,b,centre,rotation,half):
    start=(a-centre)@rotation;delta=(b-a)@rotation;lo,hi=0.,1.
    for k in range(3):
        if abs(delta[k])<1e-14:
            if abs(start[k])>half[k]+1e-9:return None
        else:
            x,y=sorted(((-half[k]-start[k])/delta[k],(half[k]-start[k])/delta[k]));lo=max(lo,x);hi=min(hi,y)
            if lo>hi+1e-9:return None
    return a+(b-a)*lo,a+(b-a)*hi


def box_intersection(a,ra,sa,b,rb,sb):
    ca=box_corners(a,ra,sa);cb=box_corners(b,rb,sb);points=[]
    for corners,centre,rotation,size in ((ca,b,rb,sb),(cb,a,ra,sa)):
        for point in corners:
            if np.all(abs((point-centre)@rotation)<=size/2+1e-9):points.append(point)
        for i,j in EDGES:
            clipped=segment_box(corners[i],corners[j],centre,rotation,size/2)
            if clipped is not None:points.extend(clipped)
    return np.array(points).reshape(-1,3)


def collision_markers(row,arm,geometry):
    parts=row.get('video_collision_parts',[]);markers=[]
    base=transform([row['x'],row['y'],0.],[0,0,row['yaw']]);ee,points=arm.fk(row['q'],points=True);ee=base@ee
    points=points@base[:3,:3].T+base[:3,3]
    for name,lower,upper,direction in arm.gripper_boxes:
        if name not in parts:continue
        displacement=max(0.,(row['opening']-.00005)/2);centre=ee[:3,3]+ee[:3,:3]@((lower+upper)/2+direction*displacement)
        size=np.maximum(upper-lower-2e-5,1e-6)
        for solid in geometry.solids:
            rotation=transform(rpy=(0,0,solid.yaw))[:3,:3]
            overlap=box_intersection(centre,ee[:3,:3],size,solid.centre,rotation,solid.size)
            if len(overlap):markers.append({'part':name,'point':overlap.mean(0).tolist(),'overlap_vertices':overlap.tolist(),
                'proxy_corners':box_corners(centre,ee[:3,:3],size).tolist(),'type':'collision-proxy overlap'})
    for part in parts:
        if not part.startswith('arm_segment_'):continue
        i=int(part.rsplit('_',1)[1])
        for solid in geometry.solids:
            rotation=transform(rpy=(0,0,solid.yaw))[:3,:3]
            hit=segment_box(points[i],points[i+1],solid.centre,rotation,solid.size/2+geometry.config.arm_radius)
            if hit is not None:
                local=((hit[0]+hit[1])/2-solid.centre)@rotation;closest=np.clip(local,-solid.size/2,solid.size/2)
                markers.append({'part':part,'point':(closest@rotation.T+solid.centre).tolist(),'segment':[points[i].tolist(),points[i+1].tolist()],
                                'type':'capsule-proxy contact estimate'})
    return markers


def interpolate(rows,time):
    times=np.array([r['t'] for r in rows]);right=int(np.searchsorted(times,time,side='left'))
    if right==0:return copy.deepcopy(rows[0])
    if right>=len(rows) or abs(times[right]-time)<1e-10:return copy.deepcopy(rows[min(right,len(rows)-1)])
    left=right-1;fraction=(time-times[left])/(times[right]-times[left]);r=copy.deepcopy(rows[left]);r['t']=float(time)
    for key in ('q','qd','qdd'):
        r[key]=((1-fraction)*np.array(rows[left][key])+fraction*np.array(rows[right][key])).tolist()
    for key in ('x','y','yaw','opening','gripper_motor','closing_progress'):r[key]=(1-fraction)*rows[left][key]+fraction*rows[right][key]
    r['video_context']=rows[right]['video_context'];r['video_collision_parts']=[]
    return r


class Renderer:
    def __init__(self,trajectory,visuals):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        self.plt=plt;self.trajectory=trajectory;self.rows=trajectory.metadata['whole_body_trace'];self.config=config_from_metadata(trajectory.metadata['environment'])
        self.arm=ArmModel(self.config);self.geometry=WorldGeometry(self.config,Scene.from_dict(trajectory.metadata['scene']));self.scene=self.geometry.scene
        self.robot=MobileManipulator2D();self.visuals=visuals
        self.fig=plt.figure(figsize=(16,9),dpi=100,facecolor='#f4f6f8')
        self.overview=self.fig.add_axes([.015,.09,.54,.82],projection='3d');self.detail=self.fig.add_axes([.57,.40,.41,.51],projection='3d')
        self.text=self.fig.add_axes([.575,.045,.415,.34]);self.text.axis('off')
        self.end_markers=collision_markers(self.rows[-1],self.arm,self.geometry)
        initial_ee=self.rows[0]['ee_world'];obj=np.array([*self.scene.object.pose[:2],self.scene.object.z]);self.focus=(np.array(initial_ee)+obj)/2
        # Fixed shared world and detail cameras throughout each movie.
        self.limits=((-0.65,.82),(-1.25,.50),(0.,1.1))
        self.detail_limits=((self.focus[0]-.19,self.focus[0]+.19),(self.focus[1]-.19,self.focus[1]+.19),(.66,.91))

    def box(self,ax,centre,rotation,size,color,alpha=1.,wire=False):
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        corners=box_corners(centre,rotation,size)
        if wire:
            for i,j in EDGES:ax.plot(*corners[[i,j]].T,color=color,lw=1.1)
        else:
            ax.add_collection3d(Poly3DCollection([corners[list(f)] for f in FACES],facecolors=color,edgecolors=color,linewidths=.3,alpha=alpha,axlim_clip=True))

    def render(self,time,path,title,speed,hold=False):
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        row=interpolate(self.rows,time);parts=row.get('video_collision_parts',[])
        self.robot.set_state([row['x'],row['y'],row['yaw']],{**dict(zip(ARM_JOINTS,row['q'])),'Gripper_Robate':row['gripper_motor'],'Left_Slide_Unit':HOME_SLIDE,'Right_Slide_Unit':HOME_SLIDE})
        ee=self.robot.transforms['Gripper_Base_Link'];obj=self.arm.fk(row['q'])
        np.testing.assert_allclose(ee,transform([row['x'],row['y'],0],(0,0,row['yaw']))@obj,atol=1e-9)
        for ax,limits in ((self.overview,self.limits),(self.detail,self.detail_limits)):
            ax.clear();ax.set(xlim=limits[0],ylim=limits[1],zlim=limits[2],xlabel='world X [m]',ylabel='world Y [m]',zlabel='Z [m]')
            ax.view_init(elev=24,azim=-125 if ax is self.overview else -65);ax.set_box_aspect([limits[0][1]-limits[0][0],limits[1][1]-limits[1][0],limits[2][1]-limits[2][0]])
            for solid in self.geometry.solids:
                centre=solid.centre.copy();size=solid.size.copy()
                if ax is self.detail:
                    low=np.maximum(centre-size/2,[limits[k][0] for k in range(3)]);high=np.minimum(centre+size/2,[limits[k][1] for k in range(3)])
                    if np.any(high<=low):continue
                    centre=(low+high)/2;size=high-low
                self.box(ax,centre,transform(rpy=(0,0,solid.yaw))[:3,:3],size,'#c8b69c',.32)
            for name,tri,color in self.visuals:
                if not len(tri) or name not in self.robot.transforms:continue
                if ax is self.detail and not any(x in name for x in ('Gripper','Finger','Wrist','Elbow_Twist','Lower_Arm')):continue
                t=self.robot.transforms[name];world=tri@t[:3,:3].T+t[:3,3]
                ax.add_collection3d(Poly3DCollection(world,facecolors='#e03035' if name in parts else color,edgecolors='none',linewidths=0,alpha=.92,axlim_clip=True))
            ot=transform([*self.scene.object.pose[:2],self.scene.object.z],[self.config.object_rpy[0],self.config.object_rpy[1],self.scene.object.pose[2]+self.config.object_rpy[2]])
            self.box(ax,ot[:3,3],ot[:3,:3],self.config.object_size,'#f4a226',.95)
            if ax is self.detail:
                for bounds,height,color in ((self.config.detector_x,self.config.detector_height,'#009cbe'),(self.config.grasp_x,self.config.grasp_height,'#00a35c')):
                    local=np.array([sum(bounds)/2,0,0]);self.box(ax,ee[:3,3]+ee[:3,:3]@local,ee[:3,:3],[bounds[1]-bounds[0],row['opening'],height],color,wire=True)
            if parts:
                for m in self.end_markers:
                    p=np.array(m['point']);ax.scatter(*p,s=90 if ax is self.detail else 45,color='red',edgecolors='white',depthshade=False,zorder=20)
                    ax.text(*p,m['part'],color='#b40000',fontsize=8)
                    if 'proxy_corners' in m:
                        corners=np.array(m['proxy_corners'])
                        for i,j in EDGES:ax.plot(*corners[[i,j]].T,color='red',lw=1.4)
                    if 'segment' in m:ax.plot(*np.array(m['segment']).T,color='red',lw=5)
                    if ax is self.detail and m.get('overlap_vertices'):ax.scatter(*np.array(m['overlap_vertices']).T,color='red',s=10)
        self.overview.set_title('URDF robot + table (fixed camera)',fontsize=11);self.detail.set_title('Gripper / object detail (fixed camera)',fontsize=11)
        # Recompute display-only margins from interpolated FK and aperture.
        relative=np.linalg.inv(ee)@ot;corners=box_corners(relative[:3,3],relative[:3,:3],self.config.object_size)
        low=np.array([self.config.grasp_x[0],-row['opening']/2-.001,-self.config.grasp_height/2]);high=np.array([self.config.grasp_x[1],row['opening']/2+.001,self.config.grasp_height/2])
        margin=np.minimum(corners.min(0)-low,high-corners.max(0))*1000
        context=row.get('video_context');action='Not yet applied' if context is None else context['mode']
        clipped='-' if context is None else np.array2string(np.array(context['clipped_action']),precision=2,floatmode='fixed')
        goal='-' if context is None else np.array2string(np.array(context['joint_target']),precision=2,floatmode='fixed')
        shift=np.rad2deg(np.array(row['q'])-np.array(self.rows[0]['q']))
        self.text.clear();self.text.axis('off')
        text=(f"SIM TIME: {row['t']:.3f} s  ({row['t']*1000:.0f} ms)\n"
              f"PPO: {action}\nAction: {clipped}\nJoint goal [rad]: {goal}\n"
              f"Finger detection: {bool(row['detected'])}\nGripper: {row['gripper']} / closure {row['closing_progress']*100:.0f}%\n"
              f"Whole-object margin [mm] X {margin[0]:+.2f}  Y {margin[1]:+.2f}  Z {margin[2]:+.2f}\n"
              f"Max joint change from start: {max(abs(shift)):.3f} deg\n"
              f"Collision part: {', '.join(parts) if parts else 'none'}\nEND REASON: {row['reason']}\n"
              f"{'TERMINAL POSE HOLD: 2 s playback' if hold else 'Playback speed: '+str(speed)+'x'}")
        self.text.text(0,1,text,va='top',family='monospace',fontsize=10,color='#253443')
        self.fig.suptitle(title,fontsize=16,fontweight='bold',color='#21354b')
        if not hasattr(self,'footer'):self.footer=self.fig.text(.02,.025,'Orange: object | Cyan: detector | Green: grasp region | Red: collision-proxy overlap (kinematic model)',fontsize=10,color='#4c5967')
        self.fig.savefig(path,dpi=100,facecolor=self.fig.get_facecolor())

    def close(self):self.plt.close(self.fig)


def movie(trajectory,visuals,out,name,title,speed,fps):
    frames_dir=out/(name+'_frames');frames_dir.mkdir(exist_ok=True);renderer=Renderer(trajectory,visuals)
    initial=frames_dir/'initial.png';renderer.render(0.,initial,title,speed)
    paths=[initial]*round(.7*fps)
    end=trajectory.duration
    count=max(1,int(np.ceil(end/speed*fps-1e-9)))
    display_times=np.minimum(np.arange(1,count+1)*speed/fps,end)
    for i,time in enumerate(display_times):
        path=frames_dir/f'{i:05d}.png';renderer.render(float(time),path,title,speed);paths.append(path)
    terminal=frames_dir/'terminal.png';renderer.render(end,terminal,title,speed,True);paths.extend([terminal]*round(2*fps))
    metadata=encode_qt(paths,out/(name+'.mp4'),fps);renderer.close()
    trajectory.save(out/(name+'_base.csv'));export_arm(trajectory,out/(name+'_arm.csv'))
    return {**metadata,'simulation_duration_s':end,'playback_speed':speed,'terminal_hold_s':2.,'initial_hold_s':.7,
            'motion_sample_times_s':display_times.tolist(),
            'outcome':trajectory.metadata['episode']['outcome'],'contact_markers':renderer.end_markers,
            'model':trajectory.metadata['policy'],'mp4':name+'.mp4','base_csv':name+'_base.csv','arm_csv':name+'_arm.csv'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=1000);p.add_argument('--fps',type=int,default=30)
    p.add_argument('--stage-a',default='runs/s1_both_A/final_model.zip');p.add_argument('--stage-c',default='runs/s1_both_C/final_model.zip');a=p.parse_args()
    if a.fps<1:p.error('positive fps required')
    import torch
    torch.set_num_threads(1);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    hashes={str(Path(path).resolve()):hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in (a.stage_a,a.stage_c)}
    cases={}
    for label,model,det in [('A_deterministic',a.stage_a,True),('A_stochastic',a.stage_a,False),('C_deterministic',a.stage_c,True)]:
        trajectory=rollout(model,a.seed,det);cases[label]=trajectory
        trajectory.save(out/(label+'_base.csv'));export_arm(trajectory,out/(label+'_arm.csv'))
        print(label,trajectory.metadata['episode']['outcome'],'sim seconds',trajectory.duration,flush=True)
    if cases['A_deterministic'].metadata['video_initial_state']!=cases['A_stochastic'].metadata['video_initial_state']:raise AssertionError('Stage A initial states differ')
    config=config_from_metadata(cases['A_deterministic'].metadata['environment']);visuals=load_visuals(config)
    print('URDF visuals',len(visuals),'display triangles',sum(len(t) for _,t,_ in visuals),flush=True)
    result={}
    for label,trajectory in cases.items():
        for speed in ([1.,.1] if label.startswith('A_') else [1.]):
            name=label if speed==1. else label+'_slow_0p1x'
            result[name]=movie(trajectory,visuals,out,name,f"Stage {label[0]} | {'Deterministic actor mean' if 'deterministic' in label else 'Stochastic sampled action'} | seed {a.seed}",speed,a.fps)
            print('saved',name+'.mp4',flush=True)
    if any(hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest for path,digest in hashes.items()):raise AssertionError('source model changed')
    manifest={'seed':a.seed,'stage_a_same_initial_state':True,'simulation_rollouts':3,'control_dt':config.dt,'arm_dt':config.arm_dt,
              'source_model_sha256':hashes,'videos':result,'note':'Only display interpolation. Recorded physics and controller were unchanged; 2 s terminal freeze is playback time.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False));print('done',out.resolve())


if __name__=='__main__':main()
