"""Opt-in policy replay and streaming MP4, without training or frame folders."""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import copy,json,shutil,subprocess,tempfile,time
import numpy as np
from .env import MixedTaskEnv,Phase
from .state import dump
from .training import rng_snapshot,rng_restore,model_hash

def load_video_model(checkpoint,device='cpu',config_path=None):
    """Read only a trained single pick/place PPO, never a native grasp model."""
    from stable_baselines3 import PPO
    from .rl.planar_grasp.config import TwistConfig
    checkpoint=Path(checkpoint).expanduser().resolve()
    path=Path(config_path) if config_path else checkpoint.parent/'protocol.json'
    values=json.loads(path.read_text());values=values.get('config',values)
    # Pre-heading single-policy runs are still reproducible for video purposes.
    values.setdefault('reward_heading',0.)
    config=TwistConfig(**values)
    saved=rng_snapshot()
    try:model=PPO.load(checkpoint,device=device)
    finally:rng_restore(saved)
    if model.observation_space.shape!=(97,) or model.action_space.shape!=(5,):
        raise ValueError('Video requires the trained 97-observation/5-action single PPO; native grasp models are unsupported')
    if model.gamma!=config.gamma:raise ValueError('Model and saved config gamma differ')
    return model,config

def _row(env,info=None):
    """Snapshot authoritative vector state; never reset or step the reference."""
    state=env.state();tool,local_yaw,points,ee,yaw,relative=state
    pose=env.pose[0].detach().cpu().numpy();local=points[0].detach().cpu().numpy()
    from .manipulator_environment import rotation
    from .rl.planar_grasp.camera import observe
    world=local.copy();world[:,:2]=local[:,:2]@rotation(pose[2]).T+pose[:2]
    position=ee[0].detach().cpu().numpy();angle=float(yaw[0]);grip=env.references[0].gripper
    object_xy=env.object_xy[0].detach().cpu().numpy();object_yaw=float(env.object_yaw[0])
    held=bool(env.carrying[0]);picked=bool(env.picked_up[0]);placed=bool(env.placed[0])
    from .angle_reward import heading_error
    return {'t':float(env.time[0]),'base':pose.tolist(),'v':float(env.velocity[0,0]),'omega':float(env.velocity[0,1]),
      'q':env.q[0].detach().cpu().tolist(),'qd':env.qd[0].detach().cpu().tolist(),
      'ee':[*position.tolist(),env.c.height],'yaw':angle,'arm_points':world.tolist(),
      'opening':float(env.opening[0]),'progress':float(env.progress[0]),
      'gripper':grip.states[int(env.gripper_state[0])],'detected':bool(env.detected[0]),
      'normal_entry':bool(env.normal[0]),'finger_penetration':copy.deepcopy(grip.penetration),
      'object_pose_world':[*object_xy.tolist(),object_yaw],'object_attached':held,
      'pickup_success':picked,'placed':placed,'closure_mode':'instant_symbolic',
      'task_phase':'placed' if placed else 'transport' if picked else 'pickup',
      'reason':(info or {}).get('reason','running'),'collision_parts':(info or {}).get('collision_parts',[]),
      'heading_error_degrees':float(np.rad2deg(heading_error(relative[0].detach().cpu().numpy()))),
      'camera':observe(env.c,position,angle,object_xy,object_yaw).to_dict()}

def record_episode(model,config,seed=30000,device='cpu',pickup_only=False,max_seconds=None):
    if model.observation_space.shape!=(97,) or model.action_space.shape!=(5,):raise ValueError('Single pick/place PPO required')
    if model.gamma!=config.gamma:raise ValueError('PPO/PBRS gamma mismatch')
    if max_seconds is not None and (not np.isfinite(max_seconds) or max_seconds<=0):raise ValueError('Positive video time cap required')
    before=rng_snapshot();weight_hash=model_hash(model);was_training=model.policy.training
    env=None;trace=[];info={};started=time.monotonic();last_notice=started
    try:
        # Video replays one evaluation case; training remains 64-way unchanged.
        env=MixedTaskEnv(config,1,device,Phase('video',(1.,0.,0.),pickup_only=pickup_only),(),seed=seed,auto_reset=False)
        env._reset_indices([0],[int(seed)]);obs=env.observation().cpu().numpy();trace.append(_row(env))
        print(f'[動画評価] seed={seed}・'+('把持のみ' if pickup_only else '元初期状態から通し')+'を再生します。',flush=True)
        capped=False
        while True:
            action=model.predict(obs,deterministic=True)[0]
            obs,_,done,infos=env.step(action);info=infos[0]
            trace.append(_row(env,info))
            if done[0]:break
            if max_seconds is not None and trace[-1]['t']>=max_seconds-1e-9:
                capped=True;break
            if time.monotonic()-last_notice>=10:
                print(f'[動画評価] t={trace[-1]["t"]:.1f}/{config.duration:.1f}s・{trace[-1]["task_phase"]}',flush=True)
                last_notice=time.monotonic()
        result={'seed':int(seed),'pickup_only':pickup_only,'recording_capped':capped,
          'recorded_seconds':trace[-1]['t'],'actual_terminal_reason':None if capped else info['reason'],
          'display_end_reason':'recording_limit' if capped else info['reason'],
          'evaluation_info':{k:v for k,v in info.items() if k!='terminal_observation'},
          'config':asdict(config),'model_weights_sha256':weight_hash,
          'elapsed_wall_seconds':time.monotonic()-started,'policy_observation_dim':97,'policy_action_dim':5,
          'video_replay_robots':1,'training_parallelism_changed':False,'training_performed':False}
        # A recording cap is not an environment failure or an evaluation result.
        if capped:trace[-1]['recording_status']='recording_limit'
        print(f'[動画評価] 完了: {result["display_end_reason"]}・{trace[-1]["t"]:.2f}s',flush=True)
        return trace,result
    finally:
        if env is not None:env.close()
        model.policy.set_training_mode(was_training);rng_restore(before)
        if model_hash(model)!=weight_hash:raise AssertionError('Video replay modified PPO weights')

def _ffmpeg():
    executable=shutil.which('ffmpeg')
    if executable:return executable
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()

def export_video(trace,result,directory,fps=12,speed=2.,dpi=90):
    if not trace:raise ValueError('No recorded states')
    if not np.isfinite([fps,speed,dpi]).all() or min(fps,speed,dpi)<=0:raise ValueError('Positive finite video settings required')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    path=directory/'episode.mp4'
    dump(directory/'trace.json',trace);dump(directory/'episode.json',result)
    from .rl.planar_grasp.config import TwistConfig
    from .rl.planar_grasp.env import PlanarGraspEnv
    from .rl.planar_grasp.view import draw
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    context=PlanarGraspEnv(TwistConfig(**result['config']));context.trace=trace
    fig,(ax,detail)=plt.subplots(1,2,figsize=(12,6),dpi=dpi)
    fig.subplots_adjust(top=.76,bottom=.1,left=.06,right=.98,wspace=.28)
    times=np.array([row['t'] for row in trace]);end=times[-1]
    frame_times=np.r_[np.arange(times[0],end,speed/fps),end]
    indices=np.maximum(0,np.searchsorted(times,frame_times,side='right')-1).tolist()
    indices.extend([len(trace)-1]*max(1,int(round(fps))))
    # Raw RGB frames stream directly to FFmpeg; RAM does not grow with frames.
    width,height=fig.canvas.get_width_height()
    command=[_ffmpeg(),'-hide_banner','-loglevel','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24',
      '-s',f'{width}x{height}','-r',str(float(fps)),'-i','pipe:0','-an','-c:v','libx264',
      '-preset','fast','-crf','20','-pix_fmt','yuv420p','-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2',
      '-movflags','+faststart','-n',str(path)]
    process=None
    try:
        with tempfile.TemporaryFile() as errors:
            process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=errors)
            try:
                for number,index in enumerate(indices):
                    row=trace[index];draw(ax,context,row)
                    draw(detail,context,row)
                    ee=np.asarray(row['ee'][:2]);obj=np.asarray(row['object_pose_world'][:2])
                    center=(ee+obj)/2;half=max(.14,float(np.max(np.abs(obj-ee)))/2+.07)
                    detail.set(xlim=(center[0]-half,center[0]+half),ylim=(center[1]-half,center[1]+half))
                    detail.set_title('Gripper / object close-up',fontsize=11)
                    legend=detail.get_legend()
                    if legend is not None:legend.remove()
                    direction=.1*np.array([np.cos(row['yaw']),np.sin(row['yaw'])])
                    detail.arrow(*ee,*direction,color='green',width=.0015,length_includes_head=True)
                    detail.plot([ee[0],obj[0]],[ee[1],obj[1]],'r--',lw=1)
                    label=f'seed={result["seed"]} | angle={row["heading_error_degrees"]:+.1f} deg | speed x{speed:g}'
                    if index==len(trace)-1:label+=f' | END: {result["display_end_reason"]}'
                    fig.suptitle(label,fontsize=11);fig.canvas.draw()
                    process.stdin.write(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy().tobytes())
                    if number%max(1,int(fps)*5)==0:print(f'[動画保存] {number+1}/{len(indices)} frames',flush=True)
            except BrokenPipeError:
                process.wait(timeout=30);errors.seek(0)
                raise RuntimeError('FFmpeg failed: '+errors.read().decode('utf-8','replace'))
            finally:
                process.stdin.close()
            code=process.wait(timeout=120)
            if code:
                errors.seek(0);raise RuntimeError('FFmpeg failed: '+errors.read().decode('utf-8','replace'))
        if path.stat().st_size==0:raise RuntimeError('Empty MP4')
        fig.savefig(directory/'final_frame.png',dpi=dpi)
        # Independently decode and verify the output; do not infer from inputs.
        import re
        check=subprocess.run([_ffmpeg(),'-hide_banner','-loglevel','error','-nostdin','-i',str(path),
            '-progress','pipe:1','-nostats','-f','null','-'],capture_output=True,text=True,timeout=120)
        counts=re.findall(r'^frame=\s*(\d+)\s*$',check.stdout,re.MULTILINE)
        if check.returncode or not counts or int(counts[-1])!=len(indices):raise RuntimeError('MP4 frame decode verification failed: '+check.stderr)
        report={'path':str(path),'frames':len(indices),'fps':fps,'speed':speed,
          'duration_seconds':len(indices)/fps,'bytes':path.stat().st_size,'codec':'H.264',
          'decoded_frames_verified':True,'recorded_seconds':end,'end_reason':result['display_end_reason']}
        dump(directory/'video_report.json',report)
        print('[動画保存] '+str(path),flush=True)
        return path,report
    finally:
        if process is not None and process.poll() is None:process.kill();process.wait()
        context.close();plt.close(fig)
