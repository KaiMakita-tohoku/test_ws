"""Scripted normal-A diagnostic trajectories, separate from PPO training."""
import numpy as np

from .design import settings
from .exploration import high_speed_controller
from .transport import TransportEnv

EXTRA_BEHAVIORS=('direct_fast','direct_slow','direct_late','cycle')
BEHAVIORS=('stop','reach','low_ee','high_ee','object','fast','late_collision','avoid','high_tangent','away','random')+EXTRA_BEHAVIORS+('low_tangent','near_stop','safe_turn','spin_collision','spin','near_spin','retreat_reapproach','yaw_reapproach','approach_leave')


def collect(config,region,sensors,device,behavior,seeds,limit):
    env=TransportEnv(config,len(seeds),device,region,settings('R8c',.07,2.)[1],sensors,
                     auto_reset=False,evaluation=True,capture_trace=True)
    try:
        env._reset_indices(list(range(len(seeds))),seeds)
        traces=[[] for _ in seeds]
        done=np.zeros(len(seeds),dtype=bool)
        rng=np.random.default_rng(42)
        for step in range(limit):
            mode=('avoid' if step<100 else 'fast') if behavior=='late_collision' else behavior
            if mode.startswith('branch_'):
                choices={'branch_continue':'reach','branch_stop':'stop','branch_short':'away' if step<65 else 'reach',
                         'branch_leave':'away','branch_avoid':'avoid','branch_bounds':'away'}
                mode='reach' if step<40 else choices[mode]
            if mode=='approach_leave':
                mode='reach' if step<40 else 'away'
            if mode=='retreat_reapproach':
                mode='reach' if step<40 or step>=65 else 'away'
            if mode=='yaw_reapproach':
                mode='reach' if step<40 or step>=65 else 'ee_only'
            if mode=='near_stop':
                mode='reach' if step<50 else 'stop'
            if mode=='safe_turn':
                mode='reach' if step<50 else 'turn'
            if mode=='near_spin':
                mode='reach' if step<50 else 'spin_collision'
            if mode=='spin':
                commands=high_speed_controller(env,'stop',rng)
                commands[:,1]=.7
            elif mode in EXTRA_BEHAVIORS and not (mode=='direct_late' and step<100):
                pose=env.pose.cpu().numpy()
                delta=np.asarray(config.object_xy)-pose[:,:2]
                angle=np.arctan2(delta[:,1],delta[:,0])-pose[:,2]
                if mode=='cycle' and (step//15)%2:
                    angle+=np.pi
                angle=np.arctan2(np.sin(angle),np.cos(angle))
                commands=high_speed_controller(env,'stop',rng)
                speed=.25 if mode=='direct_slow' else .8
                velocity=np.where(abs(angle)<.25,speed*config.max_speed,0.)
                commands[:,0]=velocity/config.max_speed if config.allow_reverse else 2*velocity/config.max_speed-1
                commands[:,1]=np.clip(1.7*angle,-1,1)
            else:
                commands=high_speed_controller(env,'avoid' if mode=='direct_late' else mode,rng)
            if behavior=='branch_bounds' and step>=40:
                # Preserve the diagnostic's turn-before-drive rule, then deliberately
                # travel away at sustained speed until the workspace boundary.
                forward=commands[:,0] if config.allow_reverse else (commands[:,0]+1)/2
                commands[:,0]=np.where(forward>1e-8,
                    .85 if config.allow_reverse else .70,commands[:,0])
            _,_,final,infos=env.step(commands)
            for lane in np.flatnonzero(~done):
                row=infos[lane]
                traces[lane].append({key:row[key] for key in (
                    'reason','duration_s','reward_components',
                    'base_speed','ee_distance_m','lidar_clearance_m',
                    'sensor_grasp_ever','pickup_success','truth_goal','entry_increment','grasp_relative_xy','grasp_distance_m','approach_audit','progress_audit','recovery_audit','v11_audit','exploration_state','ee_yaw_rad','base_angular_velocity')})
            done|=final
            if done.all():
                break
        return list(zip(seeds,traces))
    finally:
        env.close()

