"""GPU-batched captured-state curriculum and explicit observation adapters."""
from dataclasses import replace
import copy
import numpy as np
import torch
from gymnasium import spaces
from reuse_grasp.rl.planar_grasp.env import PlanarGraspEnv as NativeGraspEnv
from reuse_transport.rl.multi_gpu import TorchMultiRobotEnv
from reuse_transport.rl.planar_grasp.transport_task import goal_state
from .runtime import (restore_payload,initialize_carry_bookkeeping,relocate_capture,
    check_physics,remaining_failure_cost)


def original_lidar(geometry,pose):
    """Original one-table ray model, explicitly excluding the new destination."""
    g=geometry
    origin=g.rotate(pose[:,:2]-g.table_center,-g.tensor(g.table_yaw))
    angle=pose[:,2,None]+g.angles[None,:]-g.table_yaw
    direction=torch.stack((torch.cos(angle),torch.sin(angle)),-1)
    parallel=direction.abs()<1e-12
    outside=((origin<-g.table_half)|(origin>g.table_half))[:,None,:]&parallel
    denominator=torch.where(parallel,torch.ones_like(direction),direction)
    a=(-g.table_half-origin[:,None,:])/denominator;b=(g.table_half-origin[:,None,:])/denominator
    lower=torch.where(parallel,torch.full_like(a,-torch.inf),torch.minimum(a,b))
    upper=torch.where(parallel,torch.full_like(a,torch.inf),torch.maximum(a,b))
    enter=lower.amax(-1).clamp_min(0);leave=upper.amin(-1).clamp_max(5)
    distance=torch.where(outside.any(-1)|(enter>leave),torch.full_like(enter,5),enter.clamp(0,5))
    return distance.float()/5


class GraspObservationView:
    """Generate the real original observation; no vector truncation/padding."""
    def __init__(self,provider):self.provider=provider;self.env=NativeGraspEnv(provider.config)
    def observe(self,transport):
        e=self.env
        e.robot=transport.robot;e.drive=transport.drive;e.arm=transport.arm;e.gripper=transport.gripper
        e.object_xy=transport.object_xy.copy();e.object_yaw=transport.object_yaw
        e.previous_action=transport.previous_action.copy()
        # Reverse has no native grasp action. The legacy encoder receives its
        # zero-forward-action analogue; signed action remains in the full
        # transport branch. Velocity itself is NOT clipped or fabricated.
        e.previous_action[0]=2*np.clip(e.previous_action[0],0,1)-1
        return e.observation()


class CarryVectorEnv(TorchMultiRobotEnv):
    def __init__(self,config,robots=64,device='cpu',bank=None,distance=None,
                 provider=None,feature_transfer=False,seed=42,allow_test_bank=False,**kwargs):
        if bank is not None and bank.purpose=='test' and not allow_test_bank:raise ValueError('Test bank is not training data')
        if provider is not None:check_physics(provider.config,config)
        if feature_transfer and provider is None:raise ValueError('B requires the frozen checkpoint and feature names')
        self.bank=bank;self.curriculum_distance=distance;self.provider=provider
        self.feature_transfer=feature_transfer;self.bank_rng=np.random.default_rng(seed)
        self._in_step_wait=False;self._last_grasp=None;self._terminal_grasp={}
        self._initial_template=config;self.holding_failure_flags=None
        super().__init__(config,robots,device,**kwargs)
        self.holding_failure_flags=np.zeros(robots,bool)
        if feature_transfer:
            self.observation_space=spaces.Dict({'grasp':spaces.Box(-np.inf,np.inf,(86,),np.float32),
                'transport':spaces.Box(-np.inf,np.inf,(96,),np.float32)})

    def _reset_indices(self,indices,seeds=None):
        if self._in_step_wait:
            for i in indices:
                self._arrival_before_reset[int(i)]=bool(self.arrived[i].item())
                if self._last_grasp is not None:self._terminal_grasp[int(i)]=self._last_grasp[int(i)].copy()
        super()._reset_indices(indices,seeds)
        if self.holding_failure_flags is not None:self.holding_failure_flags[indices]=False
        if self.bank is None:return
        g=self.geometry
        for i in indices:
            payload=self.bank.payloads[int(self.bank_rng.integers(len(self.bank.payloads)))]
            state=relocate_capture(payload,self._initial_template,self.curriculum_distance,self.bank_rng)
            ref=self.references[i];ref.c=self._initial_template
            restore_payload(ref,state);initialize_carry_bookkeeping(ref,self._initial_template.duration)
            self.pose[i]=g.tensor(ref.drive.base_pose);self.velocity[i]=g.tensor([ref.drive.speed,ref.drive.yaw_rate])
            self.time[i]=ref.drive.time;self.episode_origin[i]=0.
            self.object_xy[i]=g.tensor(ref.object_xy);self.object_yaw[i]=ref.object_yaw
            self.previous_action[i]=g.tensor(ref.previous_action)
            grip=ref.gripper
            self.gripper_state[i]=grip.states.index(grip.state);self.detected[i]=grip.detected
            self.normal[i]=grip.normal_entry;self.opening[i]=grip.opening;self.progress[i]=grip.progress
            self.picked_up[i]=True;self.carrying[i]=True
            self.attached_relative[i]=g.tensor(grip.attached_relative);self.attached_yaw[i]=grip.attached_relative_yaw
            self.grasp_speed[i]=ref.grasp_speed;self.grasp_time[i]=ref.grasp_time
            self.object_speed[i]=ref.last_object_speed;self.object_angular_speed[i]=ref.last_object_angular_speed
            self.reset_infos[i].update(capture_seed=state['seed'],curriculum_distance_m=self.curriculum_distance,
                physical_time_s=ref.drive.time,normal_capture=True)
        self._read_arms()
        self.state()  # Materialize and check the exact held pose after all rows exist.

    def semantic_grasp_observation(self,flat):
        native=self.provider.names
        actual=self.references[0].observation_names
        if len(set(native))!=86 or not set(native)<=set(actual):raise ValueError('Unmapped native grasp features')
        by_name={name:flat[:,actual.index(name)] for name in native}
        lidar=original_lidar(self.geometry,self.pose)
        for i in range(36):by_name[f'lidar_{i}']=lidar[:,i]
        by_name['time_remaining_0']=(1-self.time/self.provider.config.duration).clamp_min(0).float()
        by_name['previous_action_0']=(2*self.previous_action[:,0].clamp(0,1)-1).float()
        return torch.stack([by_name[name] for name in native],-1)

    def observation(self,state=None):
        flat=super().observation(state)
        if self.feature_transfer:
            self._last_grasp=self.semantic_grasp_observation(flat).detach().cpu().numpy()
        return flat

    def encoded(self,flat,grasp=None):
        if not self.feature_transfer:return flat
        return {'transport':flat,'grasp':self._last_grasp.copy() if grasp is None else grasp}

    def reset(self):return self.encoded(super().reset())

    def step_wait(self):
        # Holding is symbolic. This guard detects inconsistent state or a bad
        # handoff; it does not claim to simulate friction-induced drops.
        lost=(self.picked_up&~self.delivered&(~self.carrying|(self.gripper_state!=2))).cpu().numpy()
        if self.holding_failure_flags is not None:self.holding_failure_flags|=lost
        lost_phi=goal_state(self.c,self.object_xy,self.object_yaw)[2].detach().cpu().numpy()
        self.reason[torch.as_tensor(lost,device=self.compute_device)]=7
        self._terminal_grasp={};self._in_step_wait=True
        try:obs,rewards,dones,infos=super().step_wait()
        finally:self._in_step_wait=False
        # Arrival must be recorded before automatic reset. Recover from the
        # support-history mask stored at the reset boundary, not final support.
        for i,info in enumerate(infos):
            arrived=bool(self._arrival_before_reset.get(i,self.arrived[i].item())) if dones[i] else bool(self.arrived[i].item())
            info.update(arrived=arrived,holding_failure=bool(lost[i]),phase_elapsed_s=float(info['duration_s']-(info.get('grasp_time_s') or 0.)))
            if dones[i] and not info['success']:
                remaining=self.c.duration-info['duration_s']
                extra=-remaining_failure_cost(self.c,remaining)-(abs(self.c.reward_failure)+self.c.reward_transport*float(lost_phi[i]) if lost[i] else 0.)
                rewards[i]+=extra;info['reward_components']['failure_tail']=extra
                info['episode_return']+=extra
                if 'episode' in info:info['episode']['r']+=extra
            if self.feature_transfer and dones[i]:
                terminal=info['terminal_observation']
                native=self._terminal_grasp.get(i,self._last_grasp[i]).copy()
                info['terminal_observation']={'transport':terminal,'grasp':native}
        return self.encoded(obs),rewards,dones,infos

    def step_async(self,actions):
        self._origin_before_step=np.nan_to_num(self.grasp_time.detach().cpu().numpy(),nan=0.).copy()
        self._arrival_before_reset={}
        super().step_async(actions)

    def close(self):super().close()
