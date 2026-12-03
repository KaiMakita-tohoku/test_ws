"""One shared observation/action interface and batched initial-state mixing."""
from dataclasses import dataclass
import copy
import numpy as np
import torch
from gymnasium import spaces
from .rl.multi_gpu import TorchMultiRobotEnv
from .rl.planar_grasp.transport_task import goal_state
from .state import restore,relocate,snapshot

@dataclass(frozen=True)
class Phase:
    name:str
    weights:tuple
    pickup_only:bool=False
    short_distances:tuple=(.3,.7)
    long_distances:tuple=(1.5,None)
    min_steps:int=32768
    max_steps:int=400000
    pickup_threshold:float=.65
    short_placement_threshold:float=.6
    long_placement_threshold:float=.5
    full_placement_threshold:float=.5
    advance_rule:str='evaluation'

    def __post_init__(self):
        if len(self.weights)!=3 or not np.isfinite(self.weights).all() or min(self.weights)<0 or abs(sum(self.weights)-1)>1e-9:raise ValueError('A/B/C weights must sum to one')
        if self.pickup_only and (self.weights[1] or self.weights[2]):raise ValueError('Pickup-only episodes apply to A only')
        if self.advance_rule not in ('evaluation','steps'):raise ValueError('Unknown advancement rule')
        if not 0<=self.min_steps<=self.max_steps:raise ValueError('Invalid phase budget')
        for distance in (*self.short_distances,*self.long_distances):
            if distance is not None and (not np.isfinite(distance) or distance<0):raise ValueError('Invalid object-goal distance')

DEFAULT_PHASES=(Phase('Phase1',(1.,0.,0.),pickup_only=True),Phase('Phase2',(.4,.6,0.)),
    Phase('Phase3',(.3,.4,.3)),Phase('Phase4',(.7,.1,.2)))

def failure_tail(config,seconds):
    n=max(0.,float(seconds)/config.dt);gamma=config.gamma
    flow=(config.reward_distance*config.distance_cost_cap+config.reward_time)*config.dt
    return float(flow*(n if abs(gamma-1)<1e-12 else (1-gamma**n)/(1-gamma)))

class MixedTaskEnv(TorchMultiRobotEnv):
    """One GPU-batched simulator, not a collection of policy environments.

    96 transport features + one task-completion flag, in every phase.
    No policy, checkpoint, encoder, or optimizer is owned by this class.
    """
    def __init__(self,config,robots=64,device='cpu',phase=None,bank=(),seed=42,
                 collect=False,max_bank=128,auto_reset=True,certification_device=None):
        if not hasattr(config,'reward_heading'):
            raise ValueError('CONFIGが旧版です。更新版の内蔵ソースセルとCONFIG生成セルを再実行してください。')
        self.phase=phase or DEFAULT_PHASES[0];self.bank=copy.deepcopy(list(bank))
        self.mix_rng=np.random.default_rng(seed);self.collect=collect;self.max_bank=max_bank
        self.reset_kinds=np.full(robots,'A',dtype='<U1');self.initially_held=np.zeros(robots,bool)
        self.initial_distances=[None]*robots;self.snapshots_seen=0;self.rejected_snapshots=0
        self.completed=[];self._initialized=False
        if (self.phase.weights[1] or self.phase.weights[2]) and not self.bank:raise ValueError('B/C require validated held-state templates')
        super().__init__(config,robots,device,auto_reset=auto_reset,certification_device=certification_device)
        self.observation_space=spaces.Box(-np.inf,np.inf,(97,),np.float32)
        self._initialized=True

    def observation(self,state=None):
        raw=super().observation(state)
        return torch.cat((raw,self.pickup_only[:,None].to(raw.dtype)),dim=1)

    def _reset_indices(self,indices,seeds=None):
        super()._reset_indices(indices,seeds)
        for offset,i in enumerate(indices):
            kind=str(self.mix_rng.choice(['A','B','C'],p=self.phase.weights))
            self.reset_kinds[i]=kind;self.initially_held[i]=kind!='A';self.initial_distances[i]=None
            self.pickup_only[i]=bool(self.phase.pickup_only and kind=='A')
            self.episode_limit[i]=min(15.,self.c.duration) if self.pickup_only[i] else self.c.duration
            if kind!='A':
                distances=self.phase.short_distances if kind=='B' else self.phase.long_distances
                distance=distances[int(self.mix_rng.integers(len(distances)))];self.initial_distances[i]=distance
                template=self.bank[int(self.mix_rng.integers(len(self.bank)))]
                state=relocate(template,self.c,distance,self.mix_rng)
                ref=self.references[i];restore(ref,state);g=self.geometry
                self.pose[i]=g.tensor(ref.drive.base_pose);self.velocity[i]=g.tensor([ref.drive.speed,ref.drive.yaw_rate])
                self.time[i]=ref.drive.time
                if self.time[i]>=self.episode_limit[i]:raise ValueError('Held reset has no remaining task time')
                self.previous_action[i]=g.tensor(ref.previous_action)
                self.object_xy[i]=g.tensor(ref.object_xy);self.object_yaw[i]=ref.object_yaw
                grip=ref.gripper
                self.gripper_state[i]=2;self.normal[i]=grip.normal_entry;self.detected[i]=grip.detected
                self.opening[i]=grip.opening;self.progress[i]=grip.progress
                self.picked_up[i]=True;self.carrying[i]=True
                self.attached_relative[i]=g.tensor(grip.attached_relative);self.attached_yaw[i]=grip.attached_relative_yaw
                self.grasp_speed[i]=ref.grasp_speed;self.grasp_time[i]=ref.grasp_time
                self.object_speed[i]=ref.last_object_speed;self.object_angular_speed[i]=ref.last_object_angular_speed
            self.reset_infos[i].update(initial_kind=kind,initially_held=kind!='A',phase=self.phase.name,
                object_goal_distance_m=self.initial_distances[i])
        self._read_arms();self.state()
        ids=torch.as_tensor(indices,device=self.compute_device,dtype=torch.long)
        gap=goal_state(self.c,self.object_xy,self.object_yaw)[0]
        self.min_gap[ids]=gap[ids]

    def configure_phase(self,phase):
        if (phase.weights[1] or phase.weights[2]) and not self.bank:raise ValueError('No valid held-state bank')
        self.phase=phase
        # Called between PPO rollouts only. A new episode uses the new mixture;
        # weights, value network, optimizer and PPO counters are never replaced.

    def on_capture(self,mask,pre_relative):
        ids=torch.nonzero(mask,as_tuple=False).flatten().cpu().tolist()
        if not ids:return
        self.pre_grasp_lateral[mask]=pre_relative[mask,1]
        if not self.collect:return
        for i in ids:
            ref=self.references[i];g=self.geometry
            ref.drive.base_pose=self.pose[i].detach().cpu().numpy().copy()
            ref.drive.speed=float(self.velocity[i,0]);ref.drive.yaw_rate=float(self.velocity[i,1]);ref.drive.time=float(self.time[i])
            ref.object_xy=self.object_xy[i].detach().cpu().numpy().copy();ref.object_yaw=float(self.object_yaw[i])
            ref.previous_action=self.previous_action[i].detach().cpu().numpy().copy()
            ref.grasp_speed=float(self.grasp_speed[i]);ref.grasp_time=float(self.grasp_time[i]);ref.sync()
            try:
                if ref.drive.time>=self.c.duration-self.c.dt:raise ValueError('Capture leaves too little task time')
                state=snapshot(ref,'current_single_policy',-1-self.snapshots_seen)
                # Codec validation is cheap relative to a certified capture;
                # collision/attachment mismatches cannot poison later resets.
                from .state import validate_hold
                validate_hold(ref,state,sweep=self.c.arm_dt)
            except (ValueError,AssertionError):self.rejected_snapshots+=1;continue
            self.snapshots_seen+=1
            if len(self.bank)<self.max_bank:self.bank.append(state)
            else:self.bank[int(self.mix_rng.integers(len(self.bank)))]=state

    def step_wait(self):
        # Raw simulator reason 7 is a non-bootstrap terminal holding failure.
        lost=(self.picked_up&~self.delivered&(~self.carrying|(self.gripper_state!=2)|~self.normal)).detach().cpu().numpy()
        phi=goal_state(self.c,self.object_xy,self.object_yaw)[2].detach().cpu().numpy()
        self.reason[torch.as_tensor(lost,device=self.compute_device)]=7
        kinds=self.reset_kinds.copy();held=self.initially_held.copy();phase_name=self.phase.name
        obs,rewards,dones,infos=super().step_wait()
        for i,info in enumerate(infos):
            reason=info['reason'];info.update(initial_kind=kinds[i],initially_held=bool(held[i]),phase=phase_name,
                holding_failure=bool(lost[i]),normal_pickup_new=bool(info['pickup_success'] and not held[i]),
                full_task_success=bool(info['placed']),training_success=reason in ('success','pickup_complete'))
            info['success']=bool(info['placed'])
            if lost[i]:
                penalty=-abs(self.c.reward_failure)-self.c.reward_transport*float(phi[i])
                rewards[i]+=penalty;info['episode_return']+=penalty
                info['reward_components']['holding_failure']=penalty
            if dones[i] and reason not in ('success','pickup_complete'):
                remaining=info['episode_deadline_s']-info['duration_s']
                extra=-failure_tail(self.c,remaining)
                # Failure terminals must be no cheaper than the timeout floor.
                floor=max(abs(self.c.reward_timeout),abs(self.c.reward_failure))
                base=abs(self.c.reward_failure) if lost[i] else abs(sum(info['reward_components'].get(k,0.) for k in ('collision','failure','finger_penetration','timeout')))
                extra-=max(0.,floor-base)
                rewards[i]+=extra;info['episode_return']+=extra
                info['reward_components']['failure_tail']=extra
            if dones[i]:
                info['episode']['r']=info['episode_return']
                info['TimeLimit.truncated']=False
                # Boundary, including timeout, is intrinsic to the task clock.
                self.completed.append(copy.deepcopy({k:v for k,v in info.items() if k!='terminal_observation'}))
        return obs,rewards,dones,infos
