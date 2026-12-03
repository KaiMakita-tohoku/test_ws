"""One shared observation/action interface and batched initial-state mixing."""
from dataclasses import dataclass
import copy,hashlib,json,warnings
import numpy as np
import torch
from gymnasium import spaces
from .rl.multi_gpu import TorchMultiRobotEnv
from .rl.planar_grasp.transport_task import goal_state
from .state import restore,relocate,snapshot,numeric,ResetGenerationError
from .bank import StateBank
from .experiment_logs import emit,scope
from .validation import positive_int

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
        for threshold in (self.pickup_threshold,self.short_placement_threshold,self.long_placement_threshold,self.full_placement_threshold):
            if not np.isfinite(threshold) or not 0<=threshold<=1:raise ValueError('Invalid success threshold')
        if not self.short_distances or not self.long_distances:raise ValueError('Empty distance candidates')
        for value in (self.min_steps,self.max_steps):
            if isinstance(value,bool) or not isinstance(value,int):raise ValueError('Integer step budget required')
        if self.max_steps<=0:raise ValueError('Positive max_steps required')
        for distance in (*self.short_distances,*self.long_distances):
            if distance is not None and (not np.isfinite(distance) or distance<=0):raise ValueError('Invalid object-goal distance')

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
                 collect=False,max_bank=128,auto_reset=True,certification_device=None,
                 reset_attempts=8,relocate_attempts=32,bank_config=None,reset_warning_rate=.1,
                 reset_stop_rate=.8,reset_stop_windows=3,evaluation=False):
        if not hasattr(config,'reward_heading'):
            raise ValueError('CONFIGが旧版です。更新版の内蔵ソースセルとCONFIG生成セルを再実行してください。')
        self.phase=phase or DEFAULT_PHASES[0]
        self.bank=StateBank(bank,max_bank=max_bank,**(bank_config or {}))
        self.evaluation=evaluation;self.reset_attempts=positive_int(reset_attempts,'reset_attempts')
        self.relocate_attempts=positive_int(relocate_attempts,'relocate_attempts')
        self.reset_warning_rate=reset_warning_rate;self.reset_stop_rate=reset_stop_rate
        self.reset_stop_windows=positive_int(reset_stop_windows,'reset_stop_windows');self.bad_reset_windows=0
        self._health_requests=0;self._health_fallbacks=0;self._health_generation_failures=0
        if not np.isfinite([reset_warning_rate,reset_stop_rate]).all() or not 0<=reset_warning_rate<=reset_stop_rate<=1:raise ValueError('Invalid reset failure thresholds')
        self.initial_metadata=[{} for _ in range(robots)]
        self.requested_kinds=np.full(robots,'A',dtype='<U1')
        self.reset_counts={k:{'starts':0,'reset_requests':0,'generation_failures':0,'fallbacks':0} for k in ('A','B','C')}
        self.transition_counts={k:0 for k in ('A','B','C')};self.update_log=[]
        self.reset_diagnostics=[]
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
        # Training assigns fresh independent episode seeds; evaluation supplies
        # exact seeds. Every random choice for an episode uses this one RNG.
        episode_seeds=[int(self.mix_rng.integers(0,2**32-1)) if seeds is None or seeds[offset] is None else int(seeds[offset]) for offset in range(len(indices))]
        self._reset_log_context={i:{'requested_kind':('A' if self.evaluation and not self._initialized else str(np.random.default_rng(seed).choice(['A','B','C'],p=self.phase.weights))),
            'evaluation_seed':seed,'phase':self.phase.name,'reset_role':'base_for_selected_kind'} for i,seed in zip(indices,episode_seeds)}
        super()._reset_indices(indices,episode_seeds)
        for offset,i in enumerate(indices):
            rng=np.random.default_rng(episode_seeds[offset])
            requested='A' if self.evaluation and not self._initialized else str(rng.choice(['A','B','C'],p=self.phase.weights));kind=requested
            self.reset_counts[requested]['reset_requests']+=1
            self.requested_kinds[i]=requested;distance=None;template_id=None;failure_count=0
            self.pickup_only[i]=bool(self.phase.pickup_only and kind=='A')
            self.episode_limit[i]=min(15.,self.c.duration) if self.pickup_only[i] else self.c.duration
            if kind!='A':
                distances=self.phase.short_distances if kind=='B' else self.phase.long_distances
                distance=distances[int(rng.integers(len(distances)))];state=None;excluded=set()
                for attempt in range(self.reset_attempts):
                    if len(excluded)>=len({s['seed'] for s in self.bank}):excluded.clear()
                    template=self.bank.sample(rng,exclude_ids=excluded);excluded.add(template['seed'])
                    emit('reset_attempt',requested_kind=requested,evaluation_seed=episode_seeds[offset],template_id=template['seed'],attempt=attempt+1,phase=self.phase.name)
                    try:
                        with scope(requested_kind=requested,evaluation_seed=episode_seeds[offset],template_id=template['seed'],phase=self.phase.name):
                            state=relocate(template,self.c,distance,rng,self.relocate_attempts,validator=self.references[i])
                        template_id=template['seed'];break
                    except ResetGenerationError as error:
                        emit('reset_failure',requested_kind=requested,evaluation_seed=episode_seeds[offset],template_id=template['seed'],status='failed',reason=str(error),phase=self.phase.name)
                        failure_count+=1
                if state is None:
                    if self.evaluation:raise ResetGenerationError(f'Evaluation seed {episode_seeds[offset]}: cannot generate {requested}; fallback prohibited')
                    kind='A';self.reset_counts[requested]['fallbacks']+=1
                    self.references[i].reset(seed=episode_seeds[offset])
                else:restore(self.references[i],state)
            self.reset_counts[requested]['generation_failures']+=failure_count
            self.reset_kinds[i]=kind;self.initially_held[i]=kind!='A';self.initial_distances[i]=distance if kind!='A' else None
            self.pickup_only[i]=bool(self.phase.pickup_only and kind=='A')
            self.sync_from_reference([i])
            ref=self.references[i]
            metadata={'evaluation_seed':episode_seeds[offset],'template_id':template_id,
                'requested_initial_kind':requested,'initial_kind':kind,'initially_held':kind!='A',
                'base_pose':ref.drive.base_pose.tolist(),'base_velocity':[ref.drive.speed,ref.drive.yaw_rate],
                'joint_q':ref.arm.q.tolist(),'joint_qd':ref.arm.qd.tolist(),'joint_qdd':ref.arm.qdd.tolist(),
                'arm_reference_q':ref.arm.reference.q.tolist(),
                'arm_plan':None if ref.arm.plan is None else {'coeff':ref.arm.plan.coeff.tolist(),'elapsed':ref.arm.elapsed},
                'object_pose':[*ref.object_xy.tolist(),ref.object_yaw],
                'attachment':None if ref.gripper.attached_relative is None else ref.gripper.attached_relative.tolist(),
                'destination':list(getattr(self.reward_cfg,'goal',self.c.destination_table_pose) if hasattr(self,'reward_cfg') else self.c.destination_table_pose),'initial_time_s':ref.drive.time,
                'remaining_time_s':float(self.episode_limit[i])-ref.drive.time,
                'generation_failures':failure_count,'fallback':kind!=requested}
            if kind!='A':metadata['time_feasibility']=state['time_feasibility']
            metadata['initial_state_hash']=hashlib.sha256(json.dumps(numeric(metadata),sort_keys=True,allow_nan=False).encode()).hexdigest()
            self.initial_metadata[i]=copy.deepcopy(metadata)
            self.reset_infos[i].update(metadata,phase=self.phase.name,object_goal_distance_m=self.initial_distances[i])
        self._read_arms();self.state()
        ids=torch.as_tensor(indices,device=self.compute_device,dtype=torch.long)
        gap=goal_state(self.c,self.object_xy,self.object_yaw)[0];self.min_gap[ids]=gap[ids]
        for i in indices:
            self.initial_metadata[i]['initial_transport_distance_m']=float(gap[i])
            self.initial_metadata[i].pop('initial_state_hash',None)
            self.initial_metadata[i]['initial_state_hash']=hashlib.sha256(json.dumps(numeric(self.initial_metadata[i]),sort_keys=True,allow_nan=False).encode()).hexdigest()
            self.reset_infos[i].update(copy.deepcopy(self.initial_metadata[i]))
            m=self.initial_metadata[i]
            if m['requested_initial_kind']=='A':emit('reset_attempt',requested_kind='A',evaluation_seed=m['evaluation_seed'],attempt=1,phase=self.phase.name)
            emit('initial_reset',requested_kind=m['requested_initial_kind'],actual_kind=m['initial_kind'],
                phase=self.phase.name,evaluation_seed=m['evaluation_seed'],template_id=m['template_id'],
                remaining_time_s=m['remaining_time_s'],fallback=m['fallback'],initial_state_hash=m['initial_state_hash'],
                initial_state=m,evaluation=self.evaluation,collect=self.collect)

    def sync_from_reference(self,indices):
        """Reset-only CPU -> tensor transfer; controller/audit own CPU internals."""
        for i in indices:
            ref=self.references[i];g=self.geometry;grip=ref.gripper
            self.wheel_angles[i]=g.tensor([ref.drive.wheel_angles[k] for k in self.wheel_names])
            self.pose[i]=g.tensor(ref.drive.base_pose);self.velocity[i]=g.tensor([ref.drive.speed,ref.drive.yaw_rate]);self.time[i]=ref.drive.time
            self.previous_action[i]=g.tensor(ref.previous_action);self.object_xy[i]=g.tensor(ref.object_xy);self.object_yaw[i]=ref.object_yaw
            self.gripper_state[i]=grip.states.index(grip.state);self.normal[i]=grip.normal_entry
            self.penetration[i]=grip.penetration is not None;self.escaped[i]=grip.escaped
            self.delivered[i]=ref.delivered;self.placed[i]=ref.placed;self.placement_elapsed[i]=ref.placement_elapsed
            self.length[i]=ref.length;self.returns[i]=ref.episode_return;self.reason[i]=self.reasons.index(ref.reason)
            self.detected[i]=grip.detected;self.opening[i]=grip.opening;self.progress[i]=grip.progress
            self.picked_up[i]=ref.picked_up;self.carrying[i]=grip.attached_relative is not None
            if grip.attached_relative is not None:
                self.attached_relative[i]=g.tensor(grip.attached_relative);self.attached_yaw[i]=grip.attached_relative_yaw
            if ref.grasp_speed is not None:self.grasp_speed[i]=ref.grasp_speed
            if ref.grasp_time is not None:self.grasp_time[i]=ref.grasp_time
            self.object_speed[i]=ref.last_object_speed;self.object_angular_speed[i]=ref.last_object_angular_speed

    def sync_to_reference(self,indices):
        """GPU geometry is authoritative; CPU arm plan and exact audit stay owned there."""
        if not indices:return
        packed=torch.cat((self.pose,self.velocity,self.time[:,None],self.previous_action,self.object_xy,self.object_yaw[:,None],
            self.grasp_speed[:,None],self.grasp_time[:,None],self.object_speed[:,None],self.object_angular_speed[:,None],
            self.placement_elapsed[:,None],self.length[:,None],self.returns[:,None],self.attached_relative,self.attached_yaw[:,None]),-1)[indices].detach().cpu().numpy()
        wheels=self.wheel_angles[indices].detach().cpu().numpy()
        flags=torch.stack((self.picked_up,self.carrying,self.delivered,self.placed,self.normal,self.gripper_state,self.detected,self.penetration,self.reason),-1)[indices].detach().cpu().numpy()
        for i,row,flag,wheel in zip(indices,packed,flags,wheels):
            ref=self.references[i];ref.drive.base_pose=row[:3].copy();ref.drive.speed,ref.drive.yaw_rate,ref.drive.time=map(float,row[3:6])
            ref.drive.wheel_angles=dict(zip(self.wheel_names,map(float,wheel)))
            ref.previous_action=row[6:11].copy();ref.object_xy=row[11:13].copy();ref.object_yaw=float(row[13])
            ref.grasp_speed=None if np.isnan(row[14]) else float(row[14]);ref.grasp_time=None if np.isnan(row[15]) else float(row[15])
            ref.last_object_speed,ref.last_object_angular_speed,ref.placement_elapsed,ref.length,ref.episode_return=map(float,row[16:21])
            ref.picked_up=bool(flag[0]);ref.delivered=bool(flag[2]);ref.placed=bool(flag[3])
            grip=ref.gripper;grip.normal_entry=bool(flag[4]);grip.state=grip.states[int(flag[5])];grip.detected=bool(flag[6])
            grip.attached_relative=row[21:23].copy() if flag[1] else None;grip.attached_relative_yaw=float(row[23]) if flag[1] else None
            grip.geometric_grasp=bool(flag[1]);grip.closed=bool(flag[1])
            ref.reason=self.reasons[int(flag[8])];ref.done=bool(flag[8]);ref.sync()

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
            self.sync_to_reference([i]);ref=self.references[i]
            try:
                if ref.drive.time>=self.c.duration-self.c.dt:raise ValueError('Capture leaves too little task time')
                state=snapshot(ref,'current_single_policy',-1-self.snapshots_seen)
                # Codec validation is cheap relative to a certified capture;
                # collision/attachment mismatches cannot poison later resets.
                from .state import validate_hold
                validate_hold(ref,state,sweep=self.c.arm_dt)
            except ValueError:self.rejected_snapshots+=1;continue
            self.snapshots_seen+=1
            self.bank.add(state,self.mix_rng)

    def _augment_rewards(self,rewards,new_reason,active):
        # Holding loss is charged once by the common reason==7 failure reward.
        # The common PBRS closes the current potential once, with no child fixup.
        remaining=(self.episode_limit-self.time).clamp_min(0)/self.c.dt
        flow=(self.c.reward_distance*self.c.distance_cost_cap+self.c.reward_time)*self.c.dt
        tail=flow*(remaining if abs(self.c.gamma-1)<1e-12 else (1-self.c.gamma**remaining)/(1-self.c.gamma))
        failure=active&(new_reason!=0)&(new_reason!=1)&(new_reason!=8)
        base=rewards[:,5:9].sum(-1).abs()
        floor=max(abs(self.c.reward_timeout),abs(self.c.reward_failure))
        extra=-tail-(floor-base).clamp_min(0)
        rewards[:,-1]=torch.where(failure,extra,0)
        return rewards

    def _augment_info(self,index,info,done):
        held=bool(self.initially_held[index]);reason=info['reason']
        info.update(initial_kind=str(self.reset_kinds[index]),requested_initial_kind=str(self.requested_kinds[index]),
            initially_held=held,phase=self.phase.name,holding_failure=reason=='holding_failure',
            normal_pickup_new=bool(info['pickup_success'] and not held),full_task_success=bool(info['placed']),
            training_success=reason in ('success','pickup_complete'),initial_state=copy.deepcopy(self.initial_metadata[index]))
        info['success']=bool(info['placed'])
        if done and not self._needs_reset[index]:self.completed.append(copy.deepcopy({k:v for k,v in info.items() if k!='terminal_observation'}))

    def step_wait(self):
        # Classify BEFORE reset: each accepted transition belongs to its source episode.
        kinds=self.reset_kinds.copy();live=(self.reason==0).detach().cpu().numpy()
        first=(self.episode_steps==0).detach().cpu().numpy()
        for kind in ('A','B','C'):
            self.transition_counts[kind]+=int(np.sum(live&(kinds==kind)))
            self.reset_counts[kind]['starts']+=int(np.sum(live&first&(kinds==kind)))
        return super().step_wait()

    def accounting(self,start_counts,start_transitions,episodes):
        from .training import summarize
        transitions={k:self.transition_counts[k]-start_transitions.get(k,0) for k in ('A','B','C')}
        total=sum(transitions.values());result={}
        for kind in ('A','B','C'):
            rows=[r for r in episodes if r['initial_kind']==kind]
            result[kind]={**summarize(rows),'episode_starts':self.reset_counts[kind]['starts']-start_counts.get(kind,{}).get('starts',0),
                'episode_ends':len(rows),'transitions':transitions[kind],'transition_fraction':transitions[kind]/max(1,total),
                'mean_episode_steps':float(np.mean([r['episode']['l'] for r in rows])) if rows else None,
                'mean_episode_return':float(np.mean([r['episode_return'] for r in rows])) if rows else None,
                'generation_failures':self.reset_counts[kind]['generation_failures']-start_counts.get(kind,{}).get('generation_failures',0),
                'fallbacks':self.reset_counts[kind]['fallbacks']-start_counts.get(kind,{}).get('fallbacks',0)}
        return {'total_transitions':total,'by_initial_state':result}

    def reset_health(self):
        starts=sum(v['reset_requests'] for v in self.reset_counts.values())
        failures=sum(v['fallbacks'] for v in self.reset_counts.values())
        window_requests=starts-self._health_requests;window_failures=failures-self._health_fallbacks
        self._health_requests=starts;self._health_fallbacks=failures
        generation_failures=sum(v['generation_failures'] for v in self.reset_counts.values())
        window_generation_failures=generation_failures-self._health_generation_failures
        self._health_generation_failures=generation_failures
        rate=window_failures/max(1,window_requests)
        generation_rate=window_generation_failures/max(1,window_requests+window_generation_failures)
        unhealthy=max(rate,generation_rate)
        if unhealthy>self.reset_warning_rate:warnings.warn(f'Held reset generation failure rate {generation_rate:.1%}, fallback rate {rate:.1%}',RuntimeWarning)
        self.bad_reset_windows=self.bad_reset_windows+1 if window_requests>=20 and unhealthy>self.reset_stop_rate else 0
        return {'fallback_rate':rate,'generation_failure_rate':generation_rate,'window_requests':window_requests,'window_fallbacks':window_failures,'stop_requested':self.bad_reset_windows>=self.reset_stop_windows}

    def close(self):
        super().close()
