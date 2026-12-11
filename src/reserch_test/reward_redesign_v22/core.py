"""Component critic and PPO update. The simulator remains the v21 simulator."""
import hashlib
import numpy as np
import torch as th
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.callbacks import BaseCallback

HEADS=('approach','grasp','transport','safety_time')
GROUPS=(('broad_distance','broad_front','broad_entry'),('ir_first','grasp'),('carry_dense','goal'))
MIXES=((1,1,1,1),(2,1,1,1),(1,2,1,1),(2,2,1,1),(1,1,1,2),(2,2,1,2))


def split_reward(parts):
    selected=[sum(parts[k] for k in group) for group in GROUPS]
    used=set().union(*GROUPS)
    return np.asarray([*selected,sum(v for k,v in parts.items() if k not in used)],dtype=np.float32)


def gae(reward,value,next_value,done,gamma=.995,lam=.95):
    td=reward+gamma*next_value-value
    advantage=np.empty_like(td)
    tail=np.zeros_like(td[0])
    for k in range(len(td)-1,-1,-1):
        tail=td[k]+gamma*lam*(~done[k])[...,None]*tail
        advantage[k]=tail
    return advantage,td


def mix(adv,reward,alpha=MIXES[0],floor=.25,clip=5.,mode='confidence',final_normalize=False):
    flat=adv.reshape(-1,4)
    mean,std=flat.mean(0),flat.std(0)
    norm=(adv-mean)/np.maximum(std,floor)
    if mode!='always':
        norm=np.clip(norm,-clip,clip)
    reliability=np.ones(4)
    if mode=='confidence':
        events=(reward.reshape(-1,4)[:,1:3]>0).sum(0)
        reliability[1:3]=.2+.8*np.sqrt(events/(events+8))*std[1:3]/np.maximum(std[1:3],floor)
    combined=norm@(np.asarray(alpha)*reliability)
    if final_normalize:
        combined=(combined-combined.mean())/max(combined.std(),1e-8)
    return combined.astype(np.float32),norm,dict(mean=mean.tolist(),std=std.tolist(),reliability=reliability.tolist())


class ValueHeads(nn.Linear):
    def forward(self, x):
        return super().forward(x).sum(-1,keepdim=True)

    def components(self,x):
        return super().forward(x)


class HeadPolicy(ActorCriticPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.value_net=ValueHeads(self.mlp_extractor.latent_dim_vf,4)
        self.init_weights(self.value_net,gain=1.)
        self.optimizer=self.optimizer_class(self.parameters(),lr=lr_schedule(1),**self.optimizer_kwargs)

    def component_values(self,obs):
        features=self.extract_features(obs,self.vf_features_extractor)
        return self.value_net.components(self.mlp_extractor.forward_critic(features))


def actor_state(policy):
    return {k:v for k,v in policy.state_dict().items()
            if k.startswith(('features_extractor.','pi_features_extractor.','mlp_extractor.policy_net.','action_net.')) or k=='log_std'}


def actor_hash(policy):
    h=hashlib.sha256()
    for k,v in sorted(actor_state(policy).items()):
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def flatten(x):
    return x.swapaxes(0,1).reshape(-1,*x.shape[2:])


def gradients(policy,obs,actions,advantages,combined):
    named=[(k,p) for k,p in policy.named_parameters() if k in actor_state(policy)]
    all_grads=[]
    output_rows=[]
    layers=[]
    # Fixed sampled actions and the same pre-update distribution on every head.
    for i in range(6):
        _,lp,_=policy.evaluate_actions(obs,actions)
        a=advantages[:,i] if i<4 else advantages.sum(1) if i==4 else combined
        g=th.autograd.grad((lp*a).mean(),[p for _,p in named],allow_unused=True)
        layers.append({k:float(v.norm()) for (k,_),v in zip(named,g) if v is not None})
        action_grad=next(v for (k,_),v in zip(named,g) if k=='action_net.weight')
        output_rows.append(dict(forward=float(action_grad[0].norm()),arm=float(action_grad[2:].norm())))
        all_grads.append(th.cat([(v if v is not None else th.zeros_like(p)).flatten() for (_,p),v in zip(named,g)]))
    matrix=th.stack(all_grads)
    norm=matrix.norm(dim=1)
    unit=matrix/norm.clamp_min(1e-12)[:,None]
    return dict(names=[*HEADS,'sum','actor'],norm=norm.tolist(),cosine=(unit@unit.T).tolist(),layers=layers,output_rows=output_rows)


class MultiPPO(PPO):
    mixing=None

    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        data=self.component_data
        raw=th.as_tensor(flatten(data['advantages']),device=self.device)
        targets=th.as_tensor(flatten(data['head_returns']),device=self.device)
        combined=th.as_tensor(flatten(data['actor_advantage']),device=self.device)
        buffer=self.rollout_buffer
        obs=th.as_tensor(flatten(buffer.observations),device=self.device)
        actions=th.as_tensor(flatten(buffer.actions),device=self.device)
        old=th.as_tensor(flatten(buffer.log_probs),device=self.device).flatten()
        probe=np.linspace(0,len(obs)-1,min(len(obs),256),dtype=int)
        data['gradient']=gradients(self.policy,obs[probe],actions[probe],raw[probe],combined[probe])
        before={k:v.detach().clone() for k,v in actor_state(self.policy).items()}
        metrics=[]
        critic_gradient=[]
        indices_log,adv_log=[],[]
        clip=self.clip_range(self._current_progress_remaining)
        for _ in range(self.n_epochs):
            order=np.random.permutation(len(obs))
            for start in range(0,len(obs),self.batch_size):
                idx=order[start:start+self.batch_size]
                _,lp,entropy=self.policy.evaluate_actions(obs[idx],actions[idx])
                value=self.policy.component_values(obs[idx])
                adv=combined[idx]
                if self.mixing is None and len(idx)>1:
                    adv=(adv-adv.mean())/(adv.std()+1e-8)
                ratio=(lp-old[idx]).exp()
                loss_policy=-th.minimum(ratio*adv,ratio.clamp(1-clip,1+clip)*adv).mean()
                loss_head=(value-targets[idx]).square().mean(0)
                loss_entropy=lp.mean() if entropy is None else -entropy.mean()
                loss=loss_policy+self.vf_coef*loss_head.mean()+self.ent_coef*loss_entropy
                self.policy.optimizer.zero_grad()
                loss.backward()
                critic_gradient.append(self.policy.value_net.weight.grad.detach().norm(dim=1).cpu().numpy())
                norm=nn.utils.clip_grad_norm_(self.policy.parameters(),self.max_grad_norm)
                self.policy.optimizer.step()
                delta=lp-old[idx]
                metrics.append([float(loss_policy.detach()),float(loss_entropy.detach()),float(norm),
                                float(((ratio-1)-delta).detach().mean()),
                                float(((ratio-1).abs()>clip).float().mean()),*loss_head.detach().tolist()])
                indices_log.append(idx)
                adv_log.append(adv.detach().cpu().numpy())
            self._n_updates+=1
        data['minibatch_indices']=np.concatenate(indices_log)
        data['minibatch_advantage']=np.concatenate(adv_log)
        data['minibatch_offsets']=np.r_[0,np.cumsum([len(i) for i in indices_log])]
        data['ppo']=dict(zip(('policy_loss','entropy_loss','gradient_norm','approx_kl','clip_fraction',*HEADS),
                             np.mean(metrics,axis=0).tolist()))
        data['ppo']['critic_output_gradient_norm']=np.mean(critic_gradient,axis=0).tolist()
        data['ppo']['actor_update_norm']=float(th.stack([(v-before[k]).norm().square() for k,v in actor_state(self.policy).items()]).sum().sqrt())
        error=data['head_returns']-data['head_values']
        variance=np.var(data['head_returns'],axis=(0,1))
        data['ppo']['explained_variance']=[float(1-e/v) if v>0 else None for e,v in zip(error.var(axis=(0,1)),variance)]

    def _excluded_save_params(self):
        return super()._excluded_save_params()+['component_data']


class Capture(BaseCallback):
    def _on_rollout_start(self):
        self.rows=[]
        self.batches=[]

    def _on_step(self):
        infos=self.locals['infos']
        components=np.array([split_reward(i['reward_components']) for i in infos])
        raw=self.locals['rewards'].copy()
        np.testing.assert_allclose(components.sum(1),raw,atol=5e-6)
        done=self.locals['dones'].copy()
        next_obs=self.locals['new_obs'].copy()
        next_value=np.zeros_like(components)
        with th.no_grad():
            obs=self.model._last_obs.copy()
            actor_obs=self.model.policy.obs_to_tensor(obs)[0]
            dist=self.model.policy.get_distribution(actor_obs).distribution
            mean=dist.mean.cpu().numpy()
            std=dist.stddev.cpu().numpy()
            if isinstance(self.model,MultiPPO):
                value=self.model.policy.component_values(actor_obs).cpu().numpy()
                next_value=self.model.policy.component_values(self.model.policy.obs_to_tensor(next_obs)[0]).cpu().numpy()
                for j,i in enumerate(infos):
                    if done[j] and i.get('TimeLimit.truncated'):
                        terminal=self.model.policy.obs_to_tensor(i['terminal_observation'])[0]
                        next_value[j]=self.model.policy.component_values(terminal).cpu().numpy()[0]
                    elif done[j]:
                        next_value[j]=0.
            else:
                value=self.locals['values'].cpu().numpy()
        self.rows.append(dict(observations=obs,next_obs=next_obs,raw_reward=raw,head_rewards=components,
             head_values=value,head_next_values=next_value,done=done,actor_mean=mean,actor_std=std,
             elapsed=[i['step_elapsed'] for i in infos],distance=[i['ee_distance_m'] for i in infos],
             phase=[i['task_phase'] for i in infos],
             held=[i['sensor_grasp'] for i in infos],truth_held=[i.get('truth_held',False) for i in infos],
             relative=[i['grasp_relative_xy'] for i in infos],ee_position=[i['ee_xyz'] for i in infos],
             goal_distance=[i['transport_distance_m'] for i in infos],speed=[i['base_speed'] for i in infos],
             yaw_rate=[i['base_angular_velocity'] for i in infos],
             safety=[i['safety_cost'] for i in infos],reason=[i['reason'] for i in infos],
             entry=[i['current_entry'] for i in infos],ir=[i['ir_break_detected'] for i in infos],
             grasp=[i['reward_components']['grasp']>0 for i in infos],
             reward_components=[list(i['reward_components'].values()) for i in infos],
             truncated=[bool(i.get('TimeLimit.truncated')) for i in infos],
             terminal_observation=[i.get('terminal_observation',np.zeros(obs.shape[1])) for i in infos]))
        self.names=list(infos[0]['reward_components'])
        return True

    def _on_rollout_end(self):
        data={k:np.asarray([row[k] for row in self.rows]) for k in self.rows[0]}
        b=self.model.rollout_buffer
        data.update(actions=b.actions.copy(),episode_starts=b.episode_starts.copy(),
                    log_probs=b.log_probs.copy(),buffer_rewards=b.rewards.copy(),
                    reward_component_names=np.asarray(self.names))
        data['clipped_actions']=np.clip(data['actions'],self.model.action_space.low,self.model.action_space.high)
        if isinstance(self.model,MultiPPO):
            adv,td=gae(data['head_rewards'],data['head_values'],data['head_next_values'],data['done'])
            np.testing.assert_allclose(adv.sum(-1),b.advantages,atol=8e-5,rtol=2e-5)
            data.update(advantages=adv,td=td,head_returns=adv+data['head_values'])
            if self.model.mixing is None:
                data['actor_advantage']=adv.sum(-1)
            else:
                mixed,normalized,stats=mix(adv,data['head_rewards'],**self.model.mixing)
                data.update(actor_advantage=mixed,normalized_heads=normalized,normalization=stats)
            self.model.component_data=data
        else:
            data.update(advantages=b.advantages.copy(),returns=b.returns.copy(),actor_advantage=b.advantages.copy())
        self.data=data
