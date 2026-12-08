"""PPO-Lagrangian using SB3's reward collector and clipped policy update."""
import math
import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.utils import explained_variance

UNSAFE=('body_collision','finger_penetration','out_of_bounds')


def dual_update(multiplier,rate,observed,limit,cap):
    return float(np.clip(multiplier+rate*(observed-limit),0.,cap))


def cost_gae(cost,values,next_values,done,gae_lambda):
    advantage=np.zeros_like(cost)
    running=np.zeros(cost.shape[1],dtype=cost.dtype)
    for t in range(len(cost)-1,-1,-1):
        running=cost[t]+next_values[t]-values[t]+gae_lambda*(~done[t])*running
        advantage[t]=running
    return advantage,advantage+values


def finite(value):
    value=float(value)
    return value if math.isfinite(value) else None


def summary(arr):
    return dict(mean=float(np.mean(arr)),std=float(np.std(arr)),
                quantiles=np.quantile(arr,[.05,.5,.95]).tolist())


class CollectCosts(BaseCallback):
    def _on_rollout_start(self):
        self.costs=[]
        self.observations=[]
        self.done=[]
        self.trunc=[]
        self.reasons=dict.fromkeys(UNSAFE,0)
        self.completed=[]
        self.terminal_values=[]
        if self.model.pending_episode_cost is None:
            self.model.pending_episode_cost=np.zeros(self.training_env.num_envs,dtype=np.float32)

    def _on_step(self):
        done=np.asarray(self.locals['dones'],dtype=bool)
        infos=self.locals['infos']
        reasons=[info.get('reason') if ended else None for info,ended in zip(infos,done)]
        cost=np.asarray([float(reason in UNSAFE) for reason in reasons],dtype=np.float32)
        truncated=np.array([bool(ended and info.get('TimeLimit.truncated',False)) for info,ended in zip(infos,done)])
        tail=np.zeros_like(cost)
        ids=np.flatnonzero(truncated)
        if len(ids):
            with torch.no_grad():
                tail[ids]=self.model.cost_values(np.asarray([infos[i]['terminal_observation'] for i in ids]))
        self.costs.append(cost)
        self.terminal_values.append(tail)
        self.done.append(done.copy())
        self.trunc.append(truncated)
        self.observations.append(np.array(self.model._last_obs,copy=True))
        accumulator=self.model.pending_episode_cost
        accumulator+=cost
        self.completed.extend(accumulator[done&~truncated].tolist())
        accumulator[done]=0.
        for reason in UNSAFE:
            self.reasons[reason]+=reasons.count(reason)
        return True

    def _on_rollout_end(self):
        model=self.model
        obs=np.asarray(self.observations)
        with torch.no_grad():
            values=model.cost_values(obs.reshape(-1,obs.shape[-1])).reshape(obs.shape[:2])
            next_last=model.cost_values(self.locals['new_obs'])
        done=np.array(self.done)
        next_values=np.vstack((values[1:],next_last))
        next_values=np.where(done,np.asarray(self.terminal_values),next_values)
        adv,targets=cost_gae(np.asarray(self.costs),values,next_values,done,model.cost_gae_lambda)
        reward_adv=model.rollout_buffer.advantages.copy()
        model.rollout_cost=dict(observations=obs,advantages=adv,targets=targets,values=values,
                                reward_advantages=reward_adv,combined=reward_adv-model.multiplier*adv)
        model.cost_rollout_receipt=dict(completed_count=len(self.completed),truncated_count=int(np.sum(self.trunc)),
            unfinished_count=int(np.sum(~done[-1])),completed_cost=float(np.mean(self.completed)) if self.completed else None,
            cost_events=self.reasons, undiscounted_cost_gamma=1.,cost_gae_lambda=model.cost_gae_lambda)


class LagrangianPPO(PPO):
    def __init__(self,*args,cost_limit=.3,initial_multiplier=5.,dual_lr=2.,dual_cap=40.,cost_gae_lambda=.95,**kwargs):
        if not (0<=cost_limit<=1 and 0<=initial_multiplier<=dual_cap and dual_lr>=0 and 0<=cost_gae_lambda<=1):
            raise ValueError('Invalid cost budget, multiplier, or GAE.')
        self.cost_limit=float(cost_limit)
        self.multiplier=float(initial_multiplier)
        self.dual_lr=float(dual_lr)
        self.dual_cap=float(dual_cap)
        self.cost_gae_lambda=float(cost_gae_lambda)
        self.pending_episode_cost=None
        super().__init__(*args,**kwargs)

    def _setup_model(self):
        super()._setup_model()
        width=math.prod(self.observation_space.shape)
        # Preserve the policy's allocation/sampling RNG stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((self.seed or 0)+30000)
            self.cost_critic=nn.Sequential(nn.Flatten(),nn.Linear(width,64),nn.Tanh(),
                nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
        self.cost_critic.to(self.device)
        self.cost_optimizer=torch.optim.Adam(self.cost_critic.parameters(),lr=self.lr_schedule(1.))

    def _excluded_save_params(self):
        return [*super()._excluded_save_params(),'rollout_cost','pending_episode_cost']

    def _get_torch_save_params(self):
        state,other=super()._get_torch_save_params()
        return [*state,'cost_critic','cost_optimizer'],other

    def _setup_learn(self,total_timesteps,callback=None,reset_num_timesteps=True,*args,**kwargs):
        if reset_num_timesteps or self._last_obs is None:
            self.pending_episode_cost=None
        return super()._setup_learn(total_timesteps,callback,reset_num_timesteps,*args,**kwargs)

    def cost_values(self,observations):
        tensor=torch.as_tensor(observations,device=self.device,dtype=torch.float32)
        return self.cost_critic(tensor).flatten().cpu().numpy()

    def collect_rollouts(self,env,callback,rollout_buffer,n_rollout_steps):
        costs=CollectCosts()
        costs.init_callback(self)
        # Do not reinitialize caller callbacks (they retain episode and logging state).
        combined=CallbackList([costs,callback])
        combined.model=self
        return super().collect_rollouts(env,combined,rollout_buffer,n_rollout_steps)

    def train(self):
        data=self.rollout_cost
        buffer=self.rollout_buffer
        original=buffer.advantages
        buffer.advantages=data['combined'].copy()
        try:
            # SB3 applies one minibatch normalization to the combined advantage.
            super().train()
        finally:
            buffer.advantages=original
        x=torch.as_tensor(data['observations'].reshape(-1,data['observations'].shape[-1]),
                          device=self.device,dtype=torch.float32)
        y=torch.as_tensor(data['targets'].reshape(-1),device=self.device,dtype=torch.float32)
        losses=[]
        for _ in range(self.n_epochs):
            for obs,target in zip(x.split(self.batch_size),y.split(self.batch_size)):
                loss=nn.functional.mse_loss(self.cost_critic(obs).flatten(),target)
                self.cost_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.cost_critic.parameters(),self.max_grad_norm)
                self.cost_optimizer.step()
                losses.append(float(loss.detach()))
        old=self.multiplier
        observed=self.cost_rollout_receipt['completed_cost']
        violation=observed-self.cost_limit if observed is not None else None
        if observed is not None:
            self.multiplier=dual_update(old,self.dual_lr,observed,self.cost_limit,self.dual_cap)
        self.constraint_update=dict(**self.cost_rollout_receipt,transitions=self.num_timesteps,
            multiplier_used=old,multiplier_next=self.multiplier,cost_limit=self.cost_limit,violation=violation,
            reward_advantage=summary(data['reward_advantages']),cost_advantage=summary(data['advantages']),
            combined_advantage=summary(data['combined']),cost_value_loss=float(np.mean(losses)),
            cost_explained_variance=finite(explained_variance(data['values'].ravel(),data['targets'].ravel())),
            reward_value_loss=self.logger.name_to_value['train/value_loss'],
            reward_explained_variance=finite(self.logger.name_to_value['train/explained_variance']))
        for key in ('cost_value_loss','cost_explained_variance','multiplier_next','violation'):
            value=self.constraint_update[key]
            if value is not None:
                self.logger.record('train/'+key,value)
