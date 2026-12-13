"""Fixed-rollout component PPO with independent Actor and Critic updates."""
import sys
from integrity import OLD
sys.path.insert(0, str(OLD))
import numpy as np
import torch as th
from torch import nn
from core import Capture, HeadPolicy, MultiPPO, ValueHeads, actor_state, flatten, gae, gradients

def metrics(target, prediction):
    target, prediction = np.asarray(target), np.asarray(prediction)
    residual = target - prediction
    var = target.var(0)
    ev = np.divide(residual.var(0), var, out=np.zeros_like(var), where=var>1e-8)
    rmse = np.sqrt((residual**2).mean(0))
    return dict(mse=(rmse**2).tolist(), rmse=rmse.tolist(), mae=np.abs(residual).mean(0).tolist(),
                normalized_rmse=[float(r/np.sqrt(v)) if v>1e-8 else None for r,v in zip(rmse,var)],
                ev=[float(1-e) if v>1e-8 else None for e,v in zip(ev,var)],
                return_var=var.tolist(), prediction_var=prediction.var(0).tolist())

class ScaledHeads(ValueHeads):
    def __init__(self, width):
        super().__init__(width,4)
        self.register_buffer('mu',th.zeros(4))
        self.register_buffer('sigma',th.ones(4))
        self.register_buffer('seen',th.zeros(()))

    def components(self,x):
        return super().components(x)*self.sigma+self.mu

    def forward(self,x):
        return self.components(x).sum(-1,keepdim=True)

    @th.no_grad()
    def adapt(self,target,optimizer):
        # Exponential moments, including between-batch variation.
        rate=.05 if self.seen.item() else 1.
        mu=self.mu.lerp(target.mean(0),rate)
        moment=(self.sigma.square()+self.mu.square()).lerp(target.square().mean(0),rate)
        sigma=(moment-mu.square()).clamp_min(.05**2).sqrt()
        ratio=self.sigma/sigma
        self.weight.mul_(ratio[:,None])
        self.bias.copy_((self.sigma*self.bias+self.mu-mu)/sigma)
        for param,factor in ((self.weight,ratio[:,None]),(self.bias,ratio)):
            state=optimizer.state.get(param,{})
            # Normalized gradients scale inversely with the new output scale.
            for name,power in (('exp_avg',1),('exp_avg_sq',2),('max_exp_avg_sq',2)):
                if name in state:
                    state[name].mul_(factor**power)
        self.mu.copy_(mu)
        self.sigma.copy_(sigma)
        self.seen.add_(1)

class StablePolicy(HeadPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        old=self.value_net
        self.value_net=ScaledHeads(old.in_features)
        self.value_net.load_state_dict(old.state_dict(),strict=False)
        actors,critics=self.groups()
        self.optimizer=self.optimizer_class(actors,lr=lr_schedule(1),**self.optimizer_kwargs)
        self.critic_optimizer=self.optimizer_class(critics,lr=3e-4,**self.optimizer_kwargs)

    def groups(self):
        names=actor_state(self)
        return ([p for k,p in self.named_parameters() if k in names],
                [p for k,p in self.named_parameters() if k not in names])

def head_mix(data,config,history):
    adv=data['advantages']
    reward=data['head_rewards']
    floor=np.asarray(config['floor'])
    clip=np.asarray(config['clip'])
    std,mean=adv.std(axis=(0,1)),adv.mean(axis=(0,1))
    reliability=np.ones(4)
    mode=config['gate']
    episodes=np.cumsum(data['episode_starts'].astype(int),axis=0)
    counts=np.array([len(set(zip(lane,episodes[t,lane]))) for i in (1,2)
                     for t,lane in [np.where(reward[...,i]>0)]])
    history[:]=.9*history+counts
    if mode in ('events','both'):
        reliability[1:3]*=.1+.9*np.sqrt(history/(history+8))
    if mode in ('critic','both'):
        target=data['head_returns']
        error=(data['head_values']-target)**2
        var=target.var(axis=(0,1))
        reliability[1:3]*=np.clip(var/(var+error.mean(axis=(0,1))+1e-8),.2,1)[1:3]
    norm=np.clip((adv-mean)/np.maximum(std,floor),-clip,clip)
    heads=(norm*reliability*np.asarray(config['alpha'])).astype(np.float32)
    return heads,norm,dict(std=std.tolist(),mean=mean.tolist(),reliability=reliability.tolist(),
                           independent_event_episodes=counts.tolist(),event_history=history.tolist(),**config)

def projection(rows, mode='sum', seed=0, strength=1.):
    projected=rows.clone()
    if mode=='pcgrad':
        rng=np.random.default_rng(seed)
        order=[rng.permutation(len(rows)).tolist() for _ in rows]
        for i, sequence in enumerate(order):
            for j in sequence:
                if i!=j:
                    dot=projected[i]@rows[j]
                    projected[i]-=strength*dot.clamp(max=0)/rows[j].square().sum().clamp_min(1e-20)*rows[j]
    elif mode=='time_priority':
        order=[[len(rows)-1] for _ in rows[:-1]]
        anchor=rows[-1]
        task=rows[:-1].sum(0)
        correction=strength*(task@anchor).clamp(max=0)/anchor.square().sum().clamp_min(1e-20)
        projected[:-1]-=correction*anchor/(len(rows)-1)
    elif mode=='balance':
        order=[]
        norms=rows.norm(dim=1)
        projected=rows*(norms.mean()/norms.clamp_min(1e-10)).clamp(.25,2)[:,None]
    elif mode=='cagrad':
        from scipy.optimize import minimize
        order=[]
        gram=(rows@rows.T).detach().cpu().double().numpy()
        n=len(rows)
        uniform=np.full(n,1/n)
        mean=rows.mean(0)
        scale=strength*float(mean.norm())
        solution=minimize(lambda w: uniform@gram@w+scale*np.sqrt(max(w@gram@w,0)+1e-20),
                          uniform,method='SLSQP',bounds=[(0,1)]*n,
                          constraints=[{'type':'eq','fun':lambda w:w.sum()-1}])
        if solution.success:
            direction=th.as_tensor(solution.x,device=rows.device,dtype=rows.dtype)@rows
            projected+=scale*direction/direction.norm().clamp_min(1e-10)
    elif mode=='sum':
        order=[]
    else:
        raise ValueError(mode)
    return projected,order

def shared_slopes(ratio,adv,clip):
    # Use the runtime's minimum/clamp subgradient, including ties and clip boundaries.
    with th.enable_grad():
        probe=ratio.detach().requires_grad_(True)
        sign=adv.detach().sign()
        surrogate=th.minimum(probe*sign,probe.clamp(1-clip,1+clip)*sign)
        return th.autograd.grad(surrogate.sum(),probe)[0]*sign


def cosine(rows):
    unit=rows/rows.norm(dim=1,keepdim=True).clamp_min(1e-12)
    return (unit@unit.T).tolist()

class Capture23(Capture):
    def _on_rollout_end(self):
        super()._on_rollout_end()
        if getattr(self.model,'normalizer',None):
            heads,norm,stats=head_mix(self.data,self.model.normalizer,self.model.event_history)
            rewards=self.data['head_rewards']
            zeros=np.zeros_like(rewards)
            reward_only,_=gae(rewards,zeros,zeros,self.data['done'])
            value_mass=np.abs(self.data['advantages']-reward_only).mean(axis=(0,1))
            reward_mass=np.abs(reward_only).mean(axis=(0,1))
            stats['value_term_share']=(value_mass/np.maximum(value_mass+reward_mass,1e-8)).tolist()
            self.data.update(actor_advantage=heads.sum(-1),mixed_heads=heads,
                             normalized_heads=norm,normalization=stats)

class StablePPO(MultiPPO):
    normalizer=None
    surgery='sum'

    def _get_torch_save_params(self):
        states, tensors=super()._get_torch_save_params()
        return [*states,'policy.critic_optimizer'],tensors

    def train(self):
        policy=self.policy
        policy.set_training_mode(True)
        actor,critic=policy.groups()
        data=self.component_data
        obs=th.as_tensor(flatten(data['observations']),device=self.device)
        actions=th.as_tensor(flatten(data['actions']),device=self.device)
        old=th.as_tensor(flatten(data['log_probs']),device=self.device)
        target=th.as_tensor(flatten(data['head_returns']),device=self.device)
        adv=th.as_tensor(flatten(data['actor_advantage']),device=self.device)
        heads=th.as_tensor(flatten(data['mixed_heads']),device=self.device) if self.surgery!='sum' else None
        probe=np.linspace(0,len(obs)-1,min(len(obs),256),dtype=int)
        data['gradient']=gradients(policy,obs[probe],actions[probe],
            th.as_tensor(flatten(data['advantages']),device=self.device)[probe],adv[probe])
        actor_before=th.cat([p.detach().flatten() for p in actor])
        critic_before=th.cat([p.detach().flatten() for p in critic])
        clip=self.clip_range(self._current_progress_remaining)
        indices,used,stats,surgeries=[],[],[],[]
        for epoch in range(self.n_epochs):
            permutation=np.random.permutation(len(obs))
            for start in range(0,len(obs),self.batch_size):
                idx=permutation[start:start+self.batch_size]
                _,lp,entropy=policy.evaluate_actions(obs[idx],actions[idx])
                delta=lp-old[idx]
                ratio=delta.exp()
                a=adv[idx]
                loss=-th.minimum(ratio*a,ratio.clamp(1-clip,1+clip)*a).mean()
                loss_entropy=lp.mean() if entropy is None else -entropy.mean()
                policy.optimizer.zero_grad(set_to_none=True)
                if heads is None:
                    (loss+self.ent_coef*loss_entropy).backward()
                else:
                    signal=ratio.detach()*shared_slopes(ratio.detach(),a,clip)
                    outputs=[]
                    for contribution in heads[idx].T:
                        g=th.autograd.grad(-(lp*signal*contribution).mean(),actor,retain_graph=True)
                        outputs.append(th.cat([p.flatten() for p in g]))
                    matrix=th.stack(outputs)
                    projected,order=projection(matrix,self.surgery,seed=self.seed+self._n_updates*10000+start,
                                                strength=self.projection_strength)
                    merged=projected.sum(0)
                    change=(projected-matrix).norm(dim=1)/matrix.norm(dim=1).clamp_min(1e-12)
                    surgeries.append(dict(order=order,before=matrix.norm(dim=1).tolist(),after=projected.norm(dim=1).tolist(),
                        before_cosine=cosine(matrix),after_cosine=cosine(projected),relative_change=change.tolist(),
                        merged=float(merged.norm())))
                    for p,g in zip(actor,merged.split([p.numel() for p in actor])):
                        p.grad=g.reshape_as(p).clone()
                    if self.ent_coef:
                        (self.ent_coef*loss_entropy).backward()
                norm=nn.utils.clip_grad_norm_(actor,self.max_grad_norm,error_if_nonfinite=True)
                if heads is not None:
                    flat_before=th.cat([p.detach().flatten() for p in actor])
                policy.optimizer.step()
                if heads is not None:
                    update=th.cat([p.detach().flatten() for p in actor])-flat_before
                    surgeries[-1]['adam_update_norm']=float(update.norm())
                    surgeries[-1]['adam_descent_cosine']=float(th.nn.functional.cosine_similarity(update,-merged,dim=0))
                stats.append([float(loss.detach()),float(loss_entropy.detach()),float(norm),
                              float(((ratio-1)-delta).detach().mean()),float(((ratio-1).abs()>clip).float().mean())])
                indices.append(idx)
                used.append(a.cpu().numpy())
            self._n_updates+=1
        np.testing.assert_array_equal(critic_before.cpu(),th.cat([p.detach().flatten() for p in critic]).cpu())
        actor_after=th.cat([p.detach().flatten() for p in actor])
        before=np.asarray(flatten(data['head_values']))
        extra=fit_critic(policy,obs,target,self.critic_config)
        self.critic_scaling={k:extra[k] for k in ('mean','scale','popart_updates')}
        np.testing.assert_array_equal(actor_after.cpu(),th.cat([p.detach().flatten() for p in actor]).cpu())
        with th.no_grad():
            predictions=policy.component_values(obs).cpu().numpy()
        data['head_post_values']=predictions.reshape(data['head_values'].shape[1],data['head_values'].shape[0],4).swapaxes(0,1)
        data['minibatch_indices']=np.concatenate(indices)
        data['minibatch_advantage']=np.concatenate(used)
        data['minibatch_offsets']=np.r_[0,np.cumsum([len(idx) for idx in indices])]
        data['ppo']=dict(zip(('policy_loss','entropy_loss','actor_gradient_norm','approx_kl','clip_fraction'),np.mean(stats,0).tolist()))
        data['ppo'].update(critic_before=metrics(target.cpu(),before),critic_after=metrics(target.cpu(),predictions),
              critic_fit=extra, actor_update_norm=float((actor_after-actor_before).norm()),
              critic_update_norm=float((th.cat([p.detach().flatten() for p in critic])-critic_before).norm()),
              actor_grad_clip_rate=float(np.mean(np.asarray(stats)[:,2]>self.max_grad_norm)),
              surgery=dict(mode=self.surgery, batches_changed=sum(any(x>1e-6 for x in s['relative_change']) for s in surgeries)))
        if surgeries:
            for key in ('before','after','before_cosine','after_cosine','relative_change','merged','order','adam_update_norm','adam_descent_cosine'):
                data['projection_'+key]=np.asarray([s[key] for s in surgeries])
            data['ppo']['surgery']['mean_relative_change']=data['projection_relative_change'].mean(0).tolist()
            data['ppo']['surgery']['mean_adam_descent_cosine']=float(data['projection_adam_descent_cosine'].mean())

def fit_critic(policy,obs,target,config):
    import time
    start=time.monotonic()
    optimizer=policy.critic_optimizer
    for group in optimizer.param_groups:
        group['lr']=config['lr']
    _,critic=policy.groups()
    mode=config['mode']
    weight=th.as_tensor(config.get('weights',[1]*4),device=obs.device)
    head=policy.value_net
    if mode=='popart':
        head.adapt(target,optimizer)
    std=target.std(0,unbiased=False).clamp_min(.05)
    scale=head.sigma if mode=='popart' else std if mode in ('scaled','normalized') else th.ones_like(std)
    center=head.mu if mode=='popart' else target.mean(0) if mode=='normalized' else th.zeros_like(std)
    epochs=[]
    grad=[]
    for _ in range(config['epochs']):
        losses=[]
        for idx in np.array_split(np.random.permutation(len(obs)),int(np.ceil(len(obs)/64))):
            pred=policy.component_values(obs[idx])
            loss=(((pred-center)/scale-(target[idx]-center)/scale).square()).mean(0)
            optimizer.zero_grad(set_to_none=True)
            (.5*(loss*weight).mean()).backward()
            norm=nn.utils.clip_grad_norm_(critic,config['clip'],error_if_nonfinite=True)
            optimizer.step()
            grad.append(float(norm))
            losses.append(loss.detach().tolist())
        epochs.append(np.mean(losses,axis=0).tolist())
    return dict(epoch_loss=epochs, grad_mean=float(np.mean(grad)),grad_clip_rate=float(np.mean(np.asarray(grad)>config['clip'])),
                seconds=time.monotonic()-start,mean=center.tolist(),scale=scale.tolist(),
                popart_updates=float(head.seen),updates=len(grad))
