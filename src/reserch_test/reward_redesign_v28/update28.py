"""v23 StablePPO update extended with a fifth actor gradient and auxiliary value fit.

The external Critic update, PPO clipping and the PCGrad rule are inherited
from the v23 implementation. The auxiliary value optimizer is independent.
"""
import numpy as np
import torch as th
from torch import nn

from algorithm23 import StablePPO, flatten, gradients, projection, shared_slopes, cosine, fit_critic, metrics


def torch_fit_intrinsic(policy,obs,target):
    optimizer=policy.exploration_optimizer
    head=policy.exploration_head
    head.adapt(target,optimizer)
    losses=[]
    # Use a local deterministic shuffle, leaving the original PPO RNG stream intact.
    for epoch in range(5):
        ids=np.random.default_rng(2800+epoch).permutation(len(obs))
        for idx in np.array_split(ids,int(np.ceil(len(obs)/64))):
            loss=((policy.exploration_value(obs[idx])-target[idx])/head.sigma).square().mean()/2
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(),.5,error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
    return dict(mean_loss=float(np.mean(losses)),popart_updates=float(head.seen))


class IntrinsicPPO(StablePPO):
    def _get_torch_save_params(self):
        states,tensors=super()._get_torch_save_params()
        return [*states,'policy.exploration_optimizer'],tensors

    def train(self):
        if self.component_data['mixed_heads'].shape[-1]==4:
            return super().train()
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
        surgeries_int=[]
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
                    ext=projected[:4].sum(0)
                    ratio_int=float(projected[4].norm()/merged.norm().clamp_min(1e-12))
                    surgeries_int.append([float(matrix[4].norm()),float(cosine(matrix)[4][0]),
                        float(cosine(matrix)[4][3]),float(projected[4].norm()),ratio_int,float(ext.norm())])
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
        explored=torch_fit_intrinsic(policy,obs,th.as_tensor(flatten(data['exploration_return']),device=self.device))
        data['ppo']['exploration_fit']=explored
        data['exploration_gradient']=np.asarray(surgeries_int)
        if surgeries:
            for key in ('before','after','before_cosine','after_cosine','relative_change','merged','order','adam_update_norm','adam_descent_cosine'):
                data['projection_'+key]=np.asarray([s[key] for s in surgeries])
            data['ppo']['surgery']['mean_relative_change']=data['projection_relative_change'].mean(0).tolist()
            data['ppo']['surgery']['mean_adam_descent_cosine']=float(data['projection_adam_descent_cosine'].mean())
