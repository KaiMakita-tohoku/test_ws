"""SB3-compatible Gaussian mean option and non-sampling action instrumentation."""
import csv
from pathlib import Path
import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.callbacks import BaseCallback


class BoundedMeanPolicy(ActorCriticPolicy):
    """Normal(tanh(actor_logits), std), not tanh-transformed action samples.

    All SB3 forward/get_distribution/evaluate_actions paths use this distribution,
    so log probabilities remain those of the SAME raw sampled actions. Samples
    can still exceed [-1,1]; SB3 clips only the environment action as usual.
    """
    def _get_action_dist_from_latent(self,latent_pi):
        if not isinstance(self.action_dist,DiagGaussianDistribution):raise ValueError('bounded mean requires ordinary diagonal Gaussian, use_sde=False')
        mean=torch.tanh(self.action_net(latent_pi))
        return self.action_dist.proba_distribution(mean,self.log_std)


def actor_statistics(policy,observation):
    with torch.no_grad():
        tensor,_=policy.obs_to_tensor(observation)
        features=policy.extract_features(tensor)
        if isinstance(features,tuple):features=features[0]
        latent=policy.mlp_extractor.forward_actor(features)
        linear=policy.action_net(latent)
        distribution=policy.get_distribution(tensor).distribution
        return (linear.cpu().numpy(),distribution.mean.cpu().numpy(),distribution.stddev.cpu().numpy())


class ActionAuditCallback(BaseCallback):
    """Reads collect_rollouts locals; never changes sampled actions/log_probs."""
    def __init__(self,output,interval=1):
        super().__init__();self.output=Path(output);self.interval=interval;self.handle=None

    def _on_training_start(self):
        self.output.parent.mkdir(parents=True,exist_ok=True)
        self.handle=self.output.open('x',newline='',encoding='utf-8');self.writer=None
        self.episode_handle=self.output.with_name('curriculum_episodes.csv').open('x',newline='',encoding='utf-8');self.episode_writer=None

    def _on_step(self):
        raw=np.array(self.locals['actions'],copy=True);clipped=np.array(self.locals['clipped_actions'],copy=True)
        linear,mean,std=actor_statistics(self.model.policy,self.model._last_obs)
        for i,env in enumerate(self.training_env.envs):
            core=env.unwrapped.core;start=0 if core.config.stage==1 else 2
            goals=core.map_joint_action(clipped[i,start:])
            clip=np.abs(raw[i]-clipped[i])>1e-7;saturated=(np.abs(goals-core.arm.lower)<1e-6)|(np.abs(goals-core.arm.upper)<1e-6)
            self.logger.record_mean('action_audit/clip_rate',float(np.mean(clip)))
            self.logger.record_mean('action_audit/joint_target_saturation_rate',float(np.mean(saturated)))
            self.logger.record_mean('action_audit/mean_outside_box_rate',float(np.mean(abs(mean[i])>1)))
            info=self.locals['infos'][i]
            if 'episode' in info:
                self.logger.record_mean('curriculum/success',float(info.get('is_success',False)))
                initial=info['initial_conditions']
                event={'timestep':self.num_timesteps,'env':i,'phase':initial['phase'],'close_seconds':initial['close_seconds'],
                       'success':bool(info.get('is_success',False)),'outcome':info['reason'],'episode_reward':info['episode']['r'],
                       'sampling_attempts':initial['attempts'],'initial_static_contained':initial['static_contained']}
                for name,values in [('initial_q',initial['q']),('initial_relative',initial['object_relative']),('initial_static_margin',initial['static_margin'])]:
                    event.update({f'{name}_{j+1}':v for j,v in enumerate(values)})
                for axis in 'xyz':event['closure_margin_'+axis+'_m']=info['containment_margin_'+axis+'_m'] if info['closure_complete'] else None
                if self.episode_writer is None:self.episode_writer=csv.DictWriter(self.episode_handle,fieldnames=list(event));self.episode_writer.writeheader()
                self.episode_writer.writerow(event)
            if self.num_timesteps%self.interval:continue
            row={'timestep':self.num_timesteps,'env':i,'phase':core.config.curriculum_phase,'close_seconds':core.config.close_seconds,
                 'clip_rate':float(np.mean(clip)),'target_saturation_rate':float(np.mean(saturated)),
                 'episode_success':info.get('is_success',False),'done':bool(self.locals['dones'][i])}
            for name,values in [('actor_linear',linear[i]),('actor_mean',mean[i]),('gaussian_std',std[i]),('sampled_action',raw[i]),('clipped_action',clipped[i]),('joint_target',goals)]:
                row.update({f'{name}_{j+1}':float(v) for j,v in enumerate(values)})
            if self.writer is None:self.writer=csv.DictWriter(self.handle,fieldnames=list(row));self.writer.writeheader()
            self.writer.writerow(row)
        return True

    def _on_rollout_end(self):
        if self.handle:self.handle.flush()
        if getattr(self,'episode_handle',None):self.episode_handle.flush()

    def _on_training_end(self):
        self.close()

    def close(self):
        if self.handle:self.handle.close()
        if getattr(self,'episode_handle',None):self.episode_handle.close()
