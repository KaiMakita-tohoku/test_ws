"""Latent Gaussian PPO with tanh applied only at the environment boundary."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
V23=HERE.parent/'reward_redesign_v23'
sys.path.insert(0,str(V23))
import numpy as np
import torch
from torch.nn.functional import softplus
from algorithm23 import StablePolicy,Capture23

def log_jacobian(latent):
    return (2*(np.log(2)-latent-softplus(-2*latent))).sum(-1)

class LatentPolicy(StablePolicy):
    def _build(self, schedule):
        super()._build(schedule)
        # SB3 uses unscale_action in both collect_rollouts and predict. Keep
        # its underlying gSDE Normal unsquashed to preserve latent samples.
        self._squash_output=True

    def unscale_action(self, action):
        return np.tanh(action)

    def forward(self, obs, deterministic=False):
        latent,value,normal_lp=super().forward(obs,deterministic)
        return latent,value,normal_lp-log_jacobian(latent)

    def evaluate_actions(self,obs,actions):
        value,normal_lp,_=super().evaluate_actions(obs,actions)
        return value,normal_lp-log_jacobian(actions),None

class ExplorationCapture(Capture23):
    def _on_step(self):
        super()._on_step()
        row=self.rows[-1]
        latent=self.locals['actions']
        applied=self.locals['clipped_actions']
        with torch.no_grad():
            obs=self.model.policy.obs_to_tensor(row['observations'])[0]
            normal=self.model.policy.get_distribution(obs).distribution
            action=torch.as_tensor(latent,device=self.model.device)
            h=normal.entropy().sum(-1)
            lp=normal.log_prob(action).sum(-1)
            if isinstance(self.model.policy,LatentPolicy):
                lp-=log_jacobian(action)
        infos=self.locals['infos']
        row.update(applied_actions=applied.copy(),latent_entropy=h.cpu().numpy(),
            transformed_neg_log_prob=(-lp).cpu().numpy(),exploration_noise=latent-row['actor_mean'],
            resampled=np.full(len(latent),self.locals['n_steps']%self.model.sde_sample_freq==0),
            zero_command=applied[:,0]==-1,
            time_in_episode=np.asarray([i['duration_s'] for i in infos]),
            c2_projection=[i['reference_diagnostics'].get('goal_projection_scale',1.)<.999 for i in infos],
            fallback=[bool(i['reference_diagnostics'].get('continuing_safe_plan',False)) for i in infos],
            clearance=[i['lidar_clearance_m'] for i in infos])
        return True

    def _on_rollout_end(self):
        super()._on_rollout_end()
        # v22 Capture's clip was correct for A/B. The actual simulator input
        # must be recorded separately from the PPO buffer for C/D.
        self.data['clipped_actions']=self.data['applied_actions']
        d=self.data
        previous=getattr(self.model,'open_approaches',{})
        events=[]
        for t in range(len(d['done'])):
            for lane in range(d['done'].shape[1]):
                now=float(d['time_in_episode'][t,lane])
                if d['episode_starts'][t,lane]:
                    for bound in (.30,.15,.10):
                        previous.pop((lane,bound),None)
                for threshold in (.30,.15,.10):
                    key=(lane,threshold)
                    failed=bool(d['safety'][t,lane])
                    ended=bool(d['done'][t,lane])
                    inside=float(d['distance'][t,lane])<=threshold
                    if key not in previous and inside and not failed:
                        previous[key]=(now,set())
                        events.append(dict(row=t,lane=lane,threshold=threshold,event='arrival',time=now))
                    if key in previous:
                        entered,confirmed=previous[key]
                        safe_duration=now-entered
                        for window in (.5,1.,2.):
                            if window not in confirmed and (safe_duration>window or (not failed and safe_duration+1e-9>=window)):
                                confirmed.add(window)
                                events.append(dict(row=t,lane=lane,threshold=threshold,event='survived',window=window))
                        if failed or ended:
                            previous.pop(key)
                            events.append(dict(row=t,lane=lane,threshold=threshold,safe_duration=safe_duration,
                                               event='violation' if failed else 'episode_end'))
        self.model.open_approaches=previous
        self.approach_events=events
