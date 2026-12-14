"""Baseline and segmented continuation checks."""
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from runner31 import (base, setup, snapshot, restore, learn_one, write, OUT, SEEDS, INDEPENDENT,
                      STAGES, authorise, ROLLOUT)


def difference(a,b):
    return max(float((x-b[k]).abs().max()) for k,x in a.items() if x.is_floating_point())


def baseline():
    from runner23 import make
    from diagnostics31 import artificial_event
    from notebook_workflow import regression
    v25,env,c,r,s=setup(n=2)
    ref=base.env_for('V22-D',c,r,s,2,'cpu',True,base.SPEC)
    m=make('V23-D',ref,42,'cpu',64,base.SETTINGS['critic'],base.SETTINGS['normalizer'],base.SETTINGS['surgery'])
    try:
        max_diff=difference(v25.policy.state_dict(),m.policy.state_dict())
        assert max_diff==0
        np.testing.assert_array_equal(env.reset(),ref.reset())
        rng=np.random.default_rng(31)
        for _ in range(8):
            action=rng.uniform(-1,1,(2,5)).astype(np.float32)
            left,right=env.step(action),ref.step(action)
            for i in range(3):
                np.testing.assert_array_equal(left[i],right[i])
            assert [i['reason'] for i in left[3]]==[i['reason'] for i in right[3]]
            assert [i['reward_components'] for i in left[3]]==[i['reward_components'] for i in right[3]]
        options=dict(rollout=v25.n_steps,observation=env.observation_space.shape[0],action=env.action_space.shape[0],
                     policy_class=type(v25.policy).__name__,actor_lr=v25.learning_rate,n_epochs=v25.n_epochs,
                     critic=v25.critic_config,mixing=v25.normalizer,surgery=v25.surgery,projection_strength=v25.projection_strength,
                     gamma=v25.gamma,gae=v25.gae_lambda,clip=v25.clip_range(1.),sde=v25.sde_sample_freq,
                     batch=v25.batch_size,duration=c.duration,action_adapter=env.velocity_mode,spec=base.SPEC)
        for key,val in dict(rollout=64,observation=147,action=5,actor_lr=.0001,n_epochs=3,gamma=.995,
                            gae=.95,clip=.2,sde=4,batch=64,duration=45).items():
            assert options[key]==val,(key,options[key],val)
        assert v25.critic_config['lr']==.0003 and v25.critic_config['epochs']==5
        assert not set(SEEDS)&set(INDEPENDENT)
        for invalid in [(1,False,1,'cuda:0'),(2,True,1,'cuda:0'),(3,True,3,'cpu')]:
            try:
                authorise(*invalid)
            except (PermissionError,RuntimeError):
                pass
            else:
                raise AssertionError(invalid)
    finally:
        env.close()
        ref.close()
    write(OUT/'learning_budget.json',dict(rollout=ROLLOUT,stages=list(STAGES),rollouts=[t//ROLLOUT for t in STAGES],
          hard_boundary=True,checkpoint_every_maximum=16384,actual_checkpoint_every=4096,base_eval_every=16384,
          gpu='not run',training_seed=42,evaluation_seeds=list(SEEDS),independent_evaluation_seeds=list(INDEPENDENT)))
    artificial_event()
    return write(OUT/'baseline_equivalence.json',dict(settings=options,initial_state_max_diff=max_diff,
                 initial_actor_identical=True,initial_critic_and_popart_identical=True,
                 fixed_action_steps_times_lanes=16,observations_rewards_ends_match=True,
                 legacy_regressions=regression(OUT),gpu_gate_tests=3,seed_sets_disjoint=True))


def resume_check():
    m,e,*_=setup(n=2)
    try:
        e.seed(42)
        m._last_obs=e.reset()
        m._last_episode_starts=np.ones(e.n,bool)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            learn_one(m,e,root/'first')
            snapshot(m,e,root/'boundary')
            left,l=learn_one(m,e,root/'left')
            r,env,*_=restore(root/'boundary','cpu',n=2)
            try:
                right,p=learn_one(r,env,root/'right')
                exact={}
                for key in ('observations','actions','raw_reward','head_rewards','head_values','head_returns','log_probs',
                            'done','truncated','mixed_heads','minibatch_ratio','q','qd','qdd','c2_remaining'):
                    np.testing.assert_array_equal(left[key],right[key])
                    exact[key]=True
                assert difference(m.policy.state_dict(),r.policy.state_dict())==0
                assert np.array_equal(m.event_history,r.event_history)
                for a,b in ((m.policy.optimizer,r.policy.optimizer),(m.policy.critic_optimizer,r.policy.critic_optimizer)):
                    a,b=a.state_dict(),b.state_dict()
                    assert a['param_groups']==b['param_groups'] and a['state'].keys()==b['state'].keys()
                    for k,state in a['state'].items():
                        for j,v in state.items():
                            if isinstance(v,torch.Tensor):
                                assert torch.equal(v,b['state'][k][j]),(k,j)
                            else:
                                assert v==b['state'][k][j]
                return write(OUT/'checkpoint_resume_validation.json',dict(
                    scope='CPU reference; 2 lanes × 64, one update then one resumed update',
                    split_t=128,final_t=m.num_timesteps,exact_arrays=exact,
                    actor_critic_popart_max_absolute_error=0,adam_optimizers_match=True,mixing_history_matches=True,
                    note='Pinned Python/Torch/backend and rollout boundaries only. CUDA, cross-version and mid-rollout continuation unverified. Timing telemetry is excluded.'))
            finally:
                env.close()
    finally:
        e.close()
