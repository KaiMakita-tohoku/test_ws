"""Unit and simulator checks for the latent-action PPO contract."""
import numpy as np
import torch
from distribution24 import LatentPolicy,log_jacobian
from runner24 import *
from core import actor_state
from algorithm23 import shared_slopes, projection

def validate(legacy=False):
    torch.set_num_threads(1)
    _,cfg,r,s,_=load()
    envs=[env_for('V22-D',cfg,r,s,2,'cpu',True,SPEC) for _ in range(2)]
    try:
        a,b=[model_for(e,CONDITIONS[c],steps=32) for e,c in zip(envs,('V24-A','V24-C'))]
        assert actor_hash(a.policy)==actor_hash(b.policy)
        for e in envs: e.seed(42)
        ob,ob2=[e.reset() for e in envs]
        np.testing.assert_array_equal(ob,ob2)
        for action in (np.tile([-1,0,0,0,0],(2,1)),np.tile([0,.1,0,0,0],(2,1))):
            o1,o2=[e.step(action) for e in envs]
            np.testing.assert_array_equal(o1[0],o2[0])
            np.testing.assert_array_equal(o1[1],o2[1])
            if action[0,0]==-1:
                assert all(v['base_speed']==0 for v in o1[3])
        observation=torch.as_tensor(ob)
        torch.manual_seed(42)
        b.policy.reset_noise(2)
        z,_,recorded=b.policy(observation)
        _,updated,_=b.policy.evaluate_actions(observation,z.detach())
        torch.testing.assert_close(recorded,updated)
        neutral=b.policy.predict(ob,deterministic=True)[0]
        with torch.no_grad():
            mu=b.policy.get_distribution(observation).distribution.mean
        np.testing.assert_allclose(neutral,np.tanh(mu.numpy()),atol=1e-7)
        assert np.all(np.abs(neutral)<=1)
        high=torch.tensor([[100.,-100.,0.,35.,-35.]])
        assert torch.isfinite(log_jacobian(high)).all()
        assert not torch.equal(b.policy.action_dist.exploration_matrices[0],b.policy.action_dist.exploration_matrices[1])
        # Hold V23-D semantics: matrix survives an episode reset until scheduled.
        previous=b.policy.action_dist.exploration_matrices.clone()
        envs[1]._reset_indices([0],[123])
        torch.testing.assert_close(previous,b.policy.action_dist.exploration_matrices)
        from single_pickplace.training import rng_snapshot,rng_restore
        snapshot=rng_snapshot()
        b.policy.reset_noise(2)
        expected=b.policy.action_dist.exploration_matrices.clone()
        rng_restore(snapshot)
        b.policy.reset_noise(2)
        torch.testing.assert_close(expected,b.policy.action_dist.exploration_matrices)
        _,future,_=b.policy.evaluate_actions(observation+0.02,z.detach())
        n1=b.policy.get_distribution(observation).log_prob(z.detach())
        n2=b.policy.get_distribution(observation+0.02).log_prob(z.detach())
        torch.testing.assert_close(future-updated,n2-n1,rtol=1e-5,atol=2e-6)
        ratio=torch.exp(future-updated)
        advantage=torch.tensor([1.,-1.])
        clip_gradient=shared_slopes(ratio,advantage,.2)
        assert torch.isfinite(clip_gradient).all()
        proj,_=projection(torch.stack([clip_gradient,-clip_gradient]),'pcgrad')
        assert torch.isfinite(proj).all()
        checkpoint=HERE/'runs/distribution_checkpoint.zip'
        b.save(checkpoint)
        reloaded=StablePPO.load(checkpoint,device='cpu')
        assert isinstance(reloaded.policy,LatentPolicy)
        np.testing.assert_allclose(reloaded.predict(ob,deterministic=True)[0],neutral)
        # Estimate transformed entropy on the same fixed observations.
        law=b.policy.get_distribution(observation).distribution
        samples=law.sample((2048,))
        lp=law.log_prob(samples).sum(-1)
        transformed=-lp+log_jacobian(samples)
        assert torch.isfinite(transformed).all()
        result=dict(log_prob_equal=True,ratio_jacobian_cancels=True,finite_extremes=True,
             checkpoint_reloaded=True,parallel_noise_independent=True,reset_keeps_matrix=True,rng_restore=True,
             entropy_latent=float((-lp).mean()),entropy_transformed=float(transformed.mean()),physical_stop=True,
             raw_reward_equal=True,actor_hash=actor_hash(a.policy))
        if legacy:
            from validate23 import run
            # Keep the imported v23 test's outputs in v24 only by running its
            # original archived suites via the shared read-only runner.
            from notebook_workflow import regression
            result['legacy_passed']=regression(HERE/'runs')
        write(HERE/'runs/validation.json',result)
        return result
    finally:
        for e in envs: e.close()
