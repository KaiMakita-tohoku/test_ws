import numpy as np
from core import gae,mix,split_reward
from experiment import W2,load,env_for,write,HERE
from audit_v21 import trial_path
from reward import coefficients
from rewards22 import DistanceReward,DEFAULT


def validate(output):
    # Legacy W2 features are independently saved before re-weighting. Check raw
    # per-step, plus accumulated episode rewards without spanning episode starts.
    peak=episodes_error=0.
    total=0
    accum=None
    for path in sorted(trial_path().glob('rollouts/*.npz')):
        with np.load(path,allow_pickle=False) as a:
            expected=a['features']@coefficients(W2)
            diff=expected-a['raw_reward']
            peak=max(peak,float(np.abs(diff).max()))
            if accum is None:
                accum=np.zeros(diff.shape[1])
            for errors,starts,dones in zip(diff,a['episode_starts'],a['done'],strict=True):
                accum=np.where(starts.astype(bool),0.,accum)+errors
                if np.any(dones):
                    episodes_error=max(episodes_error,float(np.abs(accum[dones]).max()))
            total+=diff.size
    assert peak<1e-5 and episodes_error<1e-4
    rng=np.random.default_rng(42)
    reward=rng.normal(size=(7,3,4))
    values=rng.normal(size=reward.shape)
    after=rng.normal(size=reward.shape)
    done=np.zeros((7,3),dtype=bool)
    done[2,1]=True # external truncation keeps terminal-state value
    done[3,2]=True
    after[3,2]=0. # real terminal, no bootstrap
    adv,td=gae(reward,values,after,done)
    scalar,_=gae(reward.sum(-1,keepdims=True),values.sum(-1,keepdims=True),after.sum(-1,keepdims=True),done)
    np.testing.assert_allclose(adv.sum(-1),scalar[...,0],atol=1e-12)
    np.testing.assert_allclose(adv[2,1],td[2,1])
    np.testing.assert_allclose(adv[-1],td[-1])
    no_event=np.zeros_like(reward)
    clean_adv=adv.copy()
    clean_adv[:,:,1]=0
    mixed,normalized,stats=mix(clean_adv,no_event)
    assert np.isfinite(mixed).all() and (normalized[:,:,1]==0).all()
    assert stats['reliability'][2]==.2 # noise attenuation, not unconditional masking
    r=DistanceReward(DEFAULT|{'form':'pbrs'})
    seq=[r.amount(2.,d,.1,phase,end,False)
         for d,phase,end in [(1.9,0,False),(1.,2,False),(.5,2,False),(.5,2,True)]]
    np.testing.assert_allclose(np.asarray(seq)@(.995**np.arange(4)),-2*np.exp(-.5*2**2),atol=1e-12)
    _,c,region,sensors,_=load()
    from reward import environment
    old=environment(c,region,sensors,2,'cpu',W2)
    new=env_for('V22-A',c,region,sensors,2,'cpu',False,DEFAULT)
    try:
        for env in (old,new):
            env.reset()
            env._reset_indices([0,1],[21000,21001])
        still=np.tile([-1,0,0,0,0],(2,1))
        for _ in range(5):
            a,b=old.step(still),new.step(still)
            for i in range(3):
                np.testing.assert_array_equal(a[i],b[i])
            for info in b[3]:
                assert abs(info['base_speed'])<1e-7 and abs(info['base_angular_velocity'])<1e-7
                np.testing.assert_allclose(split_reward(info['reward_components']).sum(),
                                           sum(info['reward_components'].values()),atol=1e-6)
    finally:
        old.close()
        new.close()
    result=dict(archived_transitions=total,max_reward_error=peak,max_episode_error=episodes_error,
       gae_linear=True,truncation_bootstrap_checked=True,rollout_boundary_checked=True,
       pbrs_telescope=True,still_speed_zero=True,W2_physics_bitwise=True,rare_critic_only_attenuated=True)
    write(output,result)
    return result

if __name__=='__main__':
    import torch
    torch.set_num_threads(1)
    print(validate(HERE/'runs/validation.json'))
