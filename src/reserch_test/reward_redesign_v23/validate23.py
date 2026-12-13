"""Regression checks on PPO gradients, PopArt and frozen reward data."""
import numpy as np
import torch as th
from algorithm23 import ScaledHeads, projection, shared_slopes, head_mix, StablePPO
from runner23 import HERE, OLD, BASE, SPEC, make, load, env_for, DEFAULT_CRITIC, DEFAULT_NORMALIZER, DEFAULT_SURGERY, write
from core import actor_hash, gae
from diagnostics23 import rollout

def run(legacy=False):
    th.set_num_threads(1)
    th.manual_seed(42)
    model=ScaledHeads(3)
    opt=th.optim.Adam(model.parameters())
    x=th.randn(32,3)
    model.components(x).square().mean().backward()
    opt.step()
    before=model.components(x).detach().clone()
    targets=th.randn(32,4)
    targets[:,1]=0
    targets[0,2]=60
    model.adapt(targets,opt)
    th.testing.assert_close(before,model.components(x),atol=1e-5,rtol=1e-5)
    copy=ScaledHeads(3)
    copy.load_state_dict(model.state_dict())
    th.testing.assert_close(copy.components(x),model.components(x))
    assert all(th.isfinite(t).all() for t in model.state_dict().values())
    ratio=th.tensor([.6,.8,.9,1.,1.2,1.3,.6,.8,.9,1.,1.2,1.3],requires_grad=True)
    heads=th.stack([th.arange(len(ratio))-7,th.arange(len(ratio))*.2],1)
    adv=heads.sum(1)
    loss=-th.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
    gradient=th.autograd.grad(loss,ratio)[0]
    th.testing.assert_close(gradient,-shared_slopes(ratio.detach(),adv,.2)*adv/len(adv))
    projected,order=projection(th.tensor([[1.,0.],[-1.,1.],[0.,0.]]),'pcgrad',seed=42)
    assert abs(float(projected[0]@th.tensor([-1.,1.])))<1e-6 and projected[-1].norm()==0
    assert order==projection(th.ones(3,2),'pcgrad',seed=42)[1]
    a=np.arange(24,dtype=np.float32).reshape(3,2,4)
    done=np.array([[False,True],[True,False],[False,False]])
    val=a*.1
    next_val=val.copy()
    next_val[0,1]=0 # True termination. Second boundary uses a terminal observation.
    component, _=gae(a,val,next_val,done)
    scalar,_=gae(a.sum(-1,keepdims=True),val.sum(-1,keepdims=True),next_val.sum(-1,keepdims=True),done)
    np.testing.assert_allclose(component.sum(-1),scalar[...,0],rtol=1e-6)
    features=dict(advantages=np.zeros((3,2,4)),head_rewards=np.zeros((3,2,4)),
                  head_values=np.zeros((3,2,4)),head_returns=np.zeros((3,2,4)),episode_starts=np.zeros((3,2)))
    heads,_,stats=head_mix(features,DEFAULT_NORMALIZER,np.zeros(2))
    assert (heads==0).all() and 0<stats['reliability'][1]<1
    _,c,r,s,_=load()
    envs=[env_for('V22-D',c,r,s,2,'cpu',True,SPEC) for _ in range(2)]
    try:
        initial=[actor_hash(make(cond,envs[0],42,'cpu',2,DEFAULT_CRITIC,DEFAULT_NORMALIZER,DEFAULT_SURGERY).policy)
                 for cond in ('V23-A','V23-B','V23-C','V23-D')]
        assert len(set(initial))==1
        for env in envs:
            env.seed(42)
        np.testing.assert_array_equal(envs[0].reset(),envs[1].reset())
        for i in range(8):
            action=np.random.default_rng(i).uniform(-1,1,(2,5))
            steps=[env.step(action) for env in envs]
            for a,b in zip(steps[0][:3],steps[1][:3]):
                np.testing.assert_array_equal(a,b)
        for env in envs:
            env.reset()
        for row in envs[0].step(np.array([[-1,0,0,0,0]]*2))[3]:
            assert abs(row['base_speed'])<1e-8
    finally:
        for env in envs:
            env.close()
    max_total,max_shape=0.,0.
    shape_n=0
    for end in range(4096,65537,4096):
        with np.load(rollout(end)) as d:
            max_total=max(max_total,float(np.abs(d['raw_reward']-d['reward_components'].sum(-1)).max()))
            # On reset or the first row of an archived chunk the actual prior distance may be absent.
            mask=~d['episode_starts'][1:].astype(bool)
            current=d['distance'][1:]
            predicted=2*SPEC['dense']*d['elapsed'][1:]*np.maximum(0,1-current/SPEC['scale'])+SPEC['progress']*(d['distance'][:-1]-current)
            predicted=np.where((d['phase'][1:]<2)&(d['safety'][1:]==0),predicted,0)
            actual=d['reward_components'][1:,...,list(d['reward_component_names']).index('broad_distance')]
            max_shape=max(max_shape,float(np.abs((actual-predicted)[mask]).max()))
            shape_n+=int(mask.sum())
    assert max_total<1e-5 and max_shape<1e-5
    out=dict(actor_hash=initial[0],archive_steps=65536,reward_max_error=max_total,shape_steps=shape_n,
        shape_max_error=max_shape,checks=['PopArt invariance and state reload','PPO gradient at clip edges','PCGrad geometry and RNG',
        'component GAE linearity with terminal and truncation examples','zero-variance rare Head',
        'baseline physics and stop command','Actor initial hash'])
    if legacy:
        from notebook_workflow import regression
        from validation import validate
        out['legacy_tests']=regression(HERE/'runs')
        out['v22_validation']=validate(HERE/'runs/v22_regression')
    write(HERE/'runs/validation.json',out)
    return out

if __name__=='__main__':
    print(run())
