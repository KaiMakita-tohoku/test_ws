"""Check the new notebook without CUDA or running its training cells."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'paper_reproduction_forward'))
import runpy
load=runpy.run_path(str(HERE.parent/'paper_reproduction_forward'/'test_cpu.py'))['load']


def main():
    with TemporaryDirectory() as temp:
        original=Path(temp)/'original'
        original.mkdir()
        a=load('reproduction_C_inequality_retreat_auto_forward_gpu.ipynb',original)
        new=Path(temp)/'new'
        new.mkdir()
        b=load('reproduction_C_inequality_retreat_auto_forward_fast_gpu.ipynb',new)
        torch=b['torch']
        print(b['validate_forward']('cpu'),b['validate']('cpu'))
        envs=[ns['make_batch'](16,'cpu',ns['TASK_MODE'],42) for ns in (a,b)]
        for env in envs:
            env.drive.time[:4]=env.c.duration-env.c.dt*.5
        gen=torch.Generator().manual_seed(11)
        def compare(x,y):
            if isinstance(x,dict):
                for k in x:
                    compare(x[k],y[k])
            elif isinstance(x,tuple):
                for u,v in zip(x,y):
                    compare(u,v)
            else:
                torch.testing.assert_close(x,y,atol=0,rtol=0,equal_nan=True)
        for _ in range(16):
            ctrl=torch.rand((16,4),generator=gen)*2-1
            compare(*(env.step(ctrl,record_fault=True) for env in envs))
        from dataclasses import replace
        cfg=replace(b['standard_ppo'](),steps=4,batch=16,epochs=1)
        e=b['make_batch'](4,'cpu',b['TASK_MODE'],42)
        learner=b['LoggedTrainer'](b['PPOEnvironment'](e),cfg,'cpu',42)
        e.drive.time[:2]=e.c.duration-e.c.dt*.5
        rollout=b['RolloutGraph'](learner)
        actions=torch.randn(rollout.policy_noise.shape,generator=gen)
        resets=torch.rand(rollout.reset_noise.shape,generator=gen,dtype=torch.float64)*2-1
        initial=b['capture'](e)
        obs=learner.obs.clone()
        samples,adv,ret,_=rollout.collect(policy_noise=actions,reset_noise=resets,capture=False)
        final=b['capture'](e)
        b['restore'](e,initial)
        for i in range(cfg.steps):
            torch.testing.assert_close(samples['obs'][i],obs,atol=0,rtol=0)
            policy=learner.policy
            with torch.no_grad():
                latent,_=policy.mlp_extractor(policy.extract_features(obs))
                raw=policy.action_net(latent)+policy.log_std.exp()*actions[i]
                values,logp,_=policy.evaluate_actions(obs,raw)
            e.rollout_reset_noise=resets[i]
            obs,reward,term,trunc,terminal,_=e.step(raw.clamp(-1,1))
            for key,want in (('action',raw),('value',values.flatten()),('logp',logp),
                             ('reward',reward),('terminated',term),('truncated',trunc)):
                torch.testing.assert_close(samples[key][i],want,rtol=1e-6,atol=1e-7)
            torch.testing.assert_close(samples['next_value'][i],policy.predict_values(terminal).flatten())
        compare(final,b['capture'](e))
        assert bool(torch.isfinite(learner.update(samples,adv,ret)).all())
        def short_eval_batch(*args):
            env=b['make_batch'](*args)
            env.c=replace(env.c,duration=.4)
            env.drive.cfg=replace(env.drive.cfg,duration=.4)
            return env
        context=dict(DEVICE='cpu',TASK_MODE=b['TASK_MODE'],SEED=42,make_batch=short_eval_batch)
        reference=a['evaluate'](context,learner,Path(temp)/'reference.json',2,False,False)
        batched=b['evaluate'](context,learner,Path(temp)/'batched.json',2,False,False)
        for x,y in zip(reference['episodes'],batched['episodes']):
            assert (x['seed'],x['reason'],x['episode_steps'])==(y['seed'],y['reason'],y['episode_steps'])
        print(dict(batched_evaluation_episodes=2,eager_bitwise_transitions=256,full_rollout_cpu_emulation_transitions=16,
                   fixed_noise_advantage_and_ppo_finite=True))


if __name__=='__main__':
    main()
