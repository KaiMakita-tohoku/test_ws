"""Fixtures for A/B-I-Auto-v3: PPO target_kl early stop and B's gripper-distance potential."""


def validate_auto_v3(device):
    from dataclasses import replace
    result={}
    env=make_batch(2,device,TASK_MODE,SEED)
    assert env.auto_v2 and env.auto_v3
    assert standard_ppo().target_kl==float(globals().get('PPO_TARGET_KL',0.))
    if env.paper=='B':
        # The first potential uses the gripper-to-guide distance, not the base goal distance.
        w,c=env.reward_weights,env.c
        tool,ee,_,_=env.kinematics()
        radius=tool[:,:2].norm(dim=-1)
        expected=w['radius']*radius-w['base_speed']*(ee-env.guide[:,:2]).norm(dim=-1)/c.dt
        torch.testing.assert_close(env.shaping_potential()[:,0],expected,rtol=0,atol=1e-12)
        result['b_potential']=True
    # target_kl: a tiny threshold stops after the first epoch, 0 runs every epoch.
    for target,expected_epochs in ((1e-12,1),(0.,3)):
        settings=replace(standard_ppo(),steps=4,batch=8,epochs=3,target_kl=target)
        trainer=LoggedTrainer(PPOEnvironment(make_batch(4,device,TASK_MODE,SEED)),settings,device,SEED)
        storage,adv,ret,_=trainer.collect()
        metrics=trainer.update(storage,adv,ret)
        assert bool(metrics.isfinite().all())
        assert trainer.ppo_epochs_run==expected_epochs,(target,trainer.ppo_epochs_run)
        result[f'epochs_target_{target}']=trainer.ppo_epochs_run
    return dict(device=device,**result)
