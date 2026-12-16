from tempfile import TemporaryDirectory


def validate(device):
    from dataclasses import replace
    results={}
    env=make_batch(2,device,'C_IR')
    t=env.tensor
    # Compare independent Tensor implementations of swept contact and scalar C.
    rng=np.random.default_rng(813)
    old=rng.uniform(-.11,.11,(64,2))
    new=old+rng.uniform(-.020,.020,(64,2))
    previous=rng.uniform(-np.pi,np.pi,64)
    current=previous+rng.uniform(-.20,.20,64)
    yes=torch.ones(64,device=device,dtype=torch.bool)
    no=~yes
    entry,depart,hit,overflow=env.sweep.audit(t(old),t(previous),t(new),t(current),
            t(np.full(64,cfg.opening)),no,no,yes)
    for i in range(64):
        state={}
        entered,error=audit(cfg,old[i],previous[i],new[i],current[i],cfg.opening,False,state)
        assert bool(entry[i])==entered and bool(hit[i])==(error is not None) and not bool(overflow[i]),i
        if error is None:
            assert bool(depart[i])==state['departing'],i
    results['sweep_cases']=64
    for mode in ('C_I','C_IR'):
        single=make_batch(1,device,mode)
        initial=capture(single)
        action=t([[.2,-.1,.10,-.15,1.]])
        wanted=[]
        for _ in range(4):
            wanted.append(single.step(action))
            if bool((wanted[-1][2]|wanted[-1][3])[0]):
                break
        for n in (1,16,64,256):
            batch=make_batch(n,device,mode)
            for key,value in initial.items():
                for name,item in value.items():
                    value[name]=item[:1].expand(n,*item.shape[1:]).clone()
            restore(batch,initial)
            for want in wanted:
                actual=batch.step(action.expand(n,5))
                # Reset RNG consumption is allowed to vary with batch size.
                for a,b in zip(actual[1:5],want[1:5]):
                    torch.testing.assert_close(a[:1],b,atol=1e-8,rtol=0)
            before=capture(batch)
            mask=torch.arange(n,device=device)==0
            batch.reset(mask)
            after=capture(batch)
            for key in before:
                for name in before[key]:
                    torch.testing.assert_close(before[key][name][1:],after[key][name][1:],atol=0,rtol=0)
    results['batch_sizes']=[1,16,64,256]
    # Independently exercise held, release, retreat success, and timeout
    # from explicit synthetic diagnostic states.
    env=make_batch(4,device,'C_IR')
    env.phase[:3]=True
    env.grasped[:3]=True
    env.grasp_base=env.drive.pose.clone()
    env.grasp_base[0,0]+=.8
    env.drive.time[3]=cfg.duration-.01
    action=t([[0,0,0,0,1],[0,0,0,0,-1],[0,0,0,0,1],[0,0,0,0,-1]])
    _,_,term,trunc,final,info=env.step(action)
    assert info['reason'].tolist()==[5,4,0,6],info['reason']
    assert term.tolist()==[True,True,False,False] and trunc.tolist()==[False,False,False,True]
    assert torch.isfinite(final).all()
    results['event_reasons']=info['reason'].tolist()
    for mode in ('C_I','C_IR'):
        grasp_env=make_batch(1,device,mode)
        _,ee,yaw,_=grasp_env.kinematics()
        # Synthetic legal post-entry state. The grip command still has to
        # make the closing and capture transition itself.
        grasp_env.object_pose=torch.cat((ee,yaw[:,None]),-1)
        grasp_env.entry[:]=True
        grasp_env.opening[:]=.041
        _,reward,term,trunc,_,info=grasp_env.step(t([[0.,0.,0.,0.,1.]]))
        assert bool(info['grasped'][0]) and bool(info['held'][0])
        assert abs(float(info['components'][0,2])-10.)<1e-10
        assert bool(term[0])==(mode=='C_I') and not bool(trunc[0])
        assert abs(float(info['pick_speed'][0]))<1e-12
    results['synthetic_stop_grasp_both_modes']=True
    cfg_short=replace(standard_ppo(),steps=4,batch=8,epochs=1)
    trainer=LoggedTrainer(PPOEnvironment(make_batch(2,device,'C_IR')),cfg_short,device,42)
    storage,adv,returns,_=trainer.collect()
    baseline=Trainer(PPOEnvironment(make_batch(2,device,'C_IR')),cfg_short,device,42)
    baseline.policy.load_state_dict(trainer.policy.state_dict())
    _,_,ratio,_=loss(trainer.policy,storage['obs'].flatten(0,1),
        storage['action'].flatten(0,1),storage['logp'].flatten(),adv.flatten(),
        returns.flatten(),cfg_short.clip)
    torch.testing.assert_close(ratio,torch.ones_like(ratio),rtol=0,atol=1e-6)
    with torch.random.fork_rng(devices=[trainer.device.index or 0] if trainer.device.type=='cuda' else []):
        baseline.update(storage,adv,returns)
    metrics=trainer.update(storage,adv,returns)
    maximum=max(float((a-b).detach().abs().max()) for a,b in
                zip(baseline.policy.parameters(),trainer.policy.parameters()))
    assert maximum<=1e-8
    results['fixed_rollout_parameter_max_abs']=maximum
    assert bool(metrics.isfinite().all())
    with TemporaryDirectory() as d:
        path=Path(d)/'smoke.pt'
        checkpoint(trainer,path)
        expected,_,_,_=trainer.collect()
        restarted=LoggedTrainer(PPOEnvironment(make_batch(2,device,'C_IR')),cfg_short,device,42)
        load_checkpoint(restarted,path)
        replay,_,_,_=restarted.collect()
        for key in expected:
            torch.testing.assert_close(expected[key],replay[key],atol=1e-9,rtol=0)
    results.update(smoke_transitions=8,checkpoint_replay=True,metrics=metrics.detach().cpu().tolist())
    return results


def compare_devices(device):
    """Same explicit reset state and actions on CPU and CUDA."""
    maximum=0.
    for mode in ('C_I','C_IR'):
        for n in (1,16,64,256):
            cpu=make_batch(n,'cpu',mode)
            gpu=make_batch(n,device,mode)
            restore(gpu,capture(cpu))
            generator=torch.Generator().manual_seed(231)
            for _ in range(4):
                command=torch.rand((n,5),generator=generator)*.7-.35
                a,b=cpu.step(command),gpu.step(command.to(device))
                for left,right in zip(a[1:5],b[1:5]):
                    right=right.cpu()
                    torch.testing.assert_close(left,right,atol=2e-6,rtol=0)
                    if left.is_floating_point():
                        maximum=max(maximum,float((left-right).abs().max()))
                for key in ('reason','grasped','base','ee','joints','object_pose','components'):
                    torch.testing.assert_close(a[5][key],b[5][key].cpu(),atol=2e-8,rtol=0)
                # CUDA and CPU random streams are allowed to differ after reset.
                restore(gpu,capture(cpu))
    return {'max_abs_reward_terminal_observation':maximum,'sizes':[1,16,64,256]}


def compare_multi_reset(device,mode,steps=32):
    """Compare a long shared trajectory and only synchronize new reset states."""
    cpu=make_batch(16,'cpu',mode)
    gpu=make_batch(16,device,mode)
    # Stagger timeouts to exercise multiple independent resets without
    # changing the environment configuration or training runtime.
    cpu.drive.time[:8]=cpu.tensor([cfg.duration-.12*(i+1) for i in range(8)])
    restore(gpu,capture(cpu))
    generator=torch.Generator().manual_seed(23109)
    max_error=0.
    resets=0
    reset_steps=0
    for _ in range(steps):
        action=.14*torch.rand((16,5),generator=generator)-.07
        a,b=cpu.step(action),gpu.step(action.to(device))
        for left,right in zip(a[1:5],b[1:5]):
            right=right.cpu()
            torch.testing.assert_close(left,right,atol=2e-6,rtol=0)
            if left.is_floating_point():
                max_error=max(max_error,float((left-right).abs().max()))
        for k in ('reason','grasped','held','base','ee','joints','object_pose','components'):
            torch.testing.assert_close(a[5][k],b[5][k].cpu(),atol=2e-8,rtol=0)
        mask=a[2]|a[3]
        resets+=int(mask.sum())
        reset_steps+=int(mask.any())
        gpu_mask=mask.to(device)
        cpu_state,gpu_state=capture(cpu),capture(gpu)
        for group in cpu_state:
            for key,x in cpu_state[group].items():
                gpu_state[group][key][gpu_mask]=x[mask].to(device)
        restore(gpu,gpu_state)
    assert reset_steps>=2
    return dict(steps=steps,lanes=16,reset_events=resets,distinct_reset_steps=reset_steps,
                maximum_abs_error=max_error)
