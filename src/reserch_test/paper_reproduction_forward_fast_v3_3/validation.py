"""Stage comparisons using identical state, action and reset tapes."""
OBS_FIELDS=('ee_base_x_m','ee_base_y_m','object_gripper_x_m','object_gripper_y_m',
            'object_base_x_m','object_base_y_m','joint_0_rad','joint_1_rad','joint_3_rad',
            'joint_0_rad_s','joint_1_rad_s','joint_3_rad_s','opening_fraction','phase',
            'grasp_base_x_m','grasp_base_y_m')


def comparison_record(name,reference,actual,*,rtol,atol,timeline=True):
    # CPU work is limited to a failed comparison and the rollout boundary.
    if not reference.is_floating_point():
        bad=reference!=actual
    else:
        bad=~torch.isclose(actual,reference,rtol=rtol,atol=atol)
    if not bool(bad.any()):
        return None
    r,a,mask=reference.detach().cpu(),actual.detach().cpu(),bad.cpu()
    indexes=mask.nonzero()
    first=tuple(indexes[0].tolist())
    error=(a.double()-r.double()).abs().nan_to_num(nan=float('inf'))
    max_i=int(torch.where(mask,error,-1.).flatten().argmax())
    maximum=tuple(int(x) for x in torch.unravel_index(torch.tensor(max_i),r.shape))
    def point(index):
        out=dict(index=index,reference=r[index].item(),actual=a[index].item())
        if timeline and len(index)>=2:
            out.update(step=index[0],lane=index[1])
        if name in ('obs','terminal_obs','next_obs') and len(index)==3:
            out['observation_component']=OBS_FIELDS[index[2]]
        return out
    return dict(tensor=name,shape=list(r.shape),dtype=str(reference.dtype),
                reference_device=str(reference.device),actual_device=str(actual.device),
                mismatched_elements=len(indexes),affected_lanes=(
                    indexes[:,1].unique().tolist() if timeline and indexes.shape[1]>=2 else []),
                max_absolute_error=error[maximum].item(),first=point(first),maximum=point(maximum),
                atol=atol,rtol=rtol)


def cpu_tree(data):
    if isinstance(data,dict):
        return {k:cpu_tree(v) for k,v in data.items()}
    if isinstance(data,torch.Tensor):
        return data.detach().cpu()
    return data


def compare_and_save(a,b,ref,actual,extra_ref,extra_actual,initial,noise,resets,folder,backend,rollout):
    records=[]
    for name,x in ref.items():
        detail=comparison_record(name,x,actual[name],atol=2e-6,rtol=1e-6)
        if detail:
            records.append(detail)
    for name,x in extra_ref.items():
        exact=name in ('reason','reset_mask','fault','grasped','new_grasp','collision_after_grasp','entry')
        is_state=name.startswith(('pre_reset.','post_reset.'))
        atol=(1e-7 if name.endswith('arm.acceleration') else 1e-8) if is_state else 2e-6
        detail=comparison_record(name,x,extra_actual[name],atol=0. if exact else atol,
                                 rtol=0. if exact or is_state else 1e-6)
        if detail:
            records.append(detail)
    if not records:
        return
    def describe(record):
        first=record['first']
        return (first.get('step',10**9),first.get('lane',10**9))
    records.sort(key=describe)
    first=records[0]['first']
    step,lane=first['step'],first['lane']
    def timestep(g,buffer):
        trace=dict(zip(TRACE_NAMES,g.event_tape[step,lane].cpu().tolist()))
        trace.update(action=buffer['action'][step,lane].cpu().tolist(),
                     reward=float(buffer['reward'][step,lane]),
                     terminated=bool(buffer['terminated'][step,lane]),
                     truncated=bool(buffer['truncated'][step,lane]),
                     reset_mask=bool(trace['done']))
        return trace
    stem=f'{backend}_{ref["obs"].shape[1]}lanes_rollout{rollout}'
    folder.mkdir(parents=True,exist_ok=True)
    (folder/f'{stem}.json').write_text(json.dumps(dict(
        backend=backend,rollout=rollout,first_detected=records[0],comparisons=records,
        reference_event=timestep(a,ref),actual_event=timestep(b,actual),
        observation_fields=OBS_FIELDS,replay=f'{stem}.pt'),indent=2))
    torch.save(cpu_tree(dict(initial=initial,raw_actions=ref['action'],policy_noise=noise,
                   reset_noise=resets,policy=a.trainer.policy.state_dict(),
                   config=vars(a.trainer.config),lane=lane,step=step,
                   reference_lane={k:x[:,lane] for k,x in {**ref,**extra_ref}.items()},
                   actual_lane={k:x[:,lane] for k,x in {**actual,**extra_actual}.items()})),
               folder/f'{stem}.pt')
    raise AssertionError(f'{backend} rollout {rollout}, {records[0]["tensor"]}, step {step}, lane {lane}: {stem}.json')


def audit_trace(graph,adv,ret):
    result=dict(advantage=adv,returns=ret,**graph.physics_tape)
    for key in ('reason','fault','grasped','collision_after_grasp'):
        result[key]=graph.event_tape[...,TRACE_NAMES.index(key)]
    result['new_grasp']=graph.event_tape[...,TRACE_NAMES.index('new_normal_grasp')]
    result['reset_mask']=graph.event_tape[...,TRACE_NAMES.index('done')]
    return result


def validate_statistics(device,*,steps,rollouts,lanes=None,backend='FULL_GRAPH',log_dir=None):
    from dataclasses import replace
    lanes=lanes or (1024 if steps==50 else 8)
    config=replace(standard_ppo(),steps=steps,batch=1024 if steps==50 else 8)
    cuda=torch.device(device).type=='cuda'
    folder=Path(log_dir or 'statistics_v3_3_failures')
    def make(mode):
        env=make_batch(lanes,device,TASK_MODE,SEED)
        adapter=PPOEnvironment(env)
        adapter.audit_events=True
        adapter.audit_physics=True
        trainer=LoggedTrainer(adapter,config,device,SEED)
        with torch.no_grad():
            trainer.policy.action_net.weight.zero_()
            trainer.policy.action_net.bias.copy_(env.tensor([-1.,0.,0.,0.]))
        if cuda:
            enable_backend(env,mode)
        return trainer
    reference,optimized=make('EAGER'),make(backend)
    reference.env.env.reset(seed=SEED)
    seed_event_fixtures(reference.env.env)
    reference.obs.copy_(reference.env.env.observe())
    restore(optimized.env.env,capture(reference.env.env))
    optimized.obs.copy_(reference.obs)
    optimized.policy.load_state_dict(reference.policy.state_dict())
    a,b=RolloutGraph(reference),RolloutGraph(optimized)
    b.forced_actions=torch.empty_like(b.storage['action'])
    random=torch.Generator(device=device).manual_seed(SEED+19)
    rows=[]
    for i in range(rollouts):
        for learner in (reference,optimized):
            learner.env.begin_rollout()
        initial=dict(reference=capture(reference.env.env),optimized=capture(optimized.env.env),
                     reference_obs=reference.obs.clone(),optimized_obs=optimized.obs.clone())
        noise=torch.randn(a.policy_noise.shape,device=device,generator=random)
        if i==0:
            noise[0].zero_()
        resets=torch.rand(a.reset_noise.shape,device=device,dtype=torch.float64,generator=random)*2-1
        try:
            ref,adv,ret,_=a.collect(policy_noise=noise,reset_noise=resets,capture=False)
            b.forced_actions.copy_(ref['action'])
            actual,new_adv,new_ret,_=b.collect(policy_noise=noise,reset_noise=resets,
                                              capture=cuda and backend=='FULL_GRAPH')
        except Exception:
            folder.mkdir(parents=True,exist_ok=True)
            torch.save(cpu_tree(dict(initial=initial,policy_noise=noise,reset_noise=resets,
                       policy=reference.policy.state_dict(),config=vars(config))),
                       folder/f'{backend}_{lanes}lanes_rollout{i}_capture_replay.pt')
            raise
        compare_and_save(a,b,ref,actual,audit_trace(a,adv,ret),audit_trace(b,new_adv,new_ret),
                         initial,noise,resets,folder,backend,i)
        a_rows,b_rows=check_event_tape(a,ref),check_event_tape(b,actual)
        assert a_rows==b_rows
        if i==0:
            torch.testing.assert_close(b.event_tape[0,:6,1].long(),
                                      torch.tensor([0,1,6,5,7,1],device=device))
            assert b_rows['success']>=1 and b_rows['grasps']>=1 and b_rows['faults']>=1
        torch.testing.assert_close(reference.obs,optimized.obs,rtol=1e-6,atol=2e-6)
        for group,values in capture(reference.env.env).items():
            actual_state=capture(optimized.env.env)[group]
            for name,value in values.items():
                tolerance=1e-7 if (group,name)==('arm','acceleration') else 1e-8
                torch.testing.assert_close(value,actual_state[name],rtol=0,atol=tolerance)
        rows.append(b_rows)
    # Compare a fixed real rollout minibatch update separately. The planted-fault
    # rollout is never used for this update or any training.
    if cuda and steps==50 and backend=='FULL_GRAPH':
        check=NamedComparison('fixed_ppo',folder)
        x,y=make('EAGER'),make('EAGER')
        enable_optimizer(y,backend)
        sample=standard_ppo().batch
        action_noise=torch.randn(a.policy_noise.shape,device=device,generator=random)
        clean=RolloutGraph(x)
        x.env.begin_rollout()
        data,advantage,returns,_=clean.collect(policy_noise=action_noise,capture=False)
        if bool(x.env.fault_code.any()):
            raise RuntimeError('Unexpected fault in clean PPO comparison')
        flat=[data[k].flatten(0,1)[:sample] for k in ('obs','action','logp')]
        batch=tuple(flat+[advantage.flatten()[:sample],returns.flatten()[:sample]])
        check.close('ppo.parameter_update_metrics',optimizer_minibatch(x,batch),optimizer_minibatch(y,batch))
        for (name,p),q in zip(x.policy.named_parameters(),y.policy.parameters()):
            check.close('ppo.parameter.'+name,p,q)
    return dict(device=str(device),captured=cuda and backend=='FULL_GRAPH',backend=backend,
                lanes=lanes,steps=steps,rollouts=rows)
