"""Fixture for B-I-Auto-v6: the holding terms as a potential capped at the 2 s success hold time."""


def validate_auto_v6(device,steps=45,lanes=8):
    v5_mode=TASK_MODE.replace('_V6','_V5')
    env=make_batch(lanes,device,TASK_MODE,SEED)
    ref=make_batch(lanes,device,v5_mode,SEED)
    assert env.auto_v6 and env.auto_v5 and not ref.auto_v6
    w=env.reward_weights
    held_lanes=lanes//2
    # Half of the lanes start with the object wholly between the fingers (closure then capture);
    # the guide point sits on the object so the hold runs past 2 s without the success ending it.
    for e in (env,ref):
        _,ee,yaw,_=e.kinematics()
        e.object_pose[:held_lanes]=torch.cat((ee,yaw[:,None]),-1)[:held_lanes]
        e.entry[:held_lanes]=True
        e.guide[:held_lanes,:2]=e.object_pose[:held_lanes,:2]
        e.shaping_phi=e.shaping_potential()

    def hold_arm(e):
        lo,hi=e.arm.kin.u_lower,e.arm.kin.u_upper
        return torch.cat((e.tensor([-1.,0.]).expand(e.num_envs,2),2*(e.arm.q-lo)/(hi-lo)-1),-1)

    def phi(e):
        return w['hold']*e.hold.clamp_max(2.)+w['held']*e.grasped.to(e.hold.dtype)

    checked=held=past_cap=0
    for _ in range(steps):
        before=env.episode_components.clone(); before_ref=ref.episode_components.clone()
        phi0=phi(env)
        a=env.step(hold_arm(env)); b=ref.step(hold_arm(ref))
        assert torch.equal(a[0],b[0]) and torch.equal(a[2],b[2]) and torch.equal(a[3],b[3])
        assert torch.equal(env.hold,ref.hold) and torch.equal(env.grasped,ref.grasped)
        keep=~(a[2]|a[3])
        diff=(env.episode_components-before)-(ref.episode_components-before_ref)
        phi1=phi(env)
        # The v5 term, written as v5 writes it: python float * bool tensor rounds held to float32.
        per_step=w['hold']*env.hold+w['held']*env.grasped
        torch.testing.assert_close(diff[keep,3],(phi1-phi0)[keep],rtol=0,atol=1e-9)
        torch.testing.assert_close(diff[keep,4],-per_step[keep],rtol=0,atol=1e-9)
        others=diff[keep][:,[0,1,2,5]]
        torch.testing.assert_close(others,torch.zeros_like(others),rtol=0,atol=0)
        # Past the cap a continued hold pays nothing.
        capped=keep&(env.hold>2.)&(phi0==phi1)
        past_cap+=int(capped.sum())
        held+=int((keep&env.grasped).sum())
        checked+=int(keep.sum())
    assert held>0 and past_cap>0,(held,past_cap)
    bound=w['hold']*2.+w['held']
    assert float(phi(env).max())<=bound+1e-12
    return dict(device=device,lane_steps=checked,held_lane_steps=held,past_cap_lane_steps=past_cap,
                max_hold_seconds=float(env.hold.max()),potential_bound=bound)
