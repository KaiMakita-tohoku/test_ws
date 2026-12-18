"""Fixtures for C-IR-Auto-Forward-v3: the distance term is a telescoping potential difference."""


def validate_auto_v3(device):
    env=make_batch(8,device,TASK_MODE,SEED)
    assert env.auto_v2 and env.auto_v3
    _,_,_,rel=env.kinematics()
    torch.testing.assert_close(env.approach_phi,-rel.norm(dim=-1),rtol=0,atol=0)
    generator=torch.Generator(device=device).manual_seed(0)
    checked=0
    for _ in range(20):
        action=torch.rand((8,4),generator=generator,device=device,dtype=torch.float64)*2-1
        before=env.episode_components[:,0].clone()
        phi_before=env.approach_phi.clone()
        was_phase=env.phase.clone()
        _,_,term,trunc,_,info=env.step(action)
        keep=~(term|trunc)&~was_phase
        gained=env.episode_components[:,0]-before
        _,_,_,rel=env.kinematics()
        torch.testing.assert_close(env.approach_phi[keep],-rel.norm(dim=-1)[keep],rtol=0,atol=0)
        torch.testing.assert_close(gained[keep],(env.approach_phi-phi_before)[keep],rtol=0,atol=1e-12)
        checked+=int(keep.sum())
    # Stopping still pays nothing on the distance term (the penalty per step is gone).
    still=make_batch(1,device,TASK_MODE,SEED)
    for _ in range(3):
        still.step(still.tensor([[-1.,0.,0.,0.]]))
    stopped=abs(float(still.episode_components[0,0]))
    assert stopped<1e-3, stopped
    # The v2 mode in this Notebook keeps the per-step penalty.
    v2=make_batch(1,device,'C_IR_AUTO_FORWARD_V2',SEED)
    assert v2.auto_v2 and not v2.auto_v3
    v2.step(v2.tensor([[-1.,0.,0.,0.]]))
    assert float(v2.episode_components[0,0])<-.05
    return dict(device=device,telescoping_lane_steps=checked,still_distance_sum=stopped)
