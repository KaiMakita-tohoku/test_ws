"""Fixture for C grasp-and-drive-away: retreat distance from the settings, success and potential."""


def validate_runaway(device):
    env=make_batch(4,device,TASK_MODE,SEED)
    ref=make_batch(4,device,LEGACY_MODE,SEED)
    D,C=env.retreat.distance,env.retreat.clearance
    assert env.task_runaway and not ref.task_runaway
    assert D==float(RUNAWAY_DISTANCE) and C==float(RUNAWAY_CLEARANCE) and ref.retreat.distance==.75
    assert (env.retreat.weight,env.retreat.bonus,env.retreat.gamma)==(ref.retreat.weight,ref.retreat.bonus,ref.retreat.gamma)
    # Held lanes with the grasp position ahead of the base: D-0.1, D+0.1, 0.75+0.1, 0.75-0.1.
    offsets=(D-.1,D+.1,.85,.65)
    for e in (env,ref):
        for i,off in enumerate(offsets):
            e.grasped[i]=True; e.phase[i]=True; e.normal_grasp[i]=True
            e.grasp_base[i]=e.drive.pose[i]; e.grasp_base[i,0]+=off
        e.phi=torch.zeros_like(e.phi)
    assert bool((env.clearance()>C+.1).all())
    action=torch.zeros((4,4),dtype=torch.float64,device=device)
    before=env.episode_components.clone()
    a=env.step(action); b=ref.step(action)
    got=a[5]['reason'].tolist()
    assert got==[0,5,0,0], got
    legacy=b[5]['reason'].tolist()
    assert legacy==[5,5,5,0], legacy
    # Running lanes: shaping = weight*(gamma*Phi'-0), Phi'=min(d/D, clearance/C).
    gained=env.episode_components-before
    d=(env.drive.pose[:,:2]-env.grasp_base[:,:2]).norm(dim=-1)
    phi=torch.minimum((d/D).clamp(0,1),(env.clearance()/C).clamp(0,1))
    expected=env.retreat.weight*env.retreat.gamma*phi
    for i in (0,2,3):
        torch.testing.assert_close(gained[i,4],expected[i],rtol=0,atol=1e-12)
    # Settings out of range are refused by RetreatConfig, small positive values accepted.
    saved={k:globals().get(k) for k in ('RUNAWAY_DISTANCE','RUNAWAY_CLEARANCE')}
    try:
        for key in saved:
            globals()[key]=0.
            try:
                make_batch(1,device,TASK_MODE,SEED)
            except ValueError:
                pass
            else:
                raise AssertionError(f'{key}=0 accepted')
            globals()[key]=1e-6
            make_batch(1,device,TASK_MODE,SEED)
            globals()[key]=saved[key]
    finally:
        for k,v in saved.items():
            if v is None: globals().pop(k,None)
            else: globals()[k]=v
    return dict(device=device,mode=TASK_MODE,distance=D,clearance=C,reasons=got,legacy_reasons=legacy,
                shaping=[float(gained[i,4]) for i in (0,2,3)])
