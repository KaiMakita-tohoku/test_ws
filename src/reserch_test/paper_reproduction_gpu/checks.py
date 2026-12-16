"""Reference parity and regression probes."""
import numpy as np
import torch
from stable_baselines3.common.buffers import RolloutBuffer
from learning import gae, loss, policy_for
from tensor_physics import drive_predict, relative_position_command, quintic, quintic_at, polygons_overlap


def kernels(ctx, kin, device='cpu'):
    ref = ctx['make_env']()
    ref.reset(seed=42)
    arm, drive = ref.e.arm, ref.e.drive
    rng = np.random.default_rng(4313)
    q = np.vstack((arm.reference.q, rng.uniform(arm.lower, arm.upper, size=(1024, 3))))
    qs = torch.tensor(q, device=device)
    resolved, valid = kin.constrained_angles(qs)
    predicted = kin(resolved.nan_to_num())
    error, mask, xyz = [], [], []
    for i, row in enumerate(q):
        try:
            full = arm.kin.motion(row, np.zeros(3), np.zeros(3))[0]
        except ValueError:
            mask.append(False)
            continue
        mask.append(True)
        error.append(full - resolved[i].cpu().numpy())
        transform, _ = arm.model.fk(full, True)
        xyz.append(transform[:3,3] + ref.e.c.tool_offset*transform[:3,0] - predicted[1][i].cpu().numpy())
    np.testing.assert_array_equal(valid.cpu(), mask)
    kerr, xerr = np.abs(error).max(), np.abs(xyz).max()
    assert max(kerr, xerr) < 1e-11
    pose = rng.uniform(-3,3,(64,3))
    velocity = rng.uniform(-1,1,(64,2))
    velocity[:3,1] = (0.,1e-14,-1e-14)
    tensor = lambda value: torch.as_tensor(value, device=device, dtype=torch.float64)
    p, w = drive_predict(tensor(pose), tensor(np.zeros((64,2))),
        *tensor(velocity).T, .02, tensor(drive.axle_offset), drive.heading_offset,
        drive.track, tensor(list(drive.wheel_signs.values())), drive.wheel_radius)
    expected_p, expected_w = [], []
    for pos, motion in zip(pose, velocity):
        drive.reset(pos)
        out, wh = drive.predict(*motion,.02)
        expected_p.append(out)
        expected_w.append(list(wh.values()))
    derr = max(np.max(np.abs(p.cpu().numpy()-expected_p)), np.max(np.abs(w.cpu().numpy()-expected_w)))
    assert derr < 1e-12
    u = qs[:1]
    action = tensor([[.2, -.1, .6, -.8, .3]])
    yaw = tensor([-.5])
    expected = relative_position_command(kin, u, yaw, action)
    batch = {}
    for n in (1,16,64,256):
        others = qs[1:n]
        candidates = torch.cat((others,u))
        actual = relative_position_command(kin, candidates, yaw.expand(n), action.expand(n,-1))[-1:]
        torch.testing.assert_close(actual,expected,rtol=0,atol=1e-12)
        batch[n] = float((actual-expected).abs().max().cpu())
    from single_pickplace.rl.planar_grasp.twist_arm import Quintic
    start, vel, acc, target = rng.normal(size=(4,64,3))
    duration = rng.uniform(.12,6.,64)
    sample = rng.uniform(size=64)*duration
    coeff = quintic(*(tensor(a) for a in (start,vel,acc,target,duration)))
    state = torch.stack(quintic_at(coeff,tensor(duration),tensor(sample)),dim=1)
    expected = [Quintic(q,v,dd,g,d) for q,v,dd,g,d in zip(start,vel,acc,target,duration)]
    coeff_error = np.max(np.abs(coeff.cpu().numpy()-np.stack([p.coeff for p in expected])))
    state_error = np.max(np.abs(state.cpu().numpy()-np.asarray([p.at(t) for p,t in zip(expected,sample)])))
    assert max(coeff_error,state_error) < 1e-9
    from single_pickplace.manipulator_environment import Box2D, polygons_overlap as reference_sat
    table = Box2D((0,0,0),(1,.6)).polygon()
    collision_inputs = np.stack([
        Box2D((x,y,yaw),(.2,.2)).polygon()
        for x,y,yaw in rng.uniform(-.8,.8,(128,3))
    ] + [Box2D((x,0,0),(.2,.2)).polygon() for x in (.6-1e-10,.6,.6+1e-10)])
    collision = polygons_overlap(tensor(collision_inputs),tensor(table))
    np.testing.assert_array_equal(collision.cpu(),[reference_sat(p,table) for p in collision_inputs])
    ref.close()
    return dict(sat_cases=len(collision_inputs),sat_mismatch=0,quintic_coeff_max_abs=float(coeff_error),quintic_state_max_abs=float(state_error),samples=len(q),valid=sum(mask),joint_rad=float(kerr),tool_m=float(xerr),
                drive_max_abs=float(derr), batch_dls=batch)


def ppo(env, config, device='cpu'):
    policy = policy_for(env, config, device)
    t,n = 5,4
    gen = np.random.default_rng(42)
    obs = gen.normal(size=(t,n,*env.observation_space.shape)).astype(np.float32)
    rng = torch.random.fork_rng(devices=[] if device=='cpu' else [torch.device(device).index or 0])
    with rng, torch.no_grad():
        o = torch.as_tensor(obs,device=device)
        a,v,lp = policy(o.flatten(0,1))
        v,lp,a = v.reshape(t,n),lp.reshape(t,n),a.reshape(t,n,-1)
    r = torch.as_tensor(gen.normal(size=(t,n)).astype(np.float32),device=device)
    terminal = torch.zeros_like(v,dtype=torch.bool); terminal[1,0]=True
    trunc = torch.zeros_like(terminal); trunc[2,1]=True
    next_v = torch.cat((v[1:],v[:1]))
    adv,ret = gae(r,v,next_v,terminal,trunc,config.gamma,config.gae)
    buffer = RolloutBuffer(t,env.observation_space,env.action_space,
        gamma=config.gamma,gae_lambda=config.gae,n_envs=n,device=device)
    starts = torch.zeros(n, dtype=torch.bool, device=device)
    for i in range(t):
        corrected = r[i] + config.gamma*next_v[i]*trunc[i]
        buffer.add(obs[i],a[i].cpu().numpy(),corrected.cpu().numpy(),starts.cpu().numpy(),v[i],lp[i])
        starts = terminal[i] | trunc[i]
    buffer.compute_returns_and_advantage(next_v[-1],starts.cpu().numpy())
    np.testing.assert_allclose(adv.cpu(),buffer.advantages,atol=2e-6,rtol=0)
    np.testing.assert_allclose(ret.cpu(),buffer.returns,atol=2e-6,rtol=0)
    with torch.no_grad():
        pl,vl,ratio,entropy=loss(policy,o.flatten(0,1),a.flatten(0,1),lp.flatten(),
                                adv.flatten(),ret.flatten(),config.clip)
    torch.testing.assert_close(ratio,torch.ones_like(ratio),rtol=0,atol=1e-6)
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.type_aliases import RolloutBufferSamples
    reference = PPO('MlpPolicy',env.vec,device=device,n_steps=t,batch_size=t*n,
                    learning_rate=config.lr,clip_range=config.clip,n_epochs=1,
                    policy_kwargs=dict(net_arch=dict(pi=config.network,vf=config.network),
                    activation_fn=torch.nn.LeakyReLU if config.mode=='A' else torch.nn.Tanh))
    reference.policy.load_state_dict(policy.state_dict())
    reference.set_logger(configure(format_strings=[]))
    # Freeze the exact same minibatch; differing shuffle RNGs are out of scope.
    with torch.no_grad():
        old = lp.flatten() + torch.linspace(-.33,.33,t*n,device=device)
    samples = RolloutBufferSamples(o.flatten(0,1),a.flatten(0,1),v.flatten(),
                                  old,adv.flatten(),ret.flatten())
    reference.rollout_buffer.get = lambda _: iter((samples,))
    reference.train()
    policy.optimizer.zero_grad()
    p_loss,v_loss,_,_ = loss(policy,samples.observations,samples.actions,old,
                              samples.advantages,samples.returns,config.clip)
    (p_loss + .5*v_loss).backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(),.5)
    gradients = max(float((p.grad - r.grad).abs().max().detach().cpu())
                    for p,r in zip(policy.parameters(),reference.policy.parameters()))
    policy.optimizer.step()
    parameters = max(float((p-r).abs().max().detach().cpu())
                     for p,r in zip(policy.parameters(),reference.policy.parameters()))
    assert max(gradients,parameters)<2e-6
    assert abs(float(p_loss.detach().cpu())-reference.logger.name_to_value['train/policy_gradient_loss'])<2e-6
    assert abs(float(v_loss.detach().cpu())-reference.logger.name_to_value['train/value_loss'])<2e-6
    return dict(gae_max_abs=float(np.max(np.abs(adv.cpu().numpy()-buffer.advantages))),
        return_max_abs=float(np.max(np.abs(ret.cpu().numpy()-buffer.returns))),
        ratio_max_abs=float((ratio-1).abs().max().cpu()),policy_loss=float(pl),value_loss=float(vl),
        entropy=float(entropy.mean()),gradient_max_abs=gradients, optimizer_parameters_max_abs=parameters)


def trajectories(ctx, create, mode):
    """Paired action replay with the entire initial physical/controller state copied."""
    import copy
    a,b = create(1,'reference','cpu'),create(1,'torch_cpu','cpu')
    try:
        a.reset(417)
        b.reset(417)
        b.vec.envs[0].__dict__.update(copy.deepcopy(a.vec.envs[0].__dict__))
        b.vec.envs[0].preconverted = mode == 'C'
        actions = np.random.default_rng(731).uniform(-.6,.6,(16,1,*a.action_space.shape))
        records = []
        for k,act in enumerate(actions,1):
            x,y = a.step(torch.from_numpy(act)),b.step(torch.from_numpy(act))
            row = dict(mode=mode,step=k)
            for i, key in ((0,'observation'),(1,'reward'),(4,'final_observation')):
                row[key+'_max_abs'] = float((x[i]-y[i]).abs().max())
                torch.testing.assert_close(x[i],y[i],rtol=0,atol=2e-7)
            for i in (2,3):
                assert torch.equal(x[i],y[i])
            l,r = a.vec.envs[0].e,b.vec.envs[0].e
            row.update(terminated=bool(x[2][0]),truncated=bool(x[3][0]),
                       reason=x[5][0]['reason'] if x[5] else l.reason)
            assert l.reason == r.reason and l.gripper.closed == r.gripper.closed
            assert l.arm.audit['continuing_safe_plan'] == r.arm.audit['continuing_safe_plan']
            for key,v,w in (('base',l.drive.base_pose,r.drive.base_pose),('q',l.arm.q,r.arm.q),
                            ('qd',l.arm.qd,r.arm.qd),('qdd',l.arm.qdd,r.arm.qdd),
                            ('object',l.object_xy,r.object_xy),('ee',l.state()[1],r.state()[1])):
                row[key+'_max_abs'] = float(np.max(np.abs(v-w)))
                np.testing.assert_allclose(v,w,atol=1e-9,rtol=0)
            records.append(row)
        return records
    finally:
        a.close()
        b.close()


def c2_profile(ctx):
    import cProfile
    import pstats
    env=ctx['make_env']()
    env.reset(seed=42)
    rng=np.random.default_rng(87)
    profiler=cProfile.Profile()
    try:
        profiler.enable()
        for _ in range(8):
            _,_,term,trunc,_=env.step(rng.uniform(-1,1,env.action_space.shape))
            if term or trunc:
                env.reset()
        profiler.disable()
        names = {'replan','prepare_replan','certify','bounds','at','enclosure','motion','step',
                 'motion_collisions','update','obs','select_guide','observe','reset','predict','state'}
        return [dict(file=key[0].rsplit('/',1)[-1],line=key[1],function=key[2],
                     calls=value[1],exclusive_s=value[2],inclusive_s=value[3])
                for key,value in pstats.Stats(profiler).stats.items()
                if key[2] in names and ('single_pickplace' in key[0] or key[0]=='<string>')]
    finally:
        env.close()
