from hashlib import sha256
from runner27 import *
from colored27 import History


def audit():
    prior=HERE.parent/'reward_redesign_v24'/'runs'
    summary=json.loads((prior/'exploration_summary.json').read_text())
    selected=json.loads((prior/'selected_parameters.json').read_text())
    return save('gsde_audit.json',dict(
        v24_raw_source='reward_redesign_v24/runs/exploration_summary.json',
        v24_clip={h:{k:v for k,v in d.items() if k.endswith('clip')} for h,d in summary.items()},
        v24_selection=selected, dt=.1,reference_resampling_steps=4,
        sampling='Independent weight matrices per lane, held for four control steps. Noise = latent features × sampled matrix.',
        covariance='Within a block, per-action covariance for fixed features h_i,h_j is sum_k h_i[k]*h_j[k]*std[k,action]^2.',
        resets='SB3 resamples at rollout start and also at step zero, and every four steps. Episode resets do not independently resample a gSDE matrix.',
        cross_action='Independent sampled columns for fixed observations; trajectories can create cross-action correlations.',
        physical='Raw action stored in PPO; clip [-1,1], forward map [0,v_max], yaw symmetric, arm goal angles with original C2 certification.',
        gaussian_likelihood='E0 preserves SB3 marginal likelihood. E1-E3 explicitly model conditional action likelihood given recorded history.'))


def history_regression():
    rng=np.random.default_rng(27)
    max_error=0.
    for key in ('E1-0.5','E2-0.5','E3'):
        profile=PROFILES[key]
        history=History(3,profile)
        rho,w=profile.parameters(.1)
        raw=rng.normal(size=(9,3,5))
        for t in range(len(raw)):
            m,var,_=history.prediction()
            for axis in range(5):
                if t:
                    lag=abs(np.arange(t)[:,None]-np.arange(t))
                    cov=(rho[axis]**lag[...,None])@(w*w)
                    cross=(rho[axis]**(t-np.arange(t))[:,None])@(w*w)
                    weights=np.linalg.solve(cov,cross)
                    expected=raw[:t,:,axis].T@weights
                    maximum=max(float(abs(expected-m[:,axis]).max()),float(abs(1-cross@weights-var[:,axis]).max()))
                    max_error=max(max_error,maximum)
            history.observe(raw[t])
        copy=History(3,profile)
        copy.restore(history.snapshot())
        history.observe(raw[0]); copy.observe(raw[0])
        np.testing.assert_array_equal(history.mean,copy.mean)
        np.testing.assert_array_equal(history.cov,copy.cov)
        saved=history.mean.copy()
        history.reset([1])
        np.testing.assert_array_equal(history.mean[[0,2]],saved[[0,2]])
        np.testing.assert_array_equal(history.mean[1],0.)
        np.testing.assert_allclose(history.prediction()[1][1],1.)
        assert np.isfinite(history.cov).all()
    assert max_error<1e-10
    return save('history_regression.json',dict(kalman_vs_direct_gaussian_max_abs=max_error,
        independent_reset=True,same_obs_and_state_replay=True,nan_inf=False))


def fixed_distribution(steps=800,repeats=48):
    # Four freshly reset observations are frozen during the test.
    # No checkpoints are read; all distributions share fresh actor weights.
    model,env,cfg=build(PROFILES['E0'],4,'reference')
    try:
        obs=env.reset()
        g=v25.geometry(env)
        with torch.no_grad():
            t=model.policy.obs_to_tensor(obs)[0]
            latent=model.policy.mlp_extractor.forward_actor(model.policy.extract_features(t)).numpy()
            ref=model.policy.get_distribution(t).distribution
            std=model.policy.action_dist.get_std(model.policy.log_std).numpy()
            mu=ref.mean.numpy()
            sigma=ref.stddev.numpy()
        obs_id=np.arange(repeats)%len(obs)
        latent=latent[obs_id]
        base=mu[obs_id]
        sigma=sigma[obs_id]
        history={k:History(repeats,p,cfg.dt) for k,p in PROFILES.items() if k!='E0'}
        buffers={k:[] for k in PROFILES}
        conditional_std={k:[] for k in history}
        rng=np.random.default_rng(27001)
        weights=None
        for step in range(steps):
            draw=rng.standard_normal((repeats,std.shape[0],5))*std
            white=np.einsum('ni,nij->nj',latent,draw)
            if step%4==0:
                weights=white
            buffers['E0'].append(weights.copy())
            for key,h in history.items():
                m,var,_=h.prediction()
                x=m+np.sqrt(var)*white/sigma
                buffers[key].append(sigma*x)
                conditional_std[key].append(sigma*np.sqrt(var))
                h.observe(x)
        output={}
        latent_normalized={}
        for key,rows in buffers.items():
            residual=np.array(rows)
            norm=residual/sigma
            raw=residual+base
            clip=raw.clip(-1,1)
            physical=clip.copy()
            physical[...,0]=(physical[...,0]+1)*g.limits[0]/2
            physical[...,1]*=g.limits[1]
            physical[...,2:]=env.lower.cpu().numpy()+(clip[...,2:]+1)*(env.upper-env.lower).cpu().numpy()/2
            series=norm-norm.mean(axis=0)
            acf={}
            for lag in (1,2,4,8,16,32):
                actual=(series[:-lag]*series[lag:]).mean((0,1))/series.var((0,1))
                if key=='E0':
                    expected=np.full(5,max(0.,1-lag/4))
                else:
                    rho,w=PROFILES[key].parameters(cfg.dt)
                    expected=(rho**lag)@(w*w)
                acf[str(lag)]=dict(empirical=actual.tolist(),theoretical=expected.tolist())
            output[key]=dict(n=steps*repeats,standardized_variance=norm.var((0,1)).tolist(),
                latent_mean=raw.mean((0,1)).tolist(),latent_std=raw.std((0,1)).tolist(),
                conditional_std=(np.asarray(conditional_std[key]).mean((0,1)).tolist() if key!='E0' else None),
                marginal_sde_std=sigma.mean(0).tolist(),
                clipping_rate=(abs(raw)>=1).mean((0,1)).tolist(),
                physical_cmd_mean=physical.mean((0,1)).tolist(),physical_cmd_std=physical.std((0,1)).tolist(),
                zero_forward=float((clip[...,0]==-1).mean()),
                action_correlation=np.corrcoef(norm.reshape(-1,5).T).tolist(),acf=acf)
            latent_normalized[key]=norm.astype(np.float32)
        np.savez_compressed(OUT/'fixed_residuals.npz',**latent_normalized)
        return save('fixed_distribution.json',dict(observations=obs.tolist(),draws_per_lane=steps,lanes=repeats,
                      common_randomness='Same per-step Gaussian feature projection for all kernels; gSDE keeps every fourth draw.',
                      profile_results=output))
    finally:
        env.close()


def baseline_regression():
    _,cfg,r,s,_=v25.load()
    from runner26 import Settings, environment
    model,env,_=build(PROFILES['E0'],2,'reference')
    other,expected=v25.setup('V25-A',cfg,r,s,2,'cpu',42,64)
    try:
        env.seed(42);expected.seed(42)
        obs=env.reset()
        np.testing.assert_array_equal(obs,expected.reset())
        torch.manual_seed(88)
        model.policy.reset_noise(2)
        with torch.no_grad():
            raw,value,lp=model.policy(torch.as_tensor(obs))
        torch.manual_seed(88)
        other.policy.reset_noise(2)
        with torch.no_grad():
            raw2,v2,l2=other.policy(torch.as_tensor(obs))
        for a,b in zip((raw,value,lp),(raw2,v2,l2)):
            torch.testing.assert_close(a,b,atol=0,rtol=0)
        a=[[-1,0,0,0,0],[0.,.1,0,0,0]]
        x=env.step(np.asarray(a))
        y=expected.step(np.asarray(a))
        for a,b in zip(x[:3],y[:3]):
            np.testing.assert_array_equal(a,b)
        assert x[3][0]['base_speed']==0.
        return save('baseline_regression.json',dict(gSDE_same_draw=True,observation_reward_done_exact=True,
                     physical_stop_minus_one=True))
    finally:
        env.close()
        expected.close()


def legacy():
    v25.load()
    from notebook_workflow import regression
    return save('legacy_regression.json',dict(tests=regression(OUT)))


def conditional_regression():
    key='E2-0.5'
    model, env, cfg=build(PROFILES[key],2,'reference')
    try:
        obs=torch.as_tensor(env.reset())
        p=model.policy
        with torch.no_grad():
            ref_mean,ref_std=p.anchor(obs)
            marginal=p.get_distribution(obs).distribution
            torch.testing.assert_close(ref_mean,marginal.mean,atol=0,rtol=0)
            torch.testing.assert_close(ref_std,marginal.stddev,atol=0,rtol=0)
            raw,_,log=p(obs)
            ctx=p.latest_context
            _,reconstructed,entropy=p.evaluate_actions(torch.cat((obs,ctx),dim=-1),raw)
            scale=marginal.stddev*ctx[:,5:]
            mu=marginal.mean+ctx[:,:5]
            expected=(-.5*((raw-mu)/scale).square()-scale.log()-.5*np.log(2*np.pi)).sum(-1)
            torch.testing.assert_close(log,reconstructed,atol=0,rtol=0)
            torch.testing.assert_close(log,expected,atol=2e-6,rtol=0)
            before=p.history.snapshot()
            mean=p(obs,deterministic=True)[0]
            torch.testing.assert_close(mean,marginal.mean,atol=0,rtol=0)
            np.testing.assert_array_equal(before['mean'],p.history.mean)
            env.time[0]=env.episode_limit[0]-.001
            output=env.step(np.array([[-1,0,0,0,0],[-1,0,0,0,0]],np.float32))
            assert output[2].tolist()==[True,False]
            np.testing.assert_array_equal(p.history.mean[1],before['mean'][1])
            np.testing.assert_array_equal(p.history.mean[0],0)
        return save('conditional_regression.json',dict(log_prob_formula_max_abs=float(abs(log-expected).max()),
          update_ratio_exactly_one=True,initialized_marginal_exact=True,only_finished_lane_reset=True,
          deterministic_no_state_mutation=True,finite_entropy=bool(torch.isfinite(entropy).all())))
    finally:
        env.close()


def sampling_regression():
    results=json.loads((OUT/'fixed_distribution.json').read_text())['profile_results']
    maximum_variance=max(abs(x-1.) for v in results.values() for x in v['standardized_variance'])
    maximum_lag=max(abs(a-b) for v in results.values() for lag in v['acf'].values()
                    for a,b in zip(lag['empirical'],lag['theoretical']))
    # 48 independent correlated traces of 800 observations each. Fixed
    # engineering tolerances flag drift and bound sampling error in this run.
    assert maximum_variance<.12 and maximum_lag<.12
    return save('sampling_regression.json',dict(max_abs_variance_error=maximum_variance,
                        max_abs_acf_error=maximum_lag,empirical_atol=.12))


def saved_baseline_ratio():
    root=OUT/'cpu'/'E0'
    v25.load()
    policy=StablePPO.load(root/'checkpoint_0.zip',device='cpu').policy
    with np.load(root/'rollout_4096.npz') as f,torch.no_grad():
        obs=torch.as_tensor(f['observations'].reshape(-1,147))
        actions=torch.as_tensor(f['actions'].reshape(-1,5))
        lp=policy.evaluate_actions(obs,actions)[1].numpy()
        difference=lp-f['log_probs'].reshape(-1)
    if abs(difference).max()>.0005:
        raise AssertionError(float(abs(difference).max()))
    return save('baseline_rollout_ratio.json',dict(log_prob_max_abs=float(abs(difference).max()),
                    ratio_max_abs=float(abs(np.exp(difference)-1).max())))
