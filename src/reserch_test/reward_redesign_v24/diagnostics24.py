"""Read-only v23 audit and staged CPU exploration."""
from collections import Counter
import numpy as np
import torch
from runner24 import *
from evaluation24 import evaluate_policy

ROOT=HERE/'runs'
FIXTURES=V23/'runs/gpu/V23-D'

def audit(replay=False):
    out={}
    for step in (0,32768,49152,65536):
        raw=read(FIXTURES/f'evaluation_{step}.json')
        rows=raw['deterministic']
        record=dict(episodes=len(rows),ee=float(np.mean([r['ee_min'] for r in rows])),
             near30=sum(r['ee_min']<=.3 for r in rows),stop=float(np.mean([r['stop_fraction'] for r in rows])),
             unsafe=sum(r['unsafe'] for r in rows),grasp=sum(r['valid_moving_grasp'] for r in rows),
             success=sum(r['success'] for r in rows),velocity=float(np.mean([r['mean_base_speed'] for r in rows])),
             reasons=dict(Counter(r['reason'] for r in rows)),
             parts=dict(Counter(str(p) for r in rows for p in r['collision_parts'])))
        archive=FIXTURES/'rollouts'/f'{step or 4096:09}.npz'
        with np.load(archive) as data:
            a,m,s=data['actions'],data['actor_mean'],data['actor_std']
            clipped=data['clipped_actions']
            record['sampled_training']=dict(n=len(a)*a.shape[1],mean=m.mean(axis=(0,1)).tolist(),
                std=s.mean(axis=(0,1)).tolist(),latent_stop=float((a[...,0]<=-1).mean()),
                command_stop=float((clipped[...,0]==-1).mean()),
                actual_stop=float((abs(data['speed'])<.01).mean()),
                still=float(((abs(data['speed'])<.01)&(abs(data['yaw_rate'])<.01)).mean()),
                noise_autocorr=autocorrelation(a-m,data['episode_starts'],1),
                checkpoint_relation='rollout collected before update to this checkpoint' if step else 'first rollout')
        if replay:
            model=StablePPO.load(FIXTURES/f'checkpoint_{step}.zip',device='cpu')
            diagnostic=evaluate_policy(model,CONDITIONS['V24-A'],SEEDS,False,details=True)
            from evaluation24 import safe_windows
            detail={}
            for row in diagnostic:
                trace=row.pop('trace')
                if step==49152 and row['unsafe']:
                    keys=('duration_s','base_pose','base_speed','base_angular_velocity','lidar_clearance_m',
                           'latent','action_vector','ee_xyz','object_sensor_xy','reference_diagnostics',
                           'collision_parts','reason','pre_step_base_pose','joint_velocity_rad_s','observation24')
                    detail[row['seed']]=[{k:r.get(k) for k in keys} for r in trace[-8:]]
            record['replay']=diagnostic
            if step in (49152,65536):
                key='w49' if step==49152 else 'w65'
                sample=evaluate_policy(model,CONDITIONS['V24-A'],SEEDS,True,horizon=45.)
                write(ROOT/f'physical_{key}.json',sample)
                record['stochastic_replay_summary']=summarize(sample)
            if detail: write(ROOT/'v23_intermediate_windows.json',detail)
            if step==49152:
                # Keep the representative trace already stored by v23 separately.
                path=FIXTURES/'evaluation_traces/49152/closest.json'
                if path.exists(): write(ROOT/'v23_intermediate_trace.json',read(path))
        out[str(step)]=record
    write(ROOT/'v23_audit.json',out)
    return out

def distribution():
    model=StablePPO.load(FIXTURES/'checkpoint_0.zip',device='cpu')
    with np.load(FIXTURES/'rollouts/000004096.npz') as data:
        obs=data['observations'][::8,::4].reshape(-1,147)
    with torch.no_grad():
        dist=model.policy.get_distribution(torch.as_tensor(obs)).distribution
        mu,sigma=dist.mean.numpy(),dist.stddev.numpy()
    z=np.random.default_rng(42).normal(mu[:,None,:],sigma[:,None,:],(len(obs),256,5)).reshape(-1,5)
    clipped=z.clip(-1,1)
    from scipy.optimize import least_squares
    target=np.quantile(clipped,[.10,.50,.90],axis=0)
    def residual(x):
        action=np.tanh(z*np.exp(x))
        return np.r_[action.mean(0)-clipped.mean(0),action.std(0)-clipped.std(0),
                     (np.quantile(action,[.10,.50,.90],axis=0)-target).ravel()]
    factors=np.exp(least_squares(residual,np.zeros(5),diff_step=.01).x)
    # Matched comparison is diagnostic only. It scales the entire latent value,
    # so it does not silently change the learnable log_std of C/D.
    def stats(x):
        return dict(mean=x.mean(0).tolist(),std=x.std(0).tolist(),quantile=np.quantile(x,[.01,.1,.5,.9,.99],axis=0).tolist(),
                    zero_command=float((x[:,0]==-1).mean()),tail=float((abs(x)>=.99).mean()))
    rng=np.random.default_rng(43)
    beta_parameters=np.full(5,2.)
    beta=2*rng.beta(beta_parameters,beta_parameters,size=z.shape)-1
    out=dict(samples=len(z),states=len(obs),scale=factors.tolist(),clip=stats(clipped),tanh=stats(np.tanh(z)),
        matched=stats(np.tanh(z*factors)),beta_symmetric_iid=stats(beta))
    write(ROOT/'fixed_distribution.json',out)
    np.savez_compressed(ROOT/'fixed_distribution.npz',latent=z,clip=clipped,tanh=np.tanh(z),matched=np.tanh(z*factors))
    return out

def explore():
    _,cfg,r,s,_=load()
    env=env_for('V22-D',cfg,r,s,1,'cpu',True,SPEC)
    try:
        model=model_for(env,CONDITIONS['V24-A'])
    finally: env.close()
    out={}
    for horizon,periods,seeds in [(5.,(4,8,16,32),list(range(31100,31120))),
                                  (45.,(4,8,16),list(range(31200,31220)))]:
        out[str(horizon)]={}
        for bounded in (False,True):
            for period in periods:
                key=f'{period}-'+('tanh' if bounded else 'clip')
                out[str(horizon)][key]=evaluate_policy(model,dict(period=period,bounded=bounded),seeds,True,cfg,r,s,horizon=horizon)
                print(horizon,key,summarize(out[str(horizon)][key]),flush=True)
                write(ROOT/'exploration.json',out)
    return out

def summarize(rows):
    return dict(n=len(rows),mean_ee=float(np.mean([r['ee_min'] for r in rows])),unsafe=sum(r['unsafe'] for r in rows),
       stop=float(np.mean([r['stop_fraction'] for r in rows])),speed=float(np.mean([r['mean_base_speed'] for r in rows])),
       reach=sum(r['safe_windows']['0.3']['reached_before_violation'] for r in rows),
       safe_05=sum(r['safe_windows']['0.3'].get('windows',{}).get('0.5')=='safe' for r in rows),
       safe_2=sum(r['safe_windows']['0.3'].get('windows',{}).get('2.0')=='safe' for r in rows),
       grasp=sum(r['valid_moving_grasp'] for r in rows),entry=sum(r['entry'] for r in rows),
       zero=float(np.mean([r['zero_command'] for r in rows])),fallback=float(np.mean([r['fallback'] for r in rows])))

if __name__=='__main__':
    torch.set_num_threads(1)
    audit(True)
    distribution()
    explore()
