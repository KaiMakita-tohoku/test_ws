"""Diagnostic only: probe conditioning and braking certificates on physical poses."""
import numpy as np
import torch

from runner29 import build, save


def bounds():
    _,env,cfg=build('B',1)
    try:
        env.reset()
        from single_pickplace.action_space import jacobian
        from single_pickplace.velocity import velocity_command, TWIST_SCALE
        g=env.geometry
        kin=env.references[0].arm.kin
        positions=[]
        lower,upper=env.lower.numpy(),env.upper.numpy()
        rng=np.random.default_rng(42)
        for u in rng.uniform(lower,upper,(600,3)):
            try:
                positions.append((u,kin.full(u)))
            except ValueError:
                pass
        joint=g.tensor(np.stack([q for _,q in positions]))
        j,_,valid=jacobian(g,joint)
        s=torch.linalg.svdvals(j*g.tensor([1,1,.2])[None,:,None])
        cond=(s[:,0]/s[:,-1].clamp_min(1e-12)).numpy()
        records=[]
        # Low, median and high conditioning, plus most ill-conditioned valid solution.
        for i in sorted(np.unique(np.argsort(cond)[[0,len(cond)//2,-2,-1]]).tolist()):
            u,q=positions[i]
            env.u[:]=g.tensor(u)
            env.q[:]=g.tensor(q)
            env.qd.zero_()
            env._local_limits()
            for native in ((0.,0.,0.),(.27,.27,.9),(-.6,0.,-.8)):
                wanted=g.tensor([native])/g.tensor(TWIST_SCALE)
                target,solved,stats=velocity_command(env,wanted,True)
                records.append(dict(condition=float(cond[i]),jacobian_valid=bool(valid[i]),
                    requested=list(native),solved=bool(solved[0]),active_constraints=stats['active_constraints'][0].tolist(),
                    saturated=bool(stats['speed_saturated'][0]),planned=target[0].tolist(),
                    predicted=stats['predicted'][0].tolist()))
                assert torch.isfinite(target).all() and torch.isfinite(stats['constraint_margin']).all()
                if bool(solved[0]):
                    assert stats['constraint_margin'].min()>-3e-7
        return save('ik_conditioning.json',dict(valid_kinematic_positions=len(positions),samples=records,
             minimum_yaw_wrap_error_rad=float(abs(np.arctan2(np.sin(-2*np.pi+1e-6),np.cos(-2*np.pi+1e-6))-1e-6)),
             sampled_joint_range_rad={'lower':lower.tolist(),'upper':upper.tolist()},
             base_acceleration=cfg.acceleration,base_angular_acceleration=cfg.angular_acceleration,
             joint_acceleration=cfg.joint_acceleration,substep_s=cfg.arm_dt))
    finally:
        env.close()
