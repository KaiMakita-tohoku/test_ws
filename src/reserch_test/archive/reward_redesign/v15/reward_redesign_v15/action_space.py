"""Local workspace action adapter over the certified height manifold."""
import torch

# Yaw radians are represented as the tangential distance at a 0.20 m lever.
YAW_LEVER=.20
DEFAULT_SCALE=(.85,.85,2.8)
DAMPING=.045
COMMAND_HORIZON=1.8


def jacobian(geometry,q,eps=1e-5):
    offset=torch.eye(5,device=q.device,dtype=q.dtype)[:4]*eps
    trial=torch.cat((q[:,None]+offset,q[:,None]-offset),dim=1)
    tool,yaw,_=geometry.fk(trial.flatten(0,1))
    tool=tool.reshape(len(q),8,3)
    yaw=yaw.reshape(len(q),8)
    dyaw=yaw[:,:4]-yaw[:,4:]
    partial_xyz=((tool[:,:4]-tool[:,4:])/(2*eps)).transpose(1,2)
    partial_yaw=torch.atan2(dyaw.sin(),dyaw.cos())/(2*eps)
    full=torch.cat((partial_xyz[:,:2],partial_yaw[:,None]),dim=1)
    independent=(0,1,3)
    dz=partial_xyz[:,2,2]
    well_defined=dz.abs()>1e-6
    safe=torch.where(well_defined,dz,1.)
    dependent=-partial_xyz[:,2,independent]/safe[:,None]
    j=full[:,:,independent]+full[:,:,2:3]*dependent[:,None,:]
    j=torch.where(well_defined[:,None,None],j,0.)
    dependent=torch.where(well_defined[:,None],dependent,0.)
    return j,dependent,well_defined


def command(env,normalized,scale=DEFAULT_SCALE,damping=DAMPING,horizon=COMMAND_HORIZON):
    j,dependent,valid=jacobian(env.geometry,env.q)
    units=j.new_tensor((1.,1.,YAW_LEVER))
    weighted=j*units[None,:,None]
    requested=normalized*j.new_tensor(scale)
    transpose=weighted.transpose(1,2)
    regularizer=torch.eye(3,dtype=j.dtype,device=j.device)*damping**2
    raw=(transpose@torch.linalg.solve(weighted@transpose+regularizer,
                                       (requested*units).unsqueeze(-1))).squeeze(-1)
    elbow=(dependent*raw).sum(-1)
    peak=torch.maximum(raw.abs().amax(-1),elbow.abs())
    limited=raw*(env.c.joint_speed/peak.clamp_min(1e-12)).clamp_max(1.)[:,None]
    target=(env.u+horizon*limited).clamp(env.lower,env.upper)
    planned=(target-env.u)/horizon
    singular=torch.linalg.svdvals(weighted)
    condition=singular[:,0]/singular[:,-1].clamp_min(1e-9)
    return target,dict(requested=requested,raw_joint=raw,limited_joint=limited,
                       planned=planned,predicted=(j@planned.unsqueeze(-1)).squeeze(-1),
                       condition=condition,height_branch_valid=valid,
                       damping=torch.full_like(condition,damping),
                       speed_saturated=peak>env.c.joint_speed,
                       limit_saturated=(limited-planned).abs().amax(-1)>1e-7)
