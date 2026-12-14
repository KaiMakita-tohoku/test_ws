"""EE action coordinates on top of the unchanged v16-D quadratic program."""
import torch


def cross90(x):
    return torch.stack((-x[...,1],x[...,0]),dim=-1)


def compensation(g,tool,velocity):
    """Velocity of the EE carried rigidly with the base, in root axes."""
    x=torch.stack((torch.cos(tool.new_tensor(g.heading)),torch.sin(tool.new_tensor(g.heading))))
    v,w=velocity.unbind(-1)
    carried=v[...,None]*x+w[...,None]*cross90(tool[...,:2]-g.axle)
    return torch.cat((carried,w[...,None]),dim=-1)


def request(g,mode,ee,u,yaw,vel):
    if mode=='B':
        return u
    planar=g.rotate(u[...,:2],-yaw) if mode=='C' else u[...,:2]
    return torch.cat((planar,u[...,2:]),dim=-1)-compensation(g,ee,vel)


def install(env,mode,scale=(.27,.27,.9),prediction='next'):
    if mode=='A':
        return env
    if mode not in ('B','C','D') or prediction not in ('current','next'):
        raise ValueError('Unknown action adapter')
    if env.c2_backend['name']!='reference':
        raise ValueError('Speed references currently use original Quintic; compare all conditions with reference')
    from single_pickplace.velocity import TWIST_SCALE
    env.velocity_mode='qp'
    decode,info=env._decode_actions,env._build_infos
    g,c=env.geometry,env.c
    def decode_ee(actions):
        before_pose=env.pose.clone()
        duration=(env.episode_limit-env.time).clamp(0,c.dt)
        desired=torch.stack(((actions[:,0]+1)*c.max_speed/2,actions[:,1]*c.max_yaw_rate),dim=-1)
        limits=g.tensor([c.acceleration,c.angular_acceleration])*duration[:,None]
        applied=env.velocity+torch.maximum(torch.minimum(desired-env.velocity,limits),-limits)
        velocity=applied if prediction=='next' else env.velocity
        local,heading,_=g.fk(env.q)
        u=actions[:,2:]*g.tensor(scale)
        relative=request(g,mode,local,u,before_pose[:,2],velocity)
        internal=actions.clone()
        # Argument to velocity_command is a unit conversion, not another
        # normalized Actor action. The QP constrains the compensated demand.
        internal[:,2:]=relative/g.tensor(TWIST_SCALE)
        result=decode(internal)
        env.normalized_command=actions
        world=g.rotate(local[:,:2],before_pose[:,2])+before_pose[:,:2]
        requested_world=u if mode=='C' else torch.cat((g.rotate(u[:,:2],before_pose[:,2]),u[:,2:]),dim=-1)
        env._ee29=(world,heading+before_pose[:,2],before_pose[:,2],u,
                   requested_world,relative,compensation(g,local,velocity),velocity,local,heading)
        return result
    def infos(state,totals):
        original=info(state,totals)
        before,heading,before_yaw,u,world_wanted,rel,comp,vel,start_local,start_heading=env._ee29
        tool,local_heading,_,world,yaw,_=state
        elapsed=(env.time-env.action_elapsed).clamp_min(1e-10)
        measured=torch.cat(((world-before)/elapsed[:,None],
                             torch.atan2((yaw-heading).sin(),(yaw-heading).cos())[:,None]/elapsed[:,None]),dim=-1)
        turn=local_heading-start_heading
        relative_actual=torch.cat(((tool[:,:2]-start_local[:,:2])/elapsed[:,None],
                     torch.atan2(turn.sin(),turn.cos())[:,None]/elapsed[:,None]),dim=-1)
        error=relative_actual-u if mode=='B' else measured-world_wanted
        expanded=torch.cat((u,world_wanted,rel,comp,vel,measured,error),dim=-1).detach().cpu().numpy()
        for i,data in enumerate(original[-1]):
            v=expanded[i]
            data['ee29']=dict(mode=mode,command=v[:3].tolist(),world_command=v[3:6].tolist(),
                relative_command=v[6:9].tolist(),base_compensation=v[9:12].tolist(),estimated_base_velocity=v[12:14].tolist(),
                actual_world=v[14:17].tolist(),error=v[17:20].tolist())
        return original
    env._decode_actions,env._build_infos=decode_ee,infos
    return env
