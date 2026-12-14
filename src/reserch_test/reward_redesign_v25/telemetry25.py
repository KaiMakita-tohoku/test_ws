"""Checkpoint diagnostics. No telemetry participates in policy updates."""
from contextlib import contextmanager
import time
import numpy as np
import torch


def distribution_summary(raw, encoded):
    valid=np.isfinite(raw)
    columns=[]
    for j in range(raw.shape[1]):
        values=raw[valid[:,j],j]
        columns.append(dict(invalid_rate=float(1-valid[:,j].mean()),
            metres_quantiles=np.quantile(values,[0,.1,.5,.9,1]).tolist() if len(values) else None,
            saturated_rate=float((abs(values)>=.5).mean()) if len(values) else None))
    return dict(samples=len(raw),distance_columns=columns,
                encoded_quantiles=np.quantile(encoded,[0,.1,.5,.9,1],axis=0).tolist())


def sensitivity_at(policy, observations):
    policy.zero_grad(set_to_none=True)
    tensor=policy.obs_to_tensor(observations)[0].detach().requires_grad_()
    mean=policy.get_distribution(tensor).distribution.mean[:, :2]
    values=policy.component_values(tensor)
    def stats(y):
        gradients=[]
        for j in range(y.shape[1]):
            grad=torch.autograd.grad(y[:,j].sum(),tensor,retain_graph=True)[0][:,147:]
            gradients.append(grad.detach().abs().mean(0).cpu().tolist())
        return gradients
    return dict(samples=len(tensor),actor=stats(mean),critic=stats(values))


@contextmanager
def instrument(model,env):
    device=model.device
    sync=lambda: torch.cuda.synchronize(device) if device.type=='cuda' else None
    sync()
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    seconds={k:0. for k in ('environment','actor_inference','ppo_update')}
    initial_wall=time.perf_counter()
    norms={}
    handles=[]
    originals=[]
    def install(target,key,name):
        original=getattr(target,key)
        had_instance=key in vars(target)
        def timed(*a,**kw):
            sync()
            start=time.perf_counter()
            try: return original(*a,**kw)
            finally:
                sync()
                seconds[name]+=time.perf_counter()-start
        originals.append((target,key,original,had_instance))
        setattr(target,key,timed)
    install(env,'step_wait','environment')
    install(model.policy,'forward','actor_inference')
    install(model,'train','ppo_update')
    for kind,network,optimizer in (
            ('actor',model.policy.mlp_extractor.policy_net,model.policy.optimizer),
            ('critic',model.policy.mlp_extractor.value_net,model.policy.critic_optimizer)):
        weight=network[0].weight
        norms[kind]=[]
        def log(_opt,_args,_kwargs,weight=weight,kind=kind):
            if weight.grad is not None:
                grad=weight.grad.detach()
                norms[kind].append(torch.stack((grad[:,:147].norm(),grad[:,147:].norm())))
        handles.append(optimizer.register_step_pre_hook(log))
    env.v25_observation_seconds=0.
    env.v25_sample=[]
    elapsed={}
    try:
        yield elapsed
    finally:
        for handle in handles: handle.remove()
        for target,key,original,had_instance in reversed(originals):
            if had_instance: setattr(target,key,original)
            else: delattr(target,key)
        elapsed.update(seconds,wall_seconds=time.perf_counter()-initial_wall,
                       added_observation_seconds=env.v25_observation_seconds,
                       peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None)
        for kind,rows in norms.items():
            elapsed[f'{kind}_input_gradient_mean_after_clip']=torch.stack(rows).mean(0).cpu().tolist() if rows else None
        if env.v25_sample:
            raw,encoded=(np.concatenate(block,axis=0) for block in zip(*env.v25_sample))
            elapsed['observations']=distribution_summary(raw,encoded)
        del env.v25_sample,env.v25_observation_seconds


def approach_advantage(packets):
    """Retrospective trajectory windows, joined only within each recorded episode."""
    data={k:np.concatenate(v,axis=0) for k,v in packets.items()}
    output={}
    for limit in (.3,.15,.1):
        groups={k:[] for k in ('violation_within_0.5s','safe_0.5s','safe_2s','entry_within_2s','grasp_within_2s','censored_before_2s')}
        for t,lane in np.argwhere(data['distance']<=limit):
            # Visit only the two-second lookahead; elapsed may be partial.
            clock=0.
            hit=entry=grasp=False
            end=False
            for j in range(t,min(t+30,len(data['distance']))):
                if j>t and data['episode_starts'][j,lane]: break
                clock+=float(data['elapsed'][j,lane]) if j>t else 0.
                hit=bool(data['safety'][j,lane])
                entry|=bool(data['entry'][j,lane]) and not hit
                grasp|=bool(data['grasp'][j,lane]) and not hit
                end=bool(data['done'][j,lane])
                if end or hit or clock>=2.-1e-7: break
            row=data['advantages'][t,lane]
            for name,keep in zip(groups,(hit and clock<=.5+1e-7,
                    clock>=.5-1e-7 and not (hit and clock<=.5+1e-7),
                    clock>=2.-1e-7 and not hit,entry,grasp,not hit and clock<2.-1e-7)):
                if keep: groups[name].append(row)
        output[str(limit)]={k:dict(n=len(v),head_advantage_mean=np.mean(v,axis=0).tolist() if v else None)
                            for k,v in groups.items()}
    return output


def evaluation_trace(trace,g):
    from risk25 import prediction,static
    obs=np.asarray([r['obs25'] for r in trace],np.float32)
    distances=np.asarray([r['ee_distance_m'] for r in trace])
    t=np.asarray([r['duration_s'] for r in trace])
    speeds=np.asarray([r['base_speed'] for r in trace])
    yaw=np.asarray([r['base_angular_velocity'] for r in trace])
    hit=np.asarray([bool(r['safety_cost']) for r in trace])
    prior=obs[:,16:18].copy()
    prior[:,0]=(prior[:,0]+1)/2
    # Fixed v25 baseline layout, checked against the observation audit.
    scan=obs[:,53:89]*g.range_max
    stat=static(scan,g)
    v=obs[:,:2]*g.limits
    current=[]
    candidate=[]
    for chunk in range(0,len(t),64):
        sl=slice(chunk,chunk+64)
        p=prediction(scan[sl],v[sl],prior[sl]*g.limits,g,horizons=(.5,))[0]['clearance']
        current.extend(p[:,0])
        candidate.extend(p[:,2:].min(-1))
    risk=np.asarray(current)
    for i,row in enumerate(trace):
        row['risk25']=dict(static_parts_m=[float(x) if np.isfinite(x) else None for x in stat[i,:3]],
            predicted_parts_m=[float(x) if np.isfinite(x) else None for x in risk[i]],
            candidate_min_m=[float(x) if np.isfinite(x) else None for x in candidate[i]])
    alert=np.flatnonzero((risk<=.07).any(axis=1))
    response=None
    if len(alert):
        i=alert[0]
        j=min(np.searchsorted(t,t[i]+.5),len(t)-1)
        a=np.asarray(trace[i]['action_vector'][:2])
        b=np.asarray(trace[j]['action_vector'][:2])
        response=dict(start_s=float(t[i]),end_s=float(t[j]),command_before=a.tolist(),command_after=b.tolist(),
            forward_mps_before=float(speeds[i]),forward_mps_after=float(speeds[j]),
            yaw_before=float(yaw[i]),yaw_after=float(yaw[j]),ee_before=float(distances[i]),ee_after=float(distances[j]),
            risk_before=trace[i]['risk25'],risk_after=trace[j]['risk25'])
        if hit.any():
            response['category']='violation'
        elif t[j]-t[i]<.5-1e-7:
            response['category']='censored'
        else:
            slowdown=speeds[j]<speeds[i]-.05 or speeds[j]<.01
            steering=abs(b[1]-a[1])*g.limits[1]>=.1
            response['category']=('departure' if distances[j]-distances[i]>=.05 else
                'slowdown_and_steering' if slowdown and steering else 'slowdown' if slowdown else
                'steering_with_speed_maintained' if steering and abs(speeds[j]-speeds[i])<=.05 else 'other')
    approach={}
    for threshold in (.3,.15,.1):
        near=np.flatnonzero((distances<=threshold)&(np.cumsum(hit)==0))
        if not len(near):
            approach[str(threshold)]=dict(reached=False)
            continue
        i=near[0]
        prev=max(0,np.searchsorted(t,t[i]-.5))
        leaving=np.flatnonzero((np.arange(len(t))>i)&(distances>=threshold+.05)&(np.cumsum(hit)==0))
        j=leaving[0] if len(leaving) else None
        approach[str(threshold)]=dict(reached=True,collision_after=bool(hit[i:].any()),
            safe_departure=j is not None,approach_speed_change=float(speeds[i]-speeds[prev]),
            mean_near_speed=float(speeds[near].mean()),leave_speed=float(speeds[j]) if j is not None else None)
    return dict(approach=approach,risk_response=response)
