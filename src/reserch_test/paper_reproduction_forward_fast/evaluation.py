@torch.no_grad()
def evaluate_deterministic_batch(ctx,policy,episodes):
    """Use the original seed-to-initial-state mapping, with parallel rollouts."""
    device=ctx['DEVICE']
    make=ctx['make_batch']
    mode=ctx['TASK_MODE']
    single=make(1,device,mode,ctx['SEED'])
    env=make(episodes,device,mode,ctx['SEED'])
    initial=[]
    for seed in range(31000,31000+episodes):
        single.reset(seed=seed)
        initial.append(capture(single))
    restore(env,{group:{key:torch.cat([state[group][key] for state in initial])
                        for key in values} for group,values in initial[0].items()})
    policy.set_training_mode(False)
    obs=env.observe()
    done=torch.zeros(episodes,device=device,dtype=torch.bool)
    minimum=env.drive.time.new_full((episodes,),float('inf'))
    negatives=torch.zeros_like(env.reason)
    history=[]
    final={}
    # Later states in a completed lane do not contribute any statistics.
    for _ in range(math.ceil(env.c.duration/env.c.dt)+1):
        active=~done
        action,_,_=policy(obs,deterministic=True)
        obs,_,term,trunc,_,info=env.step(action)
        history.append(info['velocity'].clone())
        minimum=torch.where(active,torch.minimum(minimum,info['min_speed']),minimum)
        negatives+=torch.where(active,info['negative_speed_substeps'],0)
        for key,value in info.items():
            if key in ('arm_counts','arm_errors'):
                continue
            mask=active.reshape(episodes,*([1]*(value.ndim-1)))
            final[key]=torch.where(mask,value,final.get(key,torch.zeros_like(value)))
        done|=term|trunc
    if not bool(done.all()):
        raise RuntimeError('Evaluation did not terminate within the configured time limit')
    columns={k:v.cpu().tolist() for k,v in final.items()}
    speeds=torch.stack(history,dim=1).cpu().tolist()
    minimum=minimum.cpu().tolist()
    negatives=negatives.cpu().tolist()
    records=[]
    for i in range(episodes):
        row={k:v[i] for k,v in columns.items()}
        series=speeds[i][:row['episode_steps']]
        grasp_index=round(row['pick_time']/env.c.dt)-1
        reduction=(row['pick_speed']-series[grasp_index+1][0]
                   if row['grasped'] and 0<=grasp_index<len(series)-1 else None)
        row.update(seed=31000+i,deterministic=True,velocity_history=series,
                   minimum_speed_m_s=minimum[i],negative_speed_substeps=negatives[i],
                   grasp_to_next_control_speed_reduction_m_s=reduction,
                   outcome=env.REASONS[row['reason']],retreat_success=row['reason']==5,
                   grasp_motion=('moving' if abs(row['pick_speed'])>=.05 else 'stopped')
                   if row['grasped'] else None)
        records.append(row)
    return records
