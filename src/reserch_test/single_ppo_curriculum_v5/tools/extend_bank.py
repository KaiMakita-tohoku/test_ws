"""Densify native replay snapshots or collect from saved policies."""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from bootstrap import activate


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,action='append',default=[])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--trials',type=int,default=0)
    parser.add_argument('--seed-start',type=int,default=620000)
    parser.add_argument('--modes',nargs='+',choices=('deterministic','stochastic','neighbor','narrow'),default=['deterministic','stochastic','neighbor','narrow'])
    args=parser.parse_args()
    if args.trials<0 or (args.trials and not args.checkpoint):
        parser.error('Extra trials require checkpoints and a nonnegative count')
    args.output.mkdir(parents=True,exist_ok=False)
    activate()
    from single_pickplace.pickup_curriculum import generate, install_state, make_env, validate_bank
    from single_pickplace.v5 import step_bin,load_checkpoint
    from single_pickplace.env import DEFAULT_PHASES
    from single_pickplace.rl.planar_grasp.config import TwistConfig
    from single_pickplace.state import snapshot,dump
    phase=DEFAULT_PHASES[0]
    config_data=json.loads(args.protocol.read_text())
    config=TwistConfig(**config_data.get('config',config_data.get('base_config')))
    original=json.loads(args.base.read_text())
    bank={'train':{},'eval':{},'provenance':[]}
    records=[]
    anchors=[]
    def add(split,states,actions,origin,group,metadata):
        enriched=[]
        for state in states:
            remaining=len(actions)-state['action_offset']
            if remaining<1:
                continue
            state=dict(state,replay_actions=actions[state['action_offset']:],steps_to_capture=remaining,
                       group=group)
            bx,by,yaw=state['drive']['base_pose']
            ex,ey=state['object_xy']
            state['base_target_bearing_rad']=float(np.arctan2(np.sin(np.arctan2(ey-by,ex-bx)-yaw),
                                                            np.cos(np.arctan2(ey-by,ex-bx)-yaw)))
            enriched.append(state)
        for state in enriched:
            bank[split].setdefault(step_bin(state['steps_to_capture']),[]).append(state)
        bank['provenance'].append(dict(id=origin,group=group,split=split,**metadata))
    for split in ('train','eval'):
        earliest={}
        for rows in original[split].values():
            for row in rows:
                origin=row['origin']
                if origin not in earliest or row['action_offset']<earliest[origin]['action_offset']:
                    earliest[origin]=row
        for origin,row in earliest.items():
            group=f'origin_seed_{row["seed"]}'
            anchors.append((split,group,row))
            env=make_env(config,args.device,phase,row['seed'],collect=False)
            try:
                install_state(env,0,row,checked=True)
                states=[]
                actions=row['replay_actions']
                for offset,action in enumerate(actions):
                    env.sync_to_reference([0])
                    ref=env.references[0]
                    grip=ref.gripper
                    if not grip.normal_entry and not grip.penetration and not grip.entry_state['entry_count']:
                        state=snapshot(ref,origin,row['seed'],unheld=True)
                        state.update(action_offset=offset,distance=float(env.state()[-1][0].norm()),
                                     observation=env.observation()[0].cpu().tolist())
                        states.append(state)
                    _,_,done,infos=env.step(np.array([action]))
                    if done[0]:
                        break
                if not done[0] or infos[0]['reason']!='pickup_complete' or offset+1!=len(actions):
                    raise ValueError(f'Failed source replay: {origin}')
                add(split,states,actions,origin,group,dict(seed=row['seed'],mode='existing_replay'))
            finally:
                env.close()
    models=[load_checkpoint(path,args.device) for path in args.checkpoint]
    from dataclasses import asdict
    def physics(c):
        values=asdict(c)
        for key in ('seed','learning_rate','n_epochs'):
            values.pop(key,None)
        return values
    if any(physics(c)!=physics(config) for _,c in models):
        raise ValueError('Checkpoint environment differs from collection config')
    base_seeds={a[2]['seed'] for a in anchors}
    for offset in range(args.trials):
        seed=args.seed_start+offset
        if seed in base_seeds:
            raise ValueError('New seed overlaps an original trajectory')
        mode=args.modes[offset%len(args.modes)]
        model_index=(offset//len(args.modes))%len(models)
        model,model_config=models[model_index]
        candidate=config
        if mode in ('neighbor','narrow'):
            split,group,row=anchors[(offset//len(args.modes))%len(anchors)]
            jitter=np.asarray(config.start_jitter)*(.2 if mode=='neighbor' else .08)
            candidate=replace(config,start=tuple(row['drive']['base_pose']),start_jitter=tuple(jitter))
        else:
            group=f'origin_seed_{seed}'
            split='eval' if int(hashlib.sha256(group.encode()).hexdigest(),16)%4==0 else 'train'
        policy_seed=seed+1000000
        torch.manual_seed(policy_seed)
        origin=f'{mode}/{model_index}/{seed}'
        meta=dict(seed=seed,mode=mode,checkpoint=str(args.checkpoint[model_index]),
                  checkpoint_sha256=hashlib.sha256(args.checkpoint[model_index].read_bytes()).hexdigest(),
                  policy_seed=policy_seed,initial_pose_center=candidate.start,initial_pose_jitter=candidate.start_jitter)
        try:
            traces=generate(candidate,phase,[(model,seed,origin)],args.device,deterministic=mode!='stochastic')
        except ValueError as error:
            if 'cannot generate noncolliding' not in str(error):
                raise
            traces=[]
            meta['reset_error']=str(error)
        records.append(dict(group=group,split=split,success=bool(traces),**meta))
        if traces:
            trace=traces[0]
            add(split,trace['states'],trace['actions'],origin,group,meta)
        dump(args.output/'collection.json',records)
    groups={s:{row['group'] for rows in bank[s].values() for row in rows} for s in ('train','eval')}
    if groups['train']&groups['eval']:
        raise ValueError('Generator group leakage')
    report=validate_bank(config,phase,bank,args.device)
    counts={s:dict(Counter(q['split'] for q in bank['provenance']))[s] for s in ('train','eval')}
    summary=dict(trajectories=counts,snapshots={s:{k:len(v) for k,v in bank[s].items()} for s in ('train','eval')},
                 distinct_new_seeds=len(records),new_successes=sum(row['success'] for row in records),
                 target_met=counts['train']>=30 and counts['eval']>=10)
    dump(args.output/'bank_validation.json',report)
    dump(args.output/'summary.json',summary)
    dump(args.output/'fine_bank.json',bank)
    print(summary,flush=True)


if __name__=='__main__':
    main()
