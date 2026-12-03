"""Collect independently seeded normal-A successes without modifying checkpoints."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

from generate_bank import activate


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed-start',type=int,default=300000)
    parser.add_argument('--seeds',type=int,default=100)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    if args.seeds<1:
        parser.error('Positive seed count required')
    activate()
    from single_pickplace.adaptive import load_checkpoint
    from single_pickplace.env import DEFAULT_PHASES
    from single_pickplace.pickup_curriculum import generate,validate_bank
    from single_pickplace.state import dump

    args.output.mkdir(parents=True,exist_ok=False)
    models=[load_checkpoint(path,args.device) for path in args.checkpoint]
    config=models[0][1]
    from dataclasses import asdict
    def physical_config(config):
        values=asdict(config)
        for key in ('seed','learning_rate','n_epochs'):
            values.pop(key,None)
        return values
    if any(physical_config(c)!=physical_config(config) for _,c in models):
        raise ValueError('Checkpoint environments differ')
    found=[]
    trials=[]
    for seed in range(args.seed_start,args.seed_start+args.seeds):
        split='eval' if int(hashlib.sha256(str(seed).encode()).hexdigest(),16)%4==0 else 'train'
        for index,(model,_) in enumerate(models):
            identifier=f'model{index}/seed{seed}'
            rows=generate(config,DEFAULT_PHASES[0],[(model,seed,identifier)],args.device)
            trials.append(dict(seed=seed,model=str(args.checkpoint[index]),success=bool(rows),split=split))
            if rows:
                found.append((split,rows[0]))
                break
        dump(args.output/'collection.json',dict(attempts=trials,distinct_seeds=len({x['seed'] for x in trials}),
            trajectory_counts=dict(Counter(split for split,_ in found))))
    bank={s:{k:[] for k in ('A0','A1','A2')} for s in ('train','eval')}
    bank['provenance']=[]
    for split,trajectory in found:
        states=sorted(trajectory['states'],key=lambda x:x['action_offset'],reverse=True)
        bands=[states[:2],states[2:len(states)//2],states[max(2,len(states)//2):]]
        if any(not band for band in bands):
            continue
        for kind,band in zip(('A0','A1','A2'),bands):
            for index in sorted({0,len(band)//2,len(band)-1}):
                state=band[index]
                offset=state['action_offset']
                bank[split][kind].append(dict(state,replay_actions=trajectory['actions'][offset:],
                    steps_to_capture=len(trajectory['actions'])-offset,
                    seconds_to_capture=trajectory['capture_time']-state['drive']['time'],
                    sublevel=index/max(1,len(band)-1)))
        bank['provenance'].append(dict(id=trajectory['id'],seed=trajectory['seed'],split=split))
    if any(not group for split in ('train','eval') for group in bank[split].values()):
        raise ValueError('No usable trajectories in one split; collection report saved')
    report=validate_bank(config,DEFAULT_PHASES[0],bank,args.device)
    dump(args.output/'bank_validation.json',report)
    dump(args.output/'pickup_bank.json',bank)


if __name__=='__main__':
    main()
