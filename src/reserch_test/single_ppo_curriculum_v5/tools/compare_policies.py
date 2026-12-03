"""Repeat stochastic and deterministic evaluations from identical resets."""
import argparse
import json
from pathlib import Path
from bootstrap import activate


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--bank',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--repeats',type=int,default=4)
    parser.add_argument('--kinds',nargs='+',default=['A1'])
    parser.add_argument('--normal-seeds',type=int,nargs='*',default=[20000,20001])
    args=parser.parse_args()
    if args.repeats<1 or args.output.exists():
        parser.error('Positive repeat count and a new output path required')
    activate()
    from single_pickplace.env import DEFAULT_PHASES
    from single_pickplace.v5 import compare_policy,load_checkpoint,policy_summary
    from single_pickplace.state import dump
    model,config=load_checkpoint(args.checkpoint,args.device)
    bank=json.loads(args.bank.read_text())
    rows=compare_policy(model,config,DEFAULT_PHASES[0],bank,args.device,
        repeats=args.repeats,kinds=args.kinds,normal_seeds=args.normal_seeds)
    dump(args.output,dict(checkpoint=str(args.checkpoint),summary=policy_summary(rows),records=rows))


if __name__=='__main__':
    main()
