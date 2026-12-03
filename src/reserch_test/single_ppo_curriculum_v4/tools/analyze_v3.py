import argparse
from collections import defaultdict
from pathlib import Path
import json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('v3_run',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result={}
    for condition in ('control','curriculum'):
        root=args.v3_run/condition
        rollouts=[json.loads(line) for line in (root/'pickup_rollouts.jsonl').read_text().splitlines()]
        updates=[json.loads(line) for line in (root/'stability_updates.jsonl').read_text().splitlines()]
        mixture=[json.loads(line) for line in (root/'rollout_mixture.jsonl').read_text().splitlines()]
        totals=defaultdict(lambda:defaultdict(lambda:defaultdict(int)))
        for row in rollouts:
            for kind,stats in row['difficulties'].items():
                for key in ('resets','transitions','episodes','pickups'):
                    totals[row['phase']][kind][key]+=stats[key]
        result[condition]=dict(rollouts=rollouts,updates=updates,mixture=mixture,phase_totals=totals,
            evaluation=json.loads((root/'learning_curve.json').read_text()))
        assert sum(s['transitions'] for phase in totals.values() for s in phase.values())==397312
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
