"""Read-only analysis of v4's fast-switch study archive."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile


def analyze(path):
    with ZipFile(path) as archive:
        prefix,=[name.removesuffix('adaptive_protocol.json') for name in archive.namelist()
                 if name.endswith('/adaptive_protocol.json')]
        def read(name):
            return archive.read(prefix+name).decode()
        def rows(name):
            return [json.loads(line) for line in read(name).splitlines() if line.strip()]
        protocol=json.loads(read('adaptive_protocol.json'))
        decisions=rows('adaptive_decisions.jsonl')
        rollouts=rows('pickup_rollouts.jsonl')
        curve=json.loads(read('learning_curve.json'))
        report=json.loads(read('training_report.json'))
        outcomes=json.loads(read('normal_A_confirmation.json'))['evaluation']
        task=defaultdict(Counter)
        for rollout in rollouts:
            for kind,row in rollout['difficulties'].items():
                task[kind].update({k:row[k] for k in ('transitions','resets','episodes','pickups')})
        episodes=defaultdict(list)
        for row in rows('pickup_episode_outcomes.jsonl'):
            episodes[row['kind']].append(row)
        outcome_stats={}
        for kind,observations in episodes.items():
            successes=[row for row in observations if row['success']]
            outcome_stats[kind]=dict(
                lengths=dict(Counter(row['steps'] for row in observations)),
                success_lengths=dict(Counter(row['steps'] for row in successes)),
                success_duration_median=median(row['duration'] for row in successes) if successes else None,
                completed_success_transitions=sum(row['steps'] for row in successes))
        target_rates=Counter(f"{row['target']}:{row['rate']}" for row in decisions)
        a1=Counter(str(r['independent_evaluation']['A1']['metrics']['normal_pickup_rate']) for r in curve)
        return dict(protocol=protocol,rollouts=len(rollouts),difficulty=task,
                    changes=sum(r['previous_level']!=r['next_level'] for r in decisions),
                    a1_deterministic_rate_frequency=a1,target_rate_frequency=target_rates,episode_outcomes=outcome_stats,
                    wall_seconds=report['wall_seconds'],
                    selection_seconds=sum(c['selection_evaluation_seconds'] for c in curve),
                    best_confirm=outcomes['metrics'],final=curve[-1]['independent_evaluation']['A3']['metrics'],
                    final_rows=curve[-1]['independent_evaluation']['A3']['episodes'],
                    best_rows=outcomes['episodes'],optimizer_replacements=report['optimizer_replacements'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.archive),indent=2))
