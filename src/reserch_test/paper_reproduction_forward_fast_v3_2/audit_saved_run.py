"""Recompute the reported counts from the preserved training and evaluation files."""
import collections
import json
import math
import statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUN=HERE.parent/'paper_reproduction_inequality_runs'/'C_IR_AUTO_FORWARD_THROUGHPUT_20261216_213922_596982'


def audit():
    rows=[json.loads(line) for line in (RUN/'learning.jsonl').read_text().splitlines()]
    evals={}
    for name in ('det','sample'):
        data=json.loads((RUN/f'evaluation_{name}.json').read_text())
        episodes=data['episodes']
        grasps=[e for e in episodes if e['grasped']]
        evals[name]=dict(episodes=len(episodes),grasps=len(grasps),
                         retreat=sum(e['reason']==5 for e in episodes),
                         pick_speed_mean=statistics.mean(e['pick_speed'] for e in grasps),
                         post_grasp_collisions=sum(e['reason']==1 for e in grasps),
                         reasons=collections.Counter(e['outcome'] for e in episodes))
    seconds=math.fsum(row['seconds'] for row in rows)
    return dict(transitions=rows[-1]['steps'],rollouts=len(rows),optimizer_updates=rows[-1]['optimizer_updates'],
                learning_seconds=seconds,transitions_per_second=rows[-1]['steps']/seconds,
                inconsistent_training_counters=dict(completed=sum(row['completed_episodes'] for row in rows),
                by_reason=sum(sum(row['episode_counts']) for row in rows),
                reason_success=sum(row['episode_counts'][5] for row in rows),
                grasp_events=sum(row['diagnostics']['normal_grasp_starts'] for row in rows),
                grasp_histogram=sum(sum(row['diagnostics']['normal_grasp_abs_speed_histogram']) for row in rows)),
                intermediate_retreat_successes=[json.loads(p.read_text())['success_count']
                    for p in sorted(RUN.glob('evaluation_[0-9]*.json'))],evaluation=evals)


if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
