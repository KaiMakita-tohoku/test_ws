"""Holdout replay on recent W2 policies, separate from Study R."""
from pathlib import Path
import gzip,json
import numpy as np
from experiment import HERE,OLD,write
from search import read_paths,replay_report
from rewards22 import BASELINE

def run():
    candidate=json.loads((HERE/'runs/optuna/selected_reward.json').read_text())['spec']
    stop=read_paths(OLD/'runs/stage2_diagnostics/collection_initial_stop.json.gz')
    assert all(abs(r['base_speed'])<1e-6 for rows in stop.values() for r in rows)
    pairs={}
    context={}
    for step in (36864,65536):
        p=HERE/'runs/w2_replay'/str(step)/'collection_trial_00002_final_stochastic.json.gz'
        with gzip.open(p,'rt') as f:
            result=json.load(f)
        episodes=result['episodes']
        context[str(step)]=dict(episodes=len(episodes),
            reasons={k:sum(e['reason']==k for e in episodes) for k in sorted({e['reason'] for e in episodes})},
            grasp=sum(e['grasp'] for e in episodes),success=sum(e['success'] for e in episodes),
            entry=sum(e['entry'] for e in episodes))
        for horizon in (5,45):
            pairs[f'W2_{step}_{horizon}s']=[(rows[:horizon*10],stop[e['seed']][:horizon*10])
                                          for e,rows in zip(episodes,result['histories'],strict=True)]
    data=dict(physical=context,baseline=replay_report(pairs,BASELINE),candidate=replay_report(pairs,candidate))
    write(HERE/'runs/w2_policy_replay.json',data)
    return data

if __name__=='__main__':
    print(run())
