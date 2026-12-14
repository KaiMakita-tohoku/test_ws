"""Offline Stage 1 comparison. Loads saved data and never starts training."""
import csv
import json
from collections import Counter
import numpy as np

from diagnostics31 import summarize_evaluation, table
from runner31 import HERE, OUT, base, write


def analyse():
    folder=OUT/'gpu'
    historical=HERE.parent/'reward_redesign_v25'/'runs'/'gpu'/'V25-A'
    if not (folder/'stage_1_complete.json').exists():
        return None
    dest=OUT/'stage1_analysis'
    dest.mkdir(exist_ok=True)
    budget=65536
    points=range(0,budget+1,16384)
    comparisons=[]
    funnel=[]
    for t in points:
        prev=base.read(historical/f'evaluation_{t}.json')['deterministic']
        p=folder/f'evaluation_{t}_common_deterministic.json'
        row, rates=summarize_evaluation(p)
        comparisons.append(dict(t=t,**row,v25_ee=float(np.mean([r['ee_min'] for r in prev])),
                                v25_speed=float(np.mean([r['speed'] for r in prev])),
                                v25_stop=float(np.mean([r['stop_fraction'] for r in prev])),
                                v25_unsafe=sum(bool(r['unsafe']) for r in prev)))
        funnel.extend(dict(t=t,**x) for x in rates)
    table(dest/'comparison.csv',comparisons)
    table(dest/'episode_funnel.csv',funnel)
    rollouts=[]
    natural=Counter()
    for t in range(4096,budget+1,4096):
        metrics=base.read(folder/f'validation_{t}.json')
        perf=base.read(folder/f'rollout_{t}.json')
        events=base.read(folder/f'events_{t}.json')['events']
        kind=Counter()
        for event in events:
            row=next(x for x in event['window'] if x['step']==event['step'])
            kind.update(k for k in ('entry','moving_grasp','success') if row[k])
        natural.update(kind)
        rollouts.append(dict(t=t,late_window=t>49152,entry=kind['entry'],moving_grasp=kind['moving_grasp'],
                             transport=kind['success'],**metrics,transitions_per_second=perf['transitions_per_second'],
                             actor_update=perf['ppo']['actor_update_norm'],critic_update=perf['ppo']['critic_update_norm'],
                             rollout_s=perf['seconds'],environment_s=perf['environment_profile_delta'].get('step_wall_s')))
    table(dest/'rollouts.csv',rollouts)
    checkpoint=folder/'latest.json'
    state=base.read(checkpoint)
    final=[folder/state[k] for k in ('checkpoint','state')]
    if state['steps']!=budget or not all(p.is_file() for p in final):
        raise ValueError('Stage 1 endpoint checkpoint is incomplete or another stage has started')
    drift=comparisons[-1]['mean_min_ee_m']-comparisons[-2]['mean_min_ee_m']
    result=write(dest/'summary.json',dict(steps=budget,natural_event_counts=dict(natural),late_ee_distance_delta_m=drift,
                retention='see recorded event likelihoods' if natural['moving_grasp'] or natural['success']
                   else 'unassessed: no natural moving grasp or transport',
                cuda_resume='not independently tested by this analysis',
                comparison='matched common deterministic seeds',
                checkpoint=[p.name for p in final]))
    (dest/'report.md').write_text(
        '# v31 Stage 1結果\n\n'
        f'65,536遷移。正常進入の記録 {natural["entry"]}、移動把持 {natural["moving_grasp"]}、搬送 {natural["success"]}。\n\n'
        f'49,152→65,536遷移の平均最短EE距離差 {drift:+.3f} m。比較表と後半区間のrollout明細を参照。\n\n'
        '定着の根拠はイベント窓と後続尤度を参照。診断処理だけの追加時間は同一条件の計測が必要。'
        'Stage 2は未承認のまま保持し、接近、安全継続、停止、希少ヘッドの結果を併せて判断する。\n')
    return result
