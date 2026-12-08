"""Read the v13 GPU receipts and join event windows using episode steps."""
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import mean
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
NAME='reward_redesign_v13_20261204_210921_dcbfcf71_results.zip'
source=ROOT/NAME
if not source.is_file():
    source=ROOT/'archive/experiment_results'/NAME
D=('D0','D1','D2')
FIELDS=('mean_drive_m_s_mean','stop_fraction_mean','minimum_ee_m_mean','region_reached_mean',
        'closest_grasp_front_fraction','body_collision_rate','normal_pickup_rate','sensor_success_rate')
runs={}
with zipfile.ZipFile(source) as archive:
    assert archive.testzip() is None
    receipts=json.loads(archive.read('comparison/comparison_receipts.json'))
    assert len({receipts[mode]['initial'] for mode in D})==1
    for mode in D:
        def read(filename):
            payload=archive.read(f'comparison/{mode}/{filename}')
            if filename.endswith('.gz'):
                payload=gzip.decompress(payload)
            return list(map(json.loads,payload.splitlines())) if 'jsonl' in filename else json.loads(payload)
        curve=read('learning_curve.json')
        evaluations={}
        for row in curve:
            evaluation=row['independent_evaluation']['original_start']
            result=dict(evaluation['metrics'])
            crossings=[x for ep in evaluation['episodes'] for x in ep['near_contact']['crossings']]
            result['front_near_events']=sum(x['direction']=='front' for x in crossings)
            result['all_near_events']=len(crossings)
            result['front_near_rate']=result['front_near_events']/len(crossings) if crossings else None
            evaluations[row['training_timesteps']]=result
        approaches=read('approach_events.jsonl')
        totals=dict(zip(approaches[0]['labels'],map(sum,zip(*(r['rising_counts'] for r in approaches)))))
        raw=read('transport_rollouts.jsonl')
        component_signs={}
        for r in raw:
            for component,signs in r['reward_sign_totals'].items():
                totals_by_sign=component_signs.setdefault(component,Counter())
                totals_by_sign.update(signs)
        endings=Counter()
        for r in read('rollout_mixture.jsonl'):
            endings.update(r['mixture_accounting']['by_initial_state']['A']['termination_counts'])
        windows=read('event_windows.jsonl.gz')
        cases=[]
        centers=set()
        for w in windows:
            if 'ee_010' not in w['events']:
                continue
            center,=[r for r in w['rows'] if r['step']==w['center']]
            identity=(center['lane'],center['episode'],center['transition'])
            if identity in centers:
                raise ValueError(f'Duplicate event center {identity}')
            centers.add(identity)
            ids={r['transition'] for r in w['rows']}
            overlap=[other['center'] for other in windows if other is not w and
                     (other['rows'][0]['lane'],other['rows'][0]['episode'])==identity[:2] and
                     ids&{r['transition'] for r in other['rows']}]
            steps=[]
            for r in w['rows']:
                assert (r['lane'],r['episode'])==identity[:2]
                info=r['info']
                x,y=info['grasp_relative_xy']
                direction='front' if x>=abs(y) else 'rear' if x<=-abs(y) else 'side'
                steps.append(dict(step=r['step'],transition=r['transition'],xy=[x,y],direction=direction,
                    ee=info['ee_distance_m'],speed=info['base_speed'],ir=info['ir_break_detected'],
                    penetration=info['finger_penetration'],entry=info['current_entry'],
                    reward=r['reward'],actual_gae=r.get('actual_gae'),reason=info['reason'],
                    progress=info.get('distance_record_reward'),deviation=info.get('distance_deviation_reward'),
                    action=r['action'],components=info['reward_components']))
            cases.append(dict(identity=identity,center_step=w['center'],overlapping_window_centers=overlap,
                              closest=min(steps,key=lambda r:r['ee']),steps=steps))
        runs[mode]=dict(initial=receipts[mode]['initial'],evaluations=evaluations,events=totals,near_cases=cases,
                        window_count=len(windows),terminations=endings,component_signs=component_signs,
                        ppo_updates=read('ppo_updates.jsonl'))
assert [len(runs[k]['near_cases']) for k in D]==[2,1,4]
(HERE/'v13_analysis.json').write_text(json.dumps(dict(source=NAME,runs=runs),indent=2))
table=['| 距離 | 遷移 | 平均速度 m/s | 停止割合 | EE最小 m | 到達半径 | 最近接時前方率 | 衝突 | 把持 | 搬送 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for mode,r in runs.items():
    for step,e in r['evaluations'].items():
        table.append('| '+' | '.join([mode,str(step),*(f'{e[k]:.4f}' for k in FIELDS)])+' |')
train=['| 距離 | 30 cm | 15 cm | 10 cm | 進入 | IR | 移動把持 | 搬送 | 終了理由 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---|']
near=['| 条件 | 環境・話・遷移 | 最近接 m | グリッパXY m | 方向 | 速度 m/s | 窓内貫通 / IR / 正常進入 | 報酬 | 実GAE | 距離進捗 | 乖離 |',
      '|---|---|---:|---|---|---:|---|---:|---:|---:|---:|']
for mode,r in runs.items():
    events=r['events']
    train.append('| '+' | '.join([mode,*(str(events[k]) for k in ('ee_030','ee_015','ee_010','finger_entry','ir','moving_grasp','transport_success')),str(dict(r['terminations']))])+' |')
    for case in r['near_cases']:
        c=case['closest']
        indicators='/'.join(str(any(s[k] for s in case['steps'])) for k in ('penetration','ir','entry'))
        vals=[f'{c[k]:.3f}' if c[k] is not None else 'N/A' for k in ('reward','actual_gae','progress','deviation')]
        near.append('| '+' | '.join([mode,str(case['identity']),f"{c['ee']:.4f}",str([round(v,4) for v in c['xy']]),
            c['direction'],f"{c['speed']:.3f}",indicators,*vals])+' |')
ppo=['| 条件 | KL平均 | Clip平均 | Entropy loss平均 | Value loss平均 | Explained variance平均 |',
     '|---|---:|---:|---:|---:|---:|']
for mode,r in runs.items():
    keys=('approx_kl','clip_fraction','entropy_loss','value_loss','explained_variance')
    ppo.append('| '+' | '.join([mode,*(f"{mean(u['metrics']['train/'+k] for u in r['ppo_updates']):.5g}" for k in keys)])+' |')
report=f'''# v13 GPU実験
対象ZIPは {NAME}。全条件の初期重みハッシュは一致。以下は通常Aの共通20 seedの決定論的評価。D固有の距離は比較せず共通EE距離を使用した。「最近接時前方率」は距離指標で選んだ最近接点に対する既存幾何指標。10 cm内の正面近接率は別途JSONに収録し、該当なしは欠測とした。

{chr(10).join(table)}

## 確率的学習
立ち上がり回数。同一エピソードの再発を含む。

{chr(10).join(train)}

## 保存された10 cm近接窓
centerは配列添字ではなくエピソードstep。方向は ±x と |y| で分類した。環境ID・エピソードID・遷移番号で照合し、重複窓と全stepの成分・実バッファAdvantageをJSONへ保存した。

{chr(10).join(near)}

## PPO
16更新の平均。各更新と正負の報酬成分累積は v13_analysis.json。

{chr(10).join(ppo)}

D2は10 cm近接が最多だったものの、件数は2・1・4と少なく、全条件で正常進入・移動把持・搬送は0件だった。D0の最終速度が最も高く、平均EE最接近も最短だった。v14ではD0を基準とし、早期終了が回避する時間費用と失敗時の終端費用を比較する。実バッファAdvantageは当時の価値推定と行動系列に条件付けられている。
'''
(HERE/'v13_analysis.md').write_text(report)
