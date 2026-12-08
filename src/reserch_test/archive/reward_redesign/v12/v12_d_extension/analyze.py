"""Read the original ZIP without modifying or extracting it."""
from collections import Counter
from pathlib import Path
import json
import statistics as stats
import zipfile

HERE = Path(__file__).resolve().parent
ZIP = HERE.parent/'reward_redesign_v12_20261203_195349_77e202cd_results.zip'
FIELDS = ('body_collision_rate','stop_fraction_mean','mean_drive_m_s_mean','minimum_ee_m_mean',
          'minimum_grasp_distance_m_mean','region_reached_mean','ever_normal_entry_mean',
          'ir_detected_ever_mean','normal_pickup_rate','truth_pickup_rate','sensor_success_rate','timeout_rate')
conditions = {}
nearest = []
with zipfile.ZipFile(ZIP) as archive:
    for label in 'ABCD':
        name = 'V12-'+label
        prefix = 'factorial/'+name+'/'
        def load(filename):
            return json.loads(archive.read(prefix+filename))
        def lines(filename):
            return [json.loads(line) for line in archive.read(prefix+filename).splitlines()]
        curve = load('learning_curve.json')
        events = lines('approach_events.jsonl')
        endings = Counter()
        for row in lines('rollout_mixture.jsonl'):
            endings.update(row['mixture_accounting']['by_initial_state']['A']['termination_counts'])
        updates = lines('ppo_updates.jsonl')
        ppo = {k:stats.mean(float(r['metrics'][k]) for r in updates if k in r['metrics'])
               for k in updates[-1]['metrics'] if isinstance(updates[-1]['metrics'][k],(float,int))}
        representative = []
        for episode in lines('representative_rollout.jsonl'):
            steps = episode['steps']
            if not steps:
                continue
            closest = min(steps,key=lambda r:r['ee_distance_m'])
            representative.append(dict(lane=episode['lane'],rollout_end=episode['rollout_end'],
                                       closest_m=closest['ee_distance_m'],saved_rows=len(steps)))
            if closest['ee_distance_m']<=.30:
                nearest.append(dict(condition=name,**episode))
        conditions[name] = dict(evaluation={r['training_timesteps']:{
                k:r['independent_evaluation']['original_start']['metrics'].get(k) for k in FIELDS}
                for r in curve}, train_rising=dict(zip(events[0]['labels'],map(sum,zip(*(r['rising_counts'] for r in events))))),
                ee_travel_m=sum(r['ee_travel_m'] for r in events), endings=dict(endings),
                ppo_mean=ppo, ppo_updates=updates, representative=representative,
                evaluation_seeds=load('protocol.json')['selection_seeds'])
    effects = json.loads(archive.read('factorial/paired_factorial_effects.json'))
data = dict(zip=ZIP.name,conditions=conditions,factorial_effects=effects,near_representatives=nearest)
(HERE/'gpu_analysis.json').write_text(json.dumps(data,indent=2,ensure_ascii=False))
rows = ['| 条件 | 遷移 | 衝突 | 停止割合 | 速度 m/s | EE最小 m | 把持範囲最小 m | 到達半径 | 進入 | IR | 把持 | 搬送 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for name, condition in conditions.items():
    for at,m in condition['evaluation'].items():
        cols = [m[key] for key in FIELDS if key not in ('truth_pickup_rate','timeout_rate')]
        rows.append('| '+' | '.join([name,str(at),*(f'{x:.3f}' if x is not None else 'N/A' for x in cols)])+' |')
table='\n'.join(rows)
train = ['| 条件 | 30 cm | 15 cm | 10 cm | 指間進入 | IR | 真値把持 | 移動把持 | 搬送 | EE移動累積 m | 終了理由 |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
for name,c in conditions.items():
    e = c['train_rising']
    train.append('| '+' | '.join(map(str,[name,*(e[k] for k in ('ee_030','ee_015','ee_010','finger_entry','ir','truth_pickup','moving_grasp','transport_success')),
                            round(c['ee_travel_m'],1),', '.join(f'{k} {v}' for k,v in c['endings'].items())]))+' |')
report = f"""# v12 GPU 2×2比較

入力は `{ZIP.name}`。学習seed 42、通常A、64並列、64 step。決定論的評価は共通20 seed（20000–20019）。率は0–1。

{table}

## 学習中の確率的方策

イベントは各条件16 rolloutの立ち上がり累計。同じエピソード内の再発も含む。EE移動距離は全レーンの累積。

{chr(10).join(train)}

## 要因比較

各差分は後者 − 前者。速度と距離は単位付きの差、衝突と停止は割合の差。1学習seedの記述比較。

| 比較 | 遷移 | 速度 m/s | 衝突 | 停止 | EE最小 m |
|---|---:|---:|---:|---:|---:|
"""
for a,b in [('A','B'),('C','D'),('A','C'),('B','D')]:
    left,right = (conditions['V12-'+x]['evaluation'] for x in (a,b))
    for at in left:
        values = [right[at][k]-left[at][k] for k in ('mean_drive_m_s_mean','body_collision_rate','stop_fraction_mean','minimum_ee_m_mean')]
        report += '| '+' | '.join([a+'→'+b,str(at),*(f'{v:+.3f}' for v in values)])+' |\n'
report += '\n## PPO更新\n\n各条件の全更新平均。生データとSB3が記録した全指標は gpu_analysis.json。\n\n'
keys = ('train/approx_kl','train/clip_fraction','train/entropy_loss','train/value_loss','train/explained_variance','train/policy_gradient_loss')
report += '| 条件 | KL | Clip fraction | Entropy loss | Value loss | Explained variance | Policy gradient loss |\n|---|---:|---:|---:|---:|---:|---:|\n'
for name, c in conditions.items():
    report += '| '+' | '.join([name,*(f'{c["ppo_mean"][k]:.5g}' if k in c['ppo_mean'] else 'N/A' for k in keys)])+' |\n'
report += f"""
## V12-Dを延長する理由と残課題

最終評価で衝突0%、平均速度約0.20 m/s、停止割合約0.38%。全20試行が時間切れで、EE最小距離は平均約0.77 m。衝突を避けたまま走行する候補として延長する。指間進入と搬送の獲得は未確認。gSDEと乖離費用の効果は比較する報酬・探索条件によって異なり、単一seedでの因果や再現性は確定できない。

保存された代表窓のうち30 cm以内を含むものは全条件合計{len(nearest)}件。元のrolloutで保存されなかった観測やAdvantageは取得できない。
"""
(HERE/'v12_gpu_analysis.md').write_text(report)
print(report)
