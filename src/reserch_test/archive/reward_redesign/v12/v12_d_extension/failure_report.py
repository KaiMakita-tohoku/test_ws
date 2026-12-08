"""Write the failure report from archived training counts and completed CPU replays."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
replays = json.loads((HERE/'replay_summary.json').read_text())
gpu = json.loads((HERE/'gpu_analysis.json').read_text())['conditions']['V12-D']
table = ['| 遷移 | 評価方策 | 試行 | EE最小距離の平均 m | 最接近 m | 到達半径 | 指間進入 | IR | 終了理由 | 乖離費用の平均 |',
         '|---|---|---:|---:|---:|---:|---:|---:|---|---:|']
for r in replays:
    name = '決定論的' if r['deterministic'] else '確率的'
    end = ' / '.join(f'{key} {count}' for key,count in r['endings'].items())
    table.append(f"| {r['checkpoint']} | {name} | {r['count']} | {r['mean_ee_min']:.3f} | {r['best_ee_min']:.3f} | {r['reached']} | {r['entry']} | {r['ir']} | {end} | {r['deviation_mean']:.2f} |")
final = next(r for r in replays if r['checkpoint']==65536 and r['deterministic'])
report = f"""# V12-Dの接近と指間進入

## 保存モデルのCPU再生

共通seed 20000–20019。32,768のbest 2本は同一重みで、65,536の最終・latestも同一重み。異なる2モデルを評価した。確率的再生は4stepごとに各試行のgSDEノイズを再サンプリングした。学習時の行動列とは別の系列。CPU再生と保存済みGPU評価には小さな数値差がある。

{chr(10).join(table)}

乖離費用は各物理刻みで現行のV12-Dに発生した成分をエピソード内で非割引累積し、試行平均を取った。同一軌跡上のRecord-positiveとV12-Dの監査用報酬差から算出した。

## 最終決定論的方策

- 台車の走行距離は平均{final['mean_path_m']:.2f} m、始終点間の距離は平均{final['mean_net_m']:.2f} m。対象物回りの正味方位変化の絶対値は平均{final['mean_object_bearing_turns']:.2f}周。対象物に近い位置に留まるだけでなく、大きな弧を描く試行を含む。
- 到達半径に入れたのは{final['reached']}/{final['count']}。EE最近接時でも対象物はグリッパ前方に平均{final['mean_front_coordinate_m']:.3f} m、左右絶対偏差は平均{final['mean_abs_lateral_m']:.3f} m。指間を横切れる位置までの並進と横方向の整列が残る。
- EE最近接から終了まで、EE距離は平均{final['mean_departure']:.3f} m増えた。乖離費用は平均{final['deviation_mean']:.2f}で、離脱中にも発生した。
- 軌道目標投影率は{final['mean_projection_fraction']:.1%}。関節角の試行内変動幅の平均はradで{[round(x,3) for x in final['joint_range_rad']]}。関節は実際に動いている。今回の結果から、C2投影が支配的な原因とは特定できない。関節軌道と台車の相対位置を同時に扱う必要がある。

確率的な最終方策では到達半径内が6/20、車体衝突が12/20で、指間進入は0/20だった。探索によって到達半径内に入る頻度は上がったが、進入までつながらなかった。中間モデルの確率的再生では最接近が0.142 mで、保存した再生中の最小値だった。

上は軌跡の所見。台車の走行パターンや探索分布に関する因果は、保存モデルの再生のみでは確定できない。

## 学習時の近接

V12-Dは30 cmに{gpu['train_rising']['ee_030']}回、15 cmに{gpu['train_rising']['ee_015']}回、10 cmに{gpu['train_rising']['ee_010']}回入った。指間進入0回、IR立ち上がり1回、真値把持0回。保存された代表窓の内訳は `gpu_analysis.json` に記録した。30 cm以内の事例の生軌跡や実GAEは保存窓に含まれないので、方策再生から代用していない。

`closest_replay.png` と `replay_reward_action.png` は今回の再生で最も近づいた例。学習中の近接事例は追加学習の `event_windows.jsonl.gz` に記録する。
"""
report = report.replace('対象物に近い位置に留まるだけでなく、大きな弧を描く試行を含む。','対象物の周辺を大きな弧で回る挙動と整合する。')
(HERE/'v12_d_failure_analysis.md').write_text(report)
