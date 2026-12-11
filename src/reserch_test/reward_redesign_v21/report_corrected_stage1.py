"""Publish corrected fixed-trajectory results and historical stop audit."""
from pathlib import Path
import json
from collections import defaultdict

import numpy as np

from common import HERE, read

out=HERE/'runs/stage2_diagnostics'
audit=read(out/'stop_audit_v1_v21.json')
replays=read(out/'historical_representative_stop_replays.json')
corrected=read(out/'corrected_stage1_summary.json')
lp=read(out/'corrected_linear_program.json')
components=read(out/'corrected_component_deltas.json')
absolute=read(out/'corrected_absolute_returns.json')
assert corrected['completed']==160
assert lp['all']['pooled_45s_mean_only']['max_joint_slack']<0

rows=['| 版 | 元の保存モーション記録数 | 新規CPU再生の初回指令 | 実速度最大 m/s | 実角速度最大 rad/s | 移動距離 m |',
      '|---|---:|---|---:|---:|---:|']
for n in range(1,22):
    k=str(n)
    record=replays.get(k)
    count=len(audit[k]['saved_motion'])
    if n==21:
        rows.append(f'| v21 | {count} | 修正版 -1, 0 | 0 | 0 | 0 |')
    elif 'error' in record:
        rows.append(f"| v{n} | {count} | 再生不能 — {record['error']} | N/A | N/A | N/A |")
    else:
        w=record['max_yaw_rate']
        omega=w if w is not None else record['max_yaw_rate_from_pose']
        speed=record['max_speed']
        rows.append(f"| v{n} | {count} | {record['first_command']} | "
                    f"{'N/A' if speed is None else f'{speed:.5f}'} | {omega:.5f} | {record['path_m']:.5f} |")

records=defaultdict(list)
for row in audit['21']['saved_motion']:
    records[row['kind']].append(row)
def maximum(label,key):
    return max(r[key] for r in records[label] if r.get(key) is not None)

audit_text=f"""# v1〜v21 停止対照の監査

停止指令0は、後退可能な符号付き速度空間では停止を表し、前進専用の台車では最大速度の半分を表す。保存元の診断コード、指令の変換、保存された実速度・実角速度・台車軌跡を区別して確認した。版ごとのソース位置と原記録の測定値は `stop_audit_v1_v21.json`、新規CPU再生は `historical_representative_stop_replays.json` に保存した。

## 版別の代表停止再生

凍結NotebookからPython定義だけを展開し、旧実行セルを動かさず、通常Aのseed 20000から各10制御周期を再生した。v15〜v18の行は継承コントローラの検証で、当該版の探索・制御器比較を停止対照付き実験として数えていない。保存モーション記録数には報酬条件違い・同一軌跡の複製・停止前の移動を含む。0件は個別の速度・姿勢の原記録を本監査で取得できなかったことを示す。代表リプレイは全seedの原記録の代わりにはならない。

{chr(10).join(rows)}

v1では原記録の初期停止4本で台車速度と移動距離0。v6は初期停止の集計平均速度0。v20の原記録では初期停止20本が速度・角速度・移動距離0。v20の『近接停止』はアプローチ区間を含み、全区間最大速度0.52 m/s、最大角速度1.2 rad/s、最大移動距離約1.316 m。近接分岐での停止枝は最大0.188 m/s、角速度0、制動時の移動約0.0136 m。v1・v4・v5・v20の把持後停止表記にも、停止前の移動・リプレイや制動を含む例がある。これらの全区間の速度を初期位置での静止と同一視しない。v19の初期停止は明示的に−1を選び、他の動作も物理速度0を最終変換で−1に写している。

## 影響を受ける比較と候補選定

| 対象 | 観測した問題 | 影響と扱い |
|---|---|---|
| v1〜v5 | 代表初期停止の命令系を確認。把持後停止では移動・制動を含む原記録あり | 初期停止の正規化値誤用は確認されなかった。把持後停止の全区間を完全静止とする解釈は対象外 |
| v6〜v12 | 探索コントローラが物理速度0を正規化−1へ変換。代表CPU再生と一部集計を照合 | 保存されていない全seedの実速度・角速度・軌跡は未確認。候補選抜は変更しない |
| v13〜v14 | 距離指標・終端費用比較の停止に継承コントローラを使用。期限終了の原集計とCPU再生を照合 | 停止指令の誤用は確認されなかった。v14の分岐停止は共通アプローチ後に制動する対照 |
| v15〜v18 | 学習方式・探索・制御器比較と、過去の停止診断の再参照 | 停止割合は実測指標。継承した停止参照と実験固有の学習方策評価を分けた |
| v19〜v20 | 初期停止は正しい変換。近接停止というスクリプト名にはアプローチ・回転・制動が含まれる | 初期停止との比較の正規化値誤用は確認されなかった。『近接停止』の全区間を静止と読む比較には注意が必要 |
| v21旧Stage 1 | 5秒の停止対照が中速前進。最大 {maximum('legacy_5s','max_speed'):.2f} m/s、{maximum('legacy_5s','max_yaw_rate'):.2f} rad/s、{maximum('legacy_5s','path_m'):.2f} m | 探索−停止の期待値・P10、これらを含むPareto順位・重要度、Trial 2876の選定根拠に影響。幾何学的分岐、基準距離の再採点一致、実PPOロールアウトは別の証拠として保持 |
| v21最初の45秒診断 | 同じ正規化値0の対照。最大 {maximum('legacy_45s','max_speed'):.2f} m/s、{maximum('legacy_45s','max_yaw_rate'):.2f} rad/s、{maximum('legacy_45s','path_m'):.2f} m | 前回の作業中に修正済み。誤った軌跡はlegacyとして保存。修正版45秒停止は20本すべて速度・角速度・移動距離0 |
"""
(HERE/'reports/historical_stop_audit.md').write_text(audit_text)

table=['| 軌跡 | 距離 | 方向 | 進入 | 安全性 | 障害物進入 | 時間 | 残り時間精算 | 固定残差 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for key,v in components.items():
    data=v['all']['mean']
    table.append('| '+key+' | '+' | '.join(f'{data[t]:+.3f}' for t in
        ('distance','direction','entry','safety','obstacle','time','settlement','fixed'))+' |')
rank=['| 条件 | 安全接近−停止 | 正常進入までの同尺比較 | 搬送−近接停止 | 把持後衝突−近接停止 | 密報酬上限 |',
      '|---|---:|---:|---:|---:|---:|']
for name in ('W0','W3','W7'):
    d=corrected['reference'][name]
    v=d['ranking']
    vals=[v['safe_approach_minus_stop']['mean'],v['entry_minus_near_stop_matched_prefix']['mean'],
          v['transport_minus_near_stop']['mean'],-v['near_stop_minus_grasp_collision']['mean'],d['dense_upper']]
    rank.append('| '+name+' | '+' | '.join(f'{x:+.2f}' for x in vals)+' |')
text=f"""# v21 修正版Stage 1

正しい停止を使用し、保存済み5秒探索と45秒制限の探索をそれぞれ初期Actor・V20-D最終Actor、共通seed 20本で対比較した。5秒では停止側も50ステップで切り、そこに新しい終端費用を付けない。45秒では安全違反による実終端も含める。seed分割を維持し、Optunaの目的関数には最適化seedのみを使用した。全seed集計は採点・実行可能性を説明するために併記した。

旧Studyと固定8条件には書き込まず、別SQLiteの `v21_stage1_physical_stop` でTPE 160 Trialを完了した。順位ヒンジ損失を減らし、4群の最小平均と最小P10を改善する多目的探索で、正常進入・搬送・安全な近接停止の順位を制約にした。全条件を満たしたのは0 Trial。Pareto上のトレードオフは2件で、Trial 2876は既存の比較条件である。

{chr(10).join(rank)}

正常進入は同一分岐時点から初回指間進入までを切り出し、停止側も同じステップ数で切った。搬送・衝突は各枝の実終端までの比較。安全接近は保存された20本、正常進入・搬送・把持後衝突は同一分岐元1件なので独立した成功例の一般化には使わない。

W0の45秒探索の生リターンP10は初期・最終Actor合算で **{absolute['W0']['combined_45s']['p10']:.2f}**、W7は **{absolute['W7']['combined_45s']['p10']:.2f}**。これは停止との差のP10とは別。差のP10はW0で初期−28.65／最終−27.71、W7で初期−59.08／最終−58.09。全軌跡・候補の数値はJSONに保存した。

## 線形計画による判定

重みはStage 1の上下限、成功報酬60、その他の固定成分を維持。非負の探索−停止差と順位を要求し、最も厳しい条件の余裕を最大化した。P10制約をいったん外した緩和問題でさえ、最適化seedの4群・順位を同時に満たす最大余裕は **{lp['optimization']['means_and_ranking']['max_joint_slack']:.3f}**。全seedの45秒探索を初期・最終Actorでプールして1本の平均だけを最大化しても **{lp['all']['pooled_45s_mean_only']['max_joint_slack']:.3f}**。5秒・45秒・両Actorを全seedでプールした平均だけの上限も **{lp['all']['pooled_5_and_45s_mean_only']['max_joint_slack']:.3f}**。平均が非負にならないので、この固定軌跡・探索範囲・判定条件では、P10と順位を追加した全条件の同時充足は不可能。学習で軌跡分布が変わる場合まで不可能としたものではない。

## W0での成分別の探索−停止差

{chr(10).join(table)}

試行ごとに割引済み成分を引いてから平均した。距離は5秒で約+0.05だが、45秒では初期Actorで−0.123、最終Actorで−0.051。距離重みだけを0.4から2.0に上げると、45秒差はそれぞれ約−0.493、−0.203だけさらに悪化する。探索では接近して得る報酬より、違反で終了したり離れたりして失う距離報酬が大きい。45秒の方向は小幅な正、進入は実質0、IR・把持・搬送はいずれも0。安全性費用が−18.986／−12.670と最大の負の成分。早期終了で浮く時間費用+2.105／+1.412は、残り時間精算−2.105／−1.412で相殺される。障害物進入の差も負。各seed・分割を含む分解は `corrected_component_deltas.json` に保存した。

## 固定8条件と実行

W0〜W7のパラメータ、初期StudyのプロトコルとPruning無効を維持。W3は診断専用、W7は報酬ハッキング懸念を残す比較。GPUを起動せず、固定Studyの解除や初期Trialの置換をしていない。追加16 Trialは固定8条件の完了、修正版Stage 1結果の存在、利用者の追加確認フラグをすべて要求する。既に開いているKernelでは初期8終了後に再起動して更新セルを読み込む。

Notebook第3節の `RUN_HISTORICAL_STOP_AUDIT` で原記録の監査と短いCPU再生、第8節の `RUN_CORRECTED_STAGE1` で独立Studyの更新を実行できる。Stage 2追加時には `APPROVE_STAGE2_ADDITIONAL_REVIEW` を指定する。すべて既定False。
"""
(HERE/'reports/corrected_stage1.md').write_text(text)
path=HERE.parent/'planar_grasp_research_history.ipynb'
notebook=read(path)
notebook['cells']=[c for c in notebook['cells'] if c.get('id')!='v21-physical-stop-reaudit']
notebook['cells'].append(dict(cell_type='markdown',id='v21-physical-stop-reaudit',metadata={},
    source=(audit_text+'\n\n'+text).splitlines(True)))
path.write_text(json.dumps(notebook,ensure_ascii=False))
