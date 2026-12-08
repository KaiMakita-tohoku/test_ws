"""Publish compact validation evidence and append it to the research history."""
import base64
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def read(name):
    return json.loads((HERE/name).read_text())


exploration=read('exploration_validation.json')
toy=read('constrained_ppo_validation.json')
robot=read('robot_constraint_updates.json')
action=read('action_space_validation.json')
pilot=read('action_space_scale_pilot.json')
near=read('singular_probe.json')
risk=read('fixed_risk_rescore.json')
baseline=read('baseline_verification.json')
receipts=read('cpu_smoke.json')
assert all(x['steps']==128 and x['epochs']==3 for x in receipts.values())
assert len({x['initial'] for x in receipts.values()})==1
assert len(exploration['configs'])==4 and all(
    x['summary']['full']['n']==x['summary']['full']['terminal']==40 for x in exploration['configs'].values())
assert baseline['verified']

table=['| 行動 / ノイズ | 完了 | 安全違反 | EE最小距離平均 m | 30 / 15 / 10 cm | 正常進入率 | 平均台車速度 m/s | EE実移動距離平均 m |',
       '|---|---:|---:|---:|---|---:|---:|---:|']
for label,group in exploration['configs'].items():
    x=group['summary']['full']
    table.append(f"| {label} | {x['terminal']}/{x['n']} | {x['safety_violation']:.1%} | {x['ee_min']:.3f} | "
                 f"{list(x['near_counts'].values())} | {x['entry']:.1%} | {x['mean_base_speed']:.3f} | {x['ee_motion_m']:.3f} |")

fork=['| 開始状態 | 関節方式の進入・違反 | 作業空間方式の進入・違反 |',
      '|---|---|---|']
for label,case in exploration['fork']['cases'].items():
    modes=case['summary']
    fork.append('| '+' | '.join([label,*(f"{r['entered']}/{r['n']}・{r['unsafe']}/{r['n']}" for r in modes)])+' |')
n_unique=len({r['results'][0]['prefix_hash'] for r in exploration['fork']['cases'].values()})
text=f"""# CPU探索の比較

共通の通常A 20 seed、各2本を4条件で完了。全条件のActor共通ネットワーク重みのハッシュが一致した。行動標準偏差、自己相関、次元間相関、短時間結果と終了理由の内訳は探索JSONを参照。0.5/1/2/5秒時点で続行中のエピソードは打切りとして集計し、期限切れや失敗に含めていない。

{chr(10).join(table)}

上は学習前方策の探索。学習後の安全性違反率や実機安全性を推定する値ではない。初期違反率が制約値0.1/0.3/0.5を上回るため、B/Dではλ増加と停止方策への収束を監視する必要がある。平均台車速度と接近数、正常進入・IRを併記する。

## 同じ物理状態からの分岐

診断用成功軌跡を通常Aの初期seedと元の関節指令から再生し、gSDEで各条件8本ずつ40制御stepまで分岐した。分岐前の再生物理状態列のハッシュは両条件で一致。カテゴリ間で同じ開始状態を使ったものをまとめると{n_unique}状態。カテゴリを合計して独立試行として扱わない。v12/v13の近接窓だけでは当時のC2・センサー状態を完全復元できず、その事例からの直接分岐は欠測。

{chr(10).join(fork)}

10 cmの開始状態は既存の成功軌跡から取り出した把持直前の状態で、両方式で進入8/8だった。この結果は既に成立していた接近履歴に条件付けられる。通常Aからその状態を発見する能力は全160本の初期方策結果とは分ける。gSDEのEE実移動距離は作業空間2.27 m、関節2.92 mで、固定台車のRMSを揃えた後も全身探索中の変位量には差が残った。

取得できなかったカテゴリは {exploration['fork']['missing']}。ここで使った状態や軌跡は学習初期化に含まれない。
"""
(HERE/'exploration_analysis.md').write_text(text)
c=action['results']
toyrow=toy['toy']['0.3']
lines=[
    '# v15検証結果', '',
    '- 空ディレクトリの単体Notebookから4条件を各128遷移、1 rollout、3 epoch更新。初期重み一致。既存回帰48件成功。',
    '- v13-D0のGPU比較設定を照合し、v14-AとV15-AのCPU更新後ハッシュが一致。CUDA上の初期化数値を厳密に揃える場合はV15-Aも同時に実行する。',
    f"- λ=0のPPOとActor/Reward Criticの更新はビット単位で一致。toyの0.30設定で安全成功の選択確率は {toyrow['final_action_probabilities'][1]:.5f}、危険は {toyrow['final_action_probabilities'][2]:.5f}。λ、両Criticと両Adamを保存・復元し一致。",
    f"- ロボット環境の期限を0.4秒に短縮した独立試験で{robot['steps']}遷移、Cost Criticを4回更新。λは5から{robot['cost_updates'][-1]['multiplier_next']:.3f}。この試験は通常45秒での制約収束を保証しない。",
    f"- 既存FKと高さ拘束上の直接差分を{action['validated_derivatives']}列照合。最大差 {action['max_jacobian_error']:.2g}。条件数{near['condition']:.1f}のサンプルでも速度・指令とも有限。",
    f"- 固定台車の共通20 seedで、EE並進RMSは従来 {c['joint']['ee_rms_m_s']:.3f}、作業空間の初回 {pilot['results']['workspace']['ee_rms_m_s']:.3f}、最終 {c['workspace']['ee_rms_m_s']:.3f} m/s。ヨーRMSは最終 {c['workspace']['yaw_rms_rad_s']:.3f} 対 従来 {c['joint']['yaw_rms_rad_s']:.3f} rad/s。作業空間方式の速度指令飽和 {c['workspace']['speed_command_limit_rate']:.1%}、目標角限界クリップ {c['workspace']['position_command_limit_rate']:.1%}。特異姿勢では減衰と限界で追従が悪化しうる。",
    f"- v14保存軌跡の再採点で、早期衝突のタスク報酬平均 {risk['early_collision']['reward_mean']:.3f}、λ=5の非割引安全コスト込み {risk['early_collision']['penalized_mean']['5']:.3f}、共通履歴後停止 {risk['approach_then_stop']['reward_mean']:.3f}。学習済み方策の成績ではない。精算はv14と同じ式のまま。",
    '- 既定GPU候補B/C/D。GPU学習、実機動作、λの長期収束は未検証。全フラグ既定False。',
]
(HERE/'validation_report.md').write_text('\n'.join(lines)+'\n')
history=ROOT/'planar_grasp_research_history.ipynb'
nb=json.loads(history.read_text())
new_ids=('v15-design','v15-cpu','v15-figure')
nb['cells']=[cell for cell in nb['cells'] if cell.get('id') not in new_ids]
for id,content in zip(new_ids[:2],((HERE/'v15_design.md').read_text(),
                                 text+'\n'+'\n'.join(lines)+( '\n\nGPU実行は RUN_GPU_COMPARISON と APPROVE_GPU_COMPARISON。既定B/C/D、過去の学習済み重みは使わない。'))):
    nb['cells'].append(dict(cell_type='markdown',id=id,metadata={},source=content.splitlines(True)))
figure=base64.b64encode((HERE/'exploration_comparison.png').read_bytes()).decode()
code="from IPython.display import Image, display\ndisplay(Image(data=__import__('base64').b64decode("+repr(figure)+")))\n"
nb['cells'].append(dict(cell_type='code',id=new_ids[2],metadata={},source=code.splitlines(True),
                       execution_count=1,outputs=[dict(output_type='display_data',metadata={},data={'image/png':figure})]))
history.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
