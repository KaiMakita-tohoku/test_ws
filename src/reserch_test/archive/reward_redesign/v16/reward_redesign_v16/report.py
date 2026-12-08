"""Create the validation summary and append v15/v16 evidence to the research record."""
import base64
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def read(name):
    return json.loads((HERE/name).read_text())


data=read('exploration_validation.json')
actions=read('action_space_validation.json')
benchmark=read('solver_benchmark.json')
kin=read('kinematics_validation.json')
smoke=read('cpu_smoke.json')
multi=read('multi_update.json')
ppo=read('ppo_integration.json')
assert len(smoke)==4 and len({r['initial'] for r in smoke.values()})==1
assert all(r['steps']==128 and r['epochs']==3 for r in smoke.values())
assert len(data['modes'])==4 and all(v['full']['n']==v['full']['completed']==40 for v in data['modes'].values())
assert set(data['branches'])=={'far','reach','ee030','ee015','ee010','front','side','pre_entry','post_grasp'}
assert all(len(set(r['hashes']))==1 for r in data['branches'].values())
assert all(len(r['updates'])==4 for r in multi.values())

table=['| 条件 | 完了 | 衝突 / 貫通 / 範囲外 | 最小EE平均 m | 30 / 15 / 10 cm | 台車およびEE速度 m/s | C2投影・拒否 | 正常進入 |',
       '|---|---:|---|---:|---|---|---:|---:|']
for name,r in data['modes'].items():
    f=r['full']
    counts=[f['reasons'].get(k,0) for k in ('body_collision','finger_penetration','out_of_bounds')]
    table.append(f"| {name} | {f['completed']} | {counts} | {f['ee_min']:.3f} | {f['eecm_counts']} | "
                 f"{f['mean_base_speed']:.3f} / {f['local_ee_velocity_mean']:.3f} | {f['projection_rate']:.1%} | {f['entry']:.1%} |")
fork=['| 初期種別 | 実進入が観測された試行数 A/B/C/D |',
      '|---|---|']
for key,case in data['branches'].items():
    fork.append(f"| {key} | {[round(v['entry']*v['n']) for v in case['statistics'].values()]} / 各6 |")
explore="""# v16 CPU探索
gSDE・4 step、通常A共通20 seed×2の4条件。報酬・初期Actorのハッシュを共通化した。0.5・1・2・5秒のprefixは終了済み以降の行を補間せず、実終端と分けて集計した。独立ガウスへの変更は行っていない。

"""+"\n".join(table)+"""

全試行で正常進入・移動把持・搬送は生じなかった。B/Dは投影率を低下させたが、EE速度の低下を伴う。Dの平均最接近距離もCより大きい。初期探索からv16の把持改善は確認できていない。B/DのGPU比較は、これらが学習後も残るかを測るもの。

## 診断用の同一開始状態
保存成功軌跡を通常Aのseedから同じ指令列で再生し、4方式に分岐した。C2とセンサー・報酬履歴は再生中に再構成され、分岐直前の物理状態列ハッシュが一致した。v12〜v15の近接イベント窓には開始時の内部状態または全行動列がないため、元の学習イベントからの正確な分岐はN/A。各行は25 step上限、6試行。post_graspは把持済みの開始状態なので、既に成立していた進入を新規把持の獲得数として扱わない。

"""+"\n".join(fork)+"""

カテゴリー間で同じ再生経路・開始状態を共有する場合があり、独立な状態数として合計しない。GPU学習は通常Aから開始し、この行動列や状態を用いない。
"""
(HERE/'exploration_analysis.md').write_text(explore)
a,b,c,d=(actions[k] for k in ('angle','joint_rate','dls','qp'))
lines=[
'# v16 検証結果','',
f"- FK・高さ拘束照合 {kin['samples']}姿勢。縮約Jacobian最大誤差 {kin['jacobian_max_error']:.2g}、従属肘勾配最大誤差 {kin['dependent_derivative_max_error']:.2g}。",
'- QPの境界なしDLS一致、数値的特異状態、実行不可能判定、C2接続の連続性、認証済みフォールバックと二区間計画の保存・復元を検証。',
f"- 固定・移動台車の同一入力360以上のstep/条件。EE並進RMS A/B/C/D = {[round(x['ee_rms_m_s'],3) for x in (a,b,c,d)]} m/s。投影・拒否率 {[round(x['projection_rate']*100,1) for x in (a,b,c,d)]}%。B/Dの認証フォールバック {b['fallback_rate']:.1%}/{d['fallback_rate']:.1%}。制約越えは観測しなかった。",
f"- Dの速度指令修正率 {d['saturated']:.1%}、Cの旧DLS速度飽和率 {c['saturated']:.1%}。両者は速度と目標角の定義が一部異なる。Dは誤差の小さいスケールを選んだが、運動量低下とフォールバックは残る。",
f"- 64レーンCPUのQP/FK一括計測 平均 {benchmark['mean_ms']:.2f} ms、p95 {benchmark['p95_ms']:.2f} ms、最大 {benchmark['max_ms']:.2f} ms。初期姿勢サンプル収束 {benchmark['solver_convergence']:.1%}、実行不能 {benchmark['infeasible']:.1%}、異常 {benchmark['numerical_fault']:.1%}。実環境 {benchmark['environment_transitions_per_second']:.1f}遷移/s。GPU速度未測定、B/DのC2は引き続きCPU。",
'- 4条件各128遷移の短縮PPOと共通初期重み。B/Dは各1,024遷移・4回のReward/Cost Criticとλ更新。アーカイブの設定照合とA/CのCPU更新後ハッシュ一致。',
f"- SB3バッファの生サンプルで計算した初回確率比誤差 {ppo['actor_ratio_max_error']:.2g}、gSDE更新step 0/4を確認。両Critic・両Optimizer・λを保存/復帰。",
'- 既存回帰48件合格。v16のGPU学習・実機検証は未実行。既定GPU候補B/D。衝突率だけが下がる場合と停止・周回による低減を区別する。DのEE低速化が残るため、性能改善候補というより比較因子として評価する。',
]
(HERE/'validation_report.md').write_text('\n'.join(lines)+'\n')

history=ROOT/'planar_grasp_research_history.ipynb'
nb=json.loads(history.read_text())
ids=('v16-v15-results','v16-grasp-cases','v16-design','v16-cpu','v16-figures')
nb['cells']=[cell for cell in nb['cells'] if cell.get('id') not in ids]
texts=((HERE/'v15_gpu_analysis.md').read_text(),(HERE/'v15_grasp_event_analysis.md').read_text(),
       '\n\n'.join((HERE/name).read_text() for name in ('v16_design.md','joint_velocity_control_design.md','constrained_differential_ik_design.md')),
       explore+'\n'+'\n'.join(lines)+'\n\nColabで RUN_GPU_COMPARISON と APPROVE_GPU_COMPARISON。既定B/D、同一GPUで対照も揃える場合はA/Cを追加。')
for key,text in zip(ids[:4],texts):
    nb['cells'].append(dict(cell_type='markdown',id=key,metadata={},source=text.splitlines(True)))
images=['v15_gpu_comparison.png','v15_grasp_trajectories.png','adapter_comparison.png','exploration_comparison.png']
payload=[base64.b64encode((HERE/name).read_bytes()).decode() for name in images]
source="from IPython.display import Image, display\nimport base64\nfor data in "+repr(payload)+": display(Image(data=base64.b64decode(data)))\n"
nb['cells'].append(dict(cell_type='code',id=ids[4],metadata={},execution_count=1,source=source.splitlines(True),
    outputs=[dict(output_type='display_data',metadata={},data={'image/png':item}) for item in payload]))
history.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
