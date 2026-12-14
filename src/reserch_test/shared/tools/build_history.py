"""Build an offline, CPU-only record from locally preserved evidence."""
import base64, html, json, re
from pathlib import Path
root=Path(__file__).resolve().parents[2]
def read(path):
    return json.loads(path.read_text())
cells=[]
def cell(kind,source,output=None):
    entry=dict(cell_type=kind,id=f'history-{len(cells)}',metadata={},source=source.splitlines(True))
    if kind=='code': entry.update(execution_count=1,outputs=output or [])
    cells.append(entry)
def md(source): cell('markdown',source)
md('''# 移動把持・搬送の研究記録
走行中に対象物を取り去り、保持したまま目標円に運ぶ。全身を単一PPOで直接制御する方式を独立の比較手法として整える。オンライン経路生成は将来の別手法。成功指標は衝突低下だけでなく移動速度、把持、搬送も見る。

## 実験の読み方
CPU固定軌道は同一行動を再採点する試験。GPU学習後の決定論的評価は方策が実際に獲得した動作を測る。報酬が異なる条件の絶対リターンをタスク成功率として比較しない。N/Aは未取得。
''')
config=read(root/'reward_redesign_v10/config.json')
md('''## 環境と終了判定
平面差動二輪、3アーム指令、センサ連動グリッパ。走行・旋回＋3アーム指令が5次元。台車・アームの速度加速度に上限があり、アーム軌道をC2かつ全区間認証する。指の掃引貫通と車体衝突は既存幾何で強制終了。通常Aは初期台車姿勢をランダム化。幾何拘束による保持は慣性滑りの実機モデルではない。
現行は90観測、制御0.1秒、物理0.02秒、最大45秒。最低把持速度0.2 m/s。目標(1.5,−2.0) m、半径0.15 m、保持したまま到達すれば完了。配置・開放・停止を要求した旧系はタスクが異なる。

| 観測 | 模擬と用途 | 実機の代替 |
|---|---|---|
| 自己位置・姿勢 | 台車状態、対象物と目標の座標変換 | FAST-LIO等 |
| 並進・角速度 | 台車運動、移動把持の判定 | オドメトリ・IMU |
| 関節位置・速度 | 順運動学、アーム動作 | エンコーダ |
| 開口幅 | センサ保持推定 | グリッパ位置センサ |
| 対象物・目標の既知座標 | 相対位置、搬送進捗 | 既知座標・指令座標 |
| LiDAR | 36方向のレンジ、車体外形からの余裕 | LiDAR |
| 先端・奥のIR | 光路遮断、閉鎖・保持推定 | 2本のIR遮断センサ |
| 手首カメラ | 視野・遮蔽・透視投影、横位置、平面の縦位置0 | YOLOの検出と画像内中心 |
| 履歴 | 前回指令、検出時間、距離記録 | センサ計算値のメモリ |

物理の保持真値や貫通は衝突・物理処理と評価に用いる。通常の方策・報酬は自己位置・既知の目標・模擬センサを参照する。カメラは中心点モデルなので部分遮蔽の検出は実画像と異なる。
''')
diagram='<svg xmlns="http://www.w3.org/2000/svg" width="720" height="230" viewBox="0 0 720 230"><rect x="270" y="29" width="148" height="59" fill="#e8b98a"/><circle cx="315" cy="91" r="7" fill="red"/><rect x="71" y="122" width="94" height="52" rx="8" fill="#54a4c9"/><rect x="79" y="115" width="68" height="13" fill="#39434e"/><rect x="79" y="168" width="68" height="13" fill="#39434e"/><path d="M125 144 L185 102 L268 116 L298 93" stroke="#395169" fill="none" stroke-width="6"/><path d="M293 98 l15 -12 M299 102 l15 -12" stroke="#28794b" stroke-width="3"/><path d="M80 203 H500" stroke="#315789" stroke-width="2" stroke-dasharray="6,4"/><circle cx="573" cy="173" r="26" fill="none" stroke="#843ab0" stroke-width="2"/><text x="53" y="109">差動2輪</text><text x="183" y="90">アーム</text><text x="309" y="21">取得机と物体</text><text x="535" y="136">搬送目標円</text><text x="278" y="220">走行中に把持し、保持したまま搬送</text></svg>'
cell('code','from IPython.display import SVG,display\ndisplay(SVG('+repr(diagram)+'))',[dict(output_type='display_data',data={'image/svg+xml':diagram},metadata={})])
for file in ('reward_redesign_v1/sensors.png','reward_redesign_v1/grasp_region.png','reward_redesign_v9/gripper_object_distribution.png','reward_redesign_v10/progress_timeseries.png','reward_redesign_v11/figures/distance_reward_timeseries.png'):
    p=root/file
    if p.exists():
        data=base64.b64encode(p.read_bytes()).decode()
        cell('code',f"from IPython.display import Image, display\ndisplay(Image(data=__import__('base64').b64decode({data!r})))",
             [dict(output_type='display_data',data={'image/png':data},metadata={})])
        md('原資料 `'+file+'`')
md('''## 初期実験からカリキュラム廃止まで
移動把持専用の成功事例は `planar_grasp_reproduction/results/` に保存。二机の搬送・配置への拡張では把持の獲得と長い帰結が重なった。単一PPOの通常Aと把持済みB/C混合、独立評価、Optunaおよび穏やかなPPO更新を試した。穏やかな更新だけでは習得した把持率を維持できなかった。成功軌道の把持直前snapshotを、軌道単位の学習・評価分離で抽出し、固定配分から適応型・残りstepの細分化へ進んだ。容易な状態で成功数が増えても通常Aへ汎化せず、通常Aのみの報酬設計に移った。

追跡先は `planar_grasp_colab_multi_gpu.ipynb`、`planar_grasp_colab_transport.ipynb`、配置用単一PPO v1〜v5、`pickup_stability_analysis/` と日時付き `single_ppo_curriculum*`。段階別と元初期状態を同じ成功率として扱わない。
''')
early=[]
for mode in ('comparison20','independent100'):
    path=root/'planar_grasp_reproduction'/'results'/mode/'summary.json'
    if path.exists():
        result=read(path)
        early.append({k:result.get(k) for k in ('episodes','episode_seeds','seed','success_rate','collision_rate',
                      'mean_grasp_speed_m_s','gripper_contact_rule','policy')} | {'source':path.relative_to(root).as_posix()})
if early:
    md('### 移動把持のみの再現結果\n'+
       '\n'.join(f"- {r['episodes']}試行の成功率 {r['success_rate']:.0%}、把持速度 {r['mean_grasp_speed_m_s']:.3f} m/s。"
                 + f"初期評価seed {r['seed']}。入力記録 `{r['source']}`。" for r in early)+
       '\n\n即時の幾何把持を使う旧系であり、搬送やv11のセンサ保持成功率と共通の指標ではない。')
    cell('code','EARLY='+repr(early))
for path in ('pickup_stability_analysis/pickup_failure_analysis.md','single_ppo_curriculum_v5/v4_analysis.md'):
    p=root/path
    if p.exists():
        md(f'<details><summary>初期学習の分析資料 {path}</summary>\n\n'+p.read_text()+'\n\n</details>')
changes=[
('配置までの長いタスク、真値保持への依存','センサ推定で搬送に簡略化。PBRS $γΦ(s′)-Φ(s)$ と従来対照、カメラ・LiDAR・IRを評価。'),
('単一IRの保持見逃し、終端PBRSで差が消える','先端・奥の2本IR。符号付き距離差 $w(d_{prev}-d)$ と新記録制限。'),
('45秒近い停止、遠距離で弱い信号','飽和しない実距離差、アーム根元の到達距離外の誤差、停滞費用。'),
('停止削減と衝突増加','法線方向の運動リスクと移動中EE接近を検討。平行高速を保つ仮説。'),
('障害物向きの台車接近、回避未獲得','台車係数5/2.5/0、LiDARによる予測軌道のクリアランス。'),
('接近報酬・時間費用・割引の相殺','γ=.99/.995/.999、失敗時進捗取消、時間費用を成功時ボーナスへ置換。'),
('静止中にも大きな費用','停滞を撤廃、既存クリアランスの0/25%、静的費用なしの接近法線型。'),
('台車報酬の必要性、法線費用で低速化','台車係数0を対照化。危険度の新記録増分への費用、選定0.07 m・係数2。'),
('EE最近接で対象物が側方','把持範囲の距離、危険時正進捗の支払係数。ゲートは範囲0.07/0.12を検証。'),
('回避後の未払い回復、探索の負報酬','距離2種類×Record-signed・Signed-difference・Record-positive。係数6。符号差分の長滞留往復で割引利得を確認しGPU選定から除外。')]
metrics={'衝突率':'body_collision_rate','貫通率':'finger_penetration_rate','範囲外':'out_of_bounds_rate','時間切れ':'timeout_rate','速度':'mean_drive_m_s_mean','停止秒':'stopped_seconds_mean','EE距離':'minimum_ee_m_mean','把持範囲距離':'minimum_grasp_distance_m_mean','到達半径':'region_reached_mean','カメラ':'camera_detected_ever_mean','進入':'ever_normal_entry_mean','IR':'ir_detected_ever_mean','移動把持':'normal_pickup_rate','真値把持':'truth_pickup_rate','搬送':'truth_success_rate','把持速度':'grasp_speed_mean_m_s'}
data=[]
result_roots=(root,root/'archive'/'experiment_results',root/'archive'/'experiment_results'/'legacy_runs')
paths={curve.resolve() for location in result_roots
       for curve in location.glob('reward_redesign_v[0-9]*_20*/**/learning_curve.json')}
for p in sorted(paths):
    v=int(re.search(r'reward_redesign_v(\d+)_',p.relative_to(root).as_posix())[1])
    if v>10:continue
    try: curve=read(p)
    except (ValueError,OSError): continue
    proto=p.with_name('protocol.json')
    protocol=read(proto) if proto.exists() else {}
    rollout_path=p.with_name('transport_rollouts.jsonl')
    rollout_rows=[json.loads(line) for line in rollout_path.read_text().splitlines() if line] if rollout_path.exists() else []
    for item in curve if isinstance(curve,list) else ():
        ev=item.get('independent_evaluation',{}).get('original_start',{})
        m=ev.get('metrics',{})
        if not m:continue
        row={label:m.get(key) for label,key in metrics.items()}
        for metric in ('approx_kl','clip_fraction','value_loss','explained_variance'):
            row[metric]=item.get('ppo_update_metrics',{}).get('metrics',{}).get('train/'+metric)
        for component in ('ee','base','terminal','time','obstacle_entry'):
            row['reward_'+component]=(m.get('episode_reward_component_mean') or {}).get(component)
        row.update(version=v,condition=p.parent.name,source=p.relative_to(root).as_posix(),
                   transitions=item.get('training_timesteps'),seed=protocol.get('seed'),
                   evaluation_seeds=protocol.get('selection_seeds'),n=m.get('episodes'),
                   obs=protocol.get('observation_semantics',{}).get('dimension'),actions=5 if protocol.get('robots')==64 else None,
                   updates=(item.get('training_timesteps')//(protocol['robots']*protocol['rollout_steps_per_robot'])
                            if protocol.get('robots') and protocol.get('rollout_steps_per_robot') and item.get('training_timesteps') else None),
                   sensor_capture_events=(sum(u.get('sensor_capture_events',0) for u in rollout_rows
                                             if u.get('steps',0)<=item.get('training_timesteps',0))
                                         if rollout_rows else None),
                   seconds=item.get('elapsed_training_wall_seconds'),
                   ppo=item.get('ppo_update_metrics',{}).get('metrics'),
                   reward_components=m.get('episode_reward_component_mean'),
                   rollout_counts=item.get('normal_evaluation_counts'))
        data.append(row)
for i,(problem,change) in enumerate(changes,1):
    p=root/f'reward_redesign_v{i}'
    records=[r for r in data if r['version']==i]
    report=p/'validation_report.md'
    # Keep version-specific numerical details and caveats locally in the notebook.
    body=report.read_text() if report.exists() else 'CPU検証資料はN/A。'
    design=p/'reward_design.md'
    formulas=design.read_text() if design.exists() else ''
    md(f'## 報酬再設計 v{i}\n**出発点** {problem}\n\n**仮説と実装** {change}\n\n'
       f'追跡用GPU/評価記録 {len(records)}点。数字と条件は横断表。\n\n'
       f'<details><summary>実装式・係数・CPU/GPU検証の原資料</summary>\n\n{formulas}\n\n{body}\n\n</details>')
for v in range(1,11):
    if not any(row['version']==v for row in data):
        data.append(dict(version=v,condition='N/A',source=f'reward_redesign_v{v}/validation_report.md'))
data.sort(key=lambda row:(row['version'],row.get('source',''),row.get('transitions') or 0))
summary_code="""import json
from html import escape
from IPython.display import HTML, SVG,display
DATA=json.loads(PAYLOAD)
cols=['version','condition','transitions','updates','obs','actions','seed','n','sensor_capture_events','seconds','evaluation_seeds','source']+METRICS
def fmt(v):
    if v is None:return 'N/A'
    return f'{v:.4g}' if isinstance(v,float) else escape(str(v))
table='<table><tr>'+''.join('<th>'+x+'</th>' for x in cols)+'</tr>'+''.join(
    '<tr>'+''.join('<td>'+fmt(r.get(x))+'</td>' for x in cols)+'</tr>' for r in DATA)+'</table>'
display(HTML(table))
def plot(x,y):
    values=[(float(d[x]),float(d[y]),d['version']) for d in DATA if isinstance(d.get(x),(int,float)) and isinstance(d.get(y),(int,float))]
    if not values:return
    a=max(v[0] for v in values) or 1
    lower=min(0,min(v[1] for v in values))
    b=max(v[1] for v in values)
    span=(b-lower) or 1
    dots=''.join(f'<circle cx="{48+474*u/a:.2f}" cy="{206-155*(v-lower)/span:.2f}" r="3" fill="#276eb3"><title>v{k}: {u:g}, {v:g}</title></circle>' for u,v,k in values)
    display(SVG(f'<svg xmlns="http://www.w3.org/2000/svg" width="555" height="235"><text x="14" y="22">{escape(y)} × {escape(x)}</text><path d="M48 45 V206 H529" fill="none" stroke="black"/><text x="5" y="53">{b:.2g}</text><text x="482" y="228">{a:.2g}</text>{dots}</svg>'))
for y in ('衝突率','速度','EE距離','到達半径','移動把持','搬送'):
    plot('version',y)
    plot('transitions',y)
plot('速度','衝突率')
plot('EE距離','衝突率')
for name in ('sensor_capture_events','approx_kl','clip_fraction','value_loss','explained_variance','reward_ee','reward_base','reward_terminal','reward_time','reward_obstacle_entry'):
    plot('version',name)
"""
code='PAYLOAD='+repr(json.dumps(data,ensure_ascii=False))+'\nMETRICS='+repr(list(metrics))+'\n'+summary_code
md('## 横断比較\n各条件の評価点を収録。欠測はN/A。点にカーソルを置くと数値を表示。更新欄は保存された遷移数÷rollout容量。')
outputs=[]
def capture(value):
    mime,body=('text/html',value.data) if type(value).__name__=='HTML' else ('image/svg+xml',value.data)
    outputs.append(dict(output_type='display_data',data={mime:body},metadata={}))
# The generator captures the same output the portable code produces.
exec(code.replace('from IPython.display import HTML, SVG,display','from IPython.display import HTML, SVG\ndisplay=capture'),{'capture':capture})
cell('code',code,outputs)
md('''## 失敗事例と次の判断
停止・低速（v3、v9）、机へ直進・旋回中衝突（v4〜v8）、側方最近接（v8）、回避後の未払い回復（v9）、接近後の離脱（v10）を元の診断と照合する。把持後の停止・落下・逆方向移動は固定軌道の検証例を含む。学習済み方策で発生した成功・失敗とは区別する。静的費用の累積、重複報酬、探索の物理的な有効性は測った範囲の仮説であり、因果は未確定。

現在はEnd-to-Endを継続。将来のオンライン生成は別手法として比較する。
''')
p=root/'reward_redesign_v11/validation_report.md'
if p.exists():md('## v11 CPU検証と追記欄\n'+p.read_text()+'\n\n今後のGPU結果は実験IDとseedを付けてここへ追記。')
(root/'planar_grasp_research_history.ipynb').write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,
 metadata={'kernelspec':{'name':'python3','language':'python','display_name':'Python 3'}},cells=cells),ensure_ascii=False))
