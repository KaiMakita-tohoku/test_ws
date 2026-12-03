# 現行開発：単一PPOによる全身協調

中心タスクは[B1/B2：車体＋アームの同時制御](whole_body/README.md)です。
学習CLIの既定設定はB1。以下のT1/T2は既存資産として保持し、明示configで利用できます。

## 保持しているT1・T2：ライン合流と非停止通過

T1/T2は既存のURDF由来車体・左右タイヤ、差動二輪、掃引サンプリング/SAT衝突判定を再利用します。
アーム・グリッパ・スライドは固定。元デモ・FK/IK・規則軌道・CSV・再生も保持しています。
物理的把持、接触力、転倒、車輪スリップ、アーム衝突は再現しません。

## 構成

`passage_config.py` / `passage_core.py`がT1/T2固有の設定・計算。
`passage_view.py`は描画専用、`passage_tools.py`は小規模baselineと共通評価のadapter。
既存のGym adapter、train_ppo、evaluate_policy、export_trajectory、Trajectoryを使用します。
旧Task1の分岐をPassageCoreへ継承していません。履歴の互換入口はアーカイブ実装へ転送します。

## 座標と観測

line_pose=(world_x,world_y,yaw)の原点と方向を設定。
`R(yaw).T @ (base_link_xy-line_origin)`の第1成分がs、第2成分がe_y。
e_theta=wrap(base_yaw-line_yaw)。正のs方向が前進方向です。
pass_sで通過断面を指定。line_poseのYawを変更する場合は机・物体の配置も設定で整合させます。

44次元 float32、生SI単位：

|index|成分|
|---|---|
|0|pass_s−s（通過断面までの符号付き距離）|
|1|e_y|
|2/3|sin(e_theta), cos(e_theta)|
|4/5|実並進速度・実角速度|
|6/7|直前の正規化行動|
|8～43|LiDAR36方向、0°前方から反時計回り10°刻み、未検出5 m|

T1でも共通ランドマークとして断面距離を観測しますが、その地点への到達は成功条件ではありません。
重複した目標相対座標や机中心の真値は入力しません。
T1/T2の観測名・意味は一致し、相互の重み初期化が可能。
旧Task1の44次元とは意味が異なるため読み込みを拒否します。次元一致だけでは互換とみなしません。

## 行動と運動

Box[-1,1]²。v_target=(a_v+1)*0.6/2、omega_target=a_omega*1.2。
既存と同じ制御周期0.1秒、各更新で速度差を±0.08 m/s、角速度差を±0.2 rad/sに制限。
その適用速度を区間保持する離散slew limiterで、連続加速物理ではありません。
vは車軸中央の速度、CSVの位置はオフセットを含むbase_link。

## 初期条件と成功

T1既定：s∈[-1.5,-0.7] m、e_y∈[-0.45,0.45] mかつ|e_y|≥0.18、Yaw±60°、停止開始。
すでに位置/Yawが合っている幾何配置を棄却し、初期速度0だけで見かけ上難しくすることを避けます。
成功は|e_y|<0.10、|e_theta|<10°、v≥0.15の同時成立。

T2既定：断面の0.5～1.5 m手前、e_y±0.05 m、Yaw±5°、初速0～0.3 m/s。
最初の前進横断 s_old<pass_s≤s_newで一回だけ判定。
既存drive.predictによる円弧を二分探索し、通過時刻・位置・Yawを求めます。
速度はその区間で保持された適用速度を使用し、前回速度との線形補間は行いません。
成功は|e_y|<0.10、|e_theta|<10°、v_pass≥0.35。
最低速度0.35は、未学習平均行動が出す約0.30 m/sだけで成功することを避けた値です。設定可能。
v_maxと加速距離の必要条件を設定/reset時に検査しますが、任意の旋回・障害物経路の実行可能性を証明するものではありません。

T2の通過は成功・不成功とも終了し、戻って再通過はできません。
イベントが制御区間途中ならイベント時刻で軌道を切り、そこまで衝突判定します。
制御区間の初めに0.1秒分のslew制限を適用してから保持する既存仕様は維持します。
T1成功・T2通過・衝突・領域逸脱はterminated、時間切れだけtruncated。
衝突は成功より優先。判定は本体・左右タイヤの既存輪郭を使用し、キャスタは元モデル同様含みません。

## 報酬

各係数はJSONのrewardsから変更可能。全成分をinfo、評価trace、TensorBoardへ個別記録。

- lateral_progress：5*(|e_old|−|e_new|)
- yaw_progress：cos(e_theta_new)−cos(e_theta_old)
- longitudinal_progress：2*(s_new−s_old)。T1は整列gateを掛け、T2は符号付き進行を使用。
- lateral_tracking：−e_y²*dt
- yaw_tracking：−0.5*(1−cos(e_theta))*dt
- speed：gate*(1−((v−0.35)/0.35)²)*dt
- time：−0.1*dt
- success：+20、collision：−20、pass_failure/out_of_bounds：−10

gate=exp(−(e_y/0.25)²)*max(cos(e_theta),0)²。
停止時の速度報酬は0で、時間ペナルティが残ります。未整列時に高速だけを強制しません。
単純な距離到達報酬ではなくs進捗で通過を促します。
有限領域はs_bounds、maximum_lateralで指定。T1には通過点での停止報酬はありません。
この報酬でのPPO学習成立は未確認です。

## 学習（自動実行しない）

ワークスペース `C:\Users\m-kai\OneDrive\Documents\python` で実行。

```powershell
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/t1.json --output runs/t1_run --total-timesteps 200000 --check-env
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/t2.json --output runs/t2_run --total-timesteps 200000 --check-env
```

T1からT2への重みだけの初期化（optimizerは新規）：

```powershell
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/t2.json --warm-start runs/t1_run/final_model.zip --weights-only --output runs/t2_from_t1_run --total-timesteps 200000
```

出力先は新規。観測名・行動スケーリングが違うモデルは拒否します。
train_ppoのCLI既定は現在B1です。T1/T2は上記の明示configを指定します。PythonのEnvConfigやload_config(None)は旧互換性のため従来どおりです。
既存のTensorBoard、checkpoint、平均評価報酬bestを再利用します。bestとfinalは別です。
旧実験用のposition-probes/selection-statesオプションはT1/T2向けには使用しません。

## 学習前の短いbaseline

```powershell
python -m reserch_test.rl.passage_tools --config reserch_test/rl/experiments/t1.json --output-dir runs/t1_baseline_new --episodes 3
python -m reserch_test.rl.passage_tools --config reserch_test/rl/experiments/t2.json --output-dir runs/t2_baseline_new --episodes 3
```

今回各3試行：未学習決定的はT1/T2とも0/3、未学習確率的はT1=0/3・T2=1/3、規則制御は両方3/3。
少数の動作確認であり一般化した成功率ではありません。T2未学習決定的は主に速度条件で失敗。
規則制御は解ける配置の確認用であり、障害物回避を保証するplannerではありません。

## 評価と可視化

```powershell
python -m reserch_test.rl.evaluate_policy --model runs/t1_run/final_model.zip --episodes 20 --output runs/t1_eval.json --episodes-csv runs/t1_episodes.csv --plot runs/t1_paths.png --plot-max-episodes 3 --terminal-plot runs/t1_trace.png --terminal-csv-dir runs/t1_traces
python -m reserch_test.rl.evaluate_policy --model runs/t2_run/final_model.zip --episodes 20 --output runs/t2_eval.json --episodes-csv runs/t2_episodes.csv --plot runs/t2_paths.png --plot-max-episodes 3 --terminal-plot runs/t2_trace.png --terminal-csv-dir runs/t2_traces
```

seed既定1000。baselineと同じseedを使い、同じ初期状態で比較可能。
成功・衝突・時間切れ・通過失敗、横/Yaw誤差、速度/角速度、実停止時間率、時間・軌道長を保存。
T2は通過時刻・速度・横/Yaw誤差・失敗理由position/yaw/speedを各エピソードに保存。
全時系列はJSONのpassage_time_seriesとtrace CSV。断面までの距離も記録。
成功例と失敗例を優先して軌道図へ選び、机・物体・ライン・断面・車体Yawを同図に表示。
描画なしの学習/計算ではMatplotlibを呼びません。Gym renderはhuman/rgb_array対応。

## CSVと再生

```powershell
python -m reserch_test.rl.export_trajectory --model runs/t2_run/final_model.zip --output runs/t2_policy.csv
python reserch_test/trajectory_environment.py replay runs/t2_policy.csv
```

列は t,x,y,yaw,v,omega、SI単位m/s/rad。時刻は厳密増加、Yawは連続値。
行iの速度は[t_i,t_i+1)で保持。既存互換のため最終行v/omega=0は終端マーカーであり、停止動作ではありません。
下位制御は終端マーカーを停止指令として使わず、T2のpass_event.speed_m_s等を参照してください。
通過時刻・通過速度・通過姿勢・失敗理由をCSV先頭JSONメタデータのpass_eventへ保存。
初期実速度はpassage_trace先頭行に保存。固定アームと保存LiDAR点群による既存再生に対応。

## テスト

```powershell
$env:PYTHONPATH = "$PWD;$PWD\reserch_test"
python -m unittest discover -s reserch_test -p 'test_*.py'
```

初期化・座標回転・速度条件・衝突優先・時間切れ・領域外、T2境界/円弧通過時刻/一回判定、
報酬符号、加速度制限、Gym checker、T1→T2重み転移、旧モデル拒否、共通CLI/CSVを検証します。
