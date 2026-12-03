# 関節位置指令PPO＋手先カメラ：Stage 1 / Stage 2

## 実装結果

新方式は絶対関節位置を出力し、専用のオンライン関節軌道生成器から既存FKへ接続する。IK・Pose投影を呼ばない。旧EE目標方式、投影方式、B1/B2設定・モデル・評価結果は保持した。

| | Stage 1 | Stage 2 |
|---|---|---|
| 目的 | 車体固定の幾何学的把持 | 車体＋アームの非停止幾何学的把持 |
| Actor | 56→64→64→5 | 96→64→64→7 |
| 行動 | q1…q5の絶対目標 | v, omega, q1…q5の絶対目標 |
| 車体 | 位置・Yaw固定、速度0 | 既存差動二輪、前進0〜0.6 m/s、角速度±1.2 rad/s |
| 車体加速度 | 動かさない | 0.8 m/s²、2 rad/s²、制御周期0.1 s |
| 関節更新 | 0.02 s | 0.02 s |
| 成功の速度条件 | なし | 把持時0.2 m/s以上（設定可能） |

単一MLP Actorを使用し、Stage 2でも車体用・アーム用Actorを分けない。Criticは別のMLP。共有のPPO学習CLI、TensorBoard、チェックポイント、最良平均報酬モデル保存を再利用した。最良平均報酬モデルが最良成功率モデルである保証はないので評価結果も確認する。

**PPO学習は実行していない。** Stage 1は既知の一定関節目標によるスモークで0.74秒の幾何学的把持成功を確認した。これはPPOの学習成功でも物理的把持成功でもない。Stage 2は0.5秒の移動・衝突／観測API確認まで。

## 関節指令と運動学

行動はすべてBox(-1,1)、float32。各関節について次の式で絶対位置へ変換する。

```text
q_target = q_lower + (clip(a,-1,1)+1) * (q_upper-q_lower)/2
```

URDFの関節軸・リンク変換・実関節制限を既存ArmModelから取得する。現行URDFは5関節ともcontinuousで有限な角度・速度・加速度のハードウェア制限を定義していない。したがって±3.14159 rad、1 rad/s、2 rad/s²は明示的な**運用上の仮設定**であり、実機仕様ではない。設定を変更でき、URDFに有限制限がある場合はその範囲との共通部分を使う。

`JointReference`は離散時間の制動余裕を含む位置追従を行い、位置・速度・加速度を制限する。目標は毎0.1秒変化してよい。小さな誤差は、到達に必要な速度・加速度と次サンプルでの停止可能性を確認した場合だけ捕捉する。単純な一次遅れや無条件の位置スナップではない。速度と位置積分の整合性もテストしている。位置目標が急変した際は制限内で減速するため、目標の即時追従は保証しない。ジャーク制限はない。

新方式ではEE高さ・Rollを固定する制御は行わず、関節から得る実FK姿勢で接近・姿勢整合・把持を判定する。継承した設定の`ee_*`、`ik_*`、Pose投影関連項目は旧方式の互換性用で、新方式の制御には使わない。

## 初期状態・把持成立

Stage 1の既定配置：

- 固定車体Pose：(0.025, -0.685, 0) [m, m, rad]、速度0。
- 机中心：(0.15, 0)、寸法1.0×0.6 m、天板高さ0.75 m。
- 物体中心：(0.15, -0.275, 0.78) m、寸法0.04×0.04×0.06 m、Yaw π/2。
- 初期関節角：約(0.30033, 1.61061, 1.64493, -1.57028, 0.03432) rad。
- 最大時間8秒。初期状態では指間検知せず、停止しただけでは成功しない。

Stage 2は同じ机・物体に対し車体を前方から接近させ、位置・Yawに小さなばらつきを持たせる。走行ラインや車体目標Poseは与えない。初期分布、物体・机、制限時間は設定で変更できる。

既存のOPEN→CLOSING→HOLD/FAILED状態機械をそのまま使用。物体OBBと指間領域の交差で検知し、閉鎖中も関節・車体は更新を継続する。閉鎖時間0.35秒、途中で抜けた場合の失敗ラッチ、閉鎖時の物体全頂点の包含・侵入姿勢検査を維持。Stage 1は速度条件なし、Stage 2は速度条件と任意の直前速度履歴条件を加える。

車体／腕／グリッパーの机への衝突、把持不成立、走行域外などはterminated。時間切れだけtruncated。Stage 2では物体を通過し到達範囲外へ進んだ失敗も判定する。

机・車体・タイヤ占有形状、机の3D天板・脚、アームのカプセル近似、グリッパーの形状近似は既存コードを再利用。Stage 2ではLiDAR36方向・5 mを観測へ入力し、車体クリアランスと任意の既存安全監視も維持する。

## カメラ

カメラ取付は`Gripper_Base_Link`を基準とする。

- 位置：(-0.1, 0, 0) m。グリッパー原点から手前へ100 mm。
- 光軸：グリッパーの+X（把持侵入方向）。
- カメラ光学座標：+Xは画像右、+Yは画像下、+Zは前方。
- 既定の取付RPY：(-π/2, 0, -π/2)、回転はRz(Yaw)Ry(Pitch)Rx(Roll)。
- 既定画像640×480、水平画角60°、正方画素。これらはC270の実機校正値ではなく仮のシミュレーション値。

取付位置・姿勢、画像解像度、画角、fx/fy/cx/cy、near平面を設定可能。明示した内部パラメータを画角からの計算より優先する。

世界座標の物体OBBを`inverse(T_world_EE * T_EE_camera)`でカメラ座標へ変換し、ピンホール投影する。8頂点とnear平面を横切る12辺を考慮し、投影された凸包を画像境界でクリップする。単に中心点や外接矩形が画像と重なるかだけでは検出しない。完全背面・画角外は非検出。部分可視はクリップ後のバウンディングボックスを返す。

`CameraObservation`には検出、画角内／部分可視、bbox、中心u/v、正規化中心・寸法、カメラ座標の物体位置、時刻、データ源を記録する。中心は**見えているbboxの中心**で、3D中心の画像投影とは区別する。

PPO向けカメラベクトルは常に以下の5要素：

```text
[detected, 2*u/W-1, 2*v/H-1, bbox_width/W, bbox_height/H]
```

非検出時は5要素すべて0。必ず検出フラグと併用する。

### YOLOへの置換

`detection_from_bbox`で実画像のbboxから同じCameraObservationを生成できる。bboxは元画像解像度のxyxyで渡し、YOLOのletterbox／リサイズを事前に戻す。欠測・低信頼度・不正値・古い時刻は非検出へ変換する。

`JointPositionCore.camera_provider`へ`callable(now_s) -> CameraObservation`を注入可能。この検出器インターフェースには3D真値を渡さない。カメラ取付・可視化は従来どおり利用できる。

ただし、今回のPPOはカメラ特徴とは**別に物体の3D真値も観測する**。YOLOへ置き換えるだけで実機の3D物体姿勢推定が解決するわけではない。実機では別途姿勢・深度推定が必要。画像認識モデル、C270ドライバ、ROSノードは実装していない。

## 観測の定義

Stage 1は56次元float32。角度は関節範囲へ線形正規化、姿勢はsin/cos、位置は`position_scale=2 m`、物体寸法は`object_size_scale=0.1 m`で正規化する。位置などは有効域に応じて±1を超えることがあり、観測空間は無限境界を許すが、返却値はすべて有限とする。

| index（0始まり） | 内容 |
|---|---|
| 0–4 | 現在関節角 |
| 5–9 | 現在関節速度 / 上限 |
| 10–14 | PPOの絶対関節目標角 |
| 15–17 | EE現在位置、base_link座標 |
| 18–23 | EE Roll/Pitch/Yawのsin/cos |
| 24–28 | 前回の正規化関節行動 |
| 29–31 | 物体の車体相対位置（3D真値） |
| 32–34 | 物体のEE相対位置（3D真値） |
| 35–40 | 物体の車体相対Roll/Pitch/Yaw sin/cos |
| 41–43 | 物体寸法 |
| 44–48 | カメラ検出・画像中心・bbox寸法 |
| 49–52 | OPEN/CLOSING/HOLD/FAILED one-hot |
| 53–55 | 指間検知、閉鎖進行度、開口幅/最大幅 |

Stage 2は先頭56要素を共通化し、56–59に車体v/上限、omega/上限、前回車体行動2要素、60–95にLiDAR36距離/5 mを追加した96次元。

旧EE方式の114次元×6行動とは互換性がない。通常の`--warm-start`で異なるStageを読み込むとエラーにする。

## 報酬

`joint_rewards`で全係数を変更できる。Stage 1の既定値：

| 項目 | 係数 | 計算 |
|---|---:|---|
| reach | 8 | 把持中心と物体中心の距離減少 |
| alignment | 1 | グリッパー／物体のX/Z軸整合ポテンシャル差分 |
| insertion | 2 | 指間検知の初回イベント |
| grasp | 30 | 幾何学的把持成功イベント |
| collision | −30 | 車体・アーム・グリッパーの障害物衝突 |
| joint_limit | 0.1 | 運用限界近傍の二乗ペナルティ×dt |
| joint_motion | 0.01 | 正規化関節速度の二乗和×dt |
| time | 0.1 | 秒あたりペナルティ |
| camera_center | 0 | 検出時の画像中心ポテンシャル差分（任意に有効化） |
| failure | −5 | 閉鎖後把持失敗など |

Stage 1では車体の速度報酬・非停止成功条件を使わない。画像中心だけで成功しない。Stage 2では既存と同様の近接・安全マージン・把持付近の移動報酬を追加する。各成分をinfo、軌道メタデータ、TensorBoardへ保存。PPOのKL・Entropy・Value lossなどはSB3ログを使用する。

## Stage 1 → Stage 2重み移植

`--stage1-init`は通常のモデル再開とは異なり、新しいStage 2 PPOを作って重みを明示的に移植する。

- Actor/Critic入力層の共通56列をコピー。追加40列は0。
- 共通の隠れ層・Critic出力をコピー。
- Stage 1のアーム出力0–4をStage 2の出力2–6へコピー。
- アームのGaussian log_stdも対応づける。
- 車体2出力は新規初期値を維持。optimizerは新規。
- 関節範囲・正規化・カメラ・URDF・MLP構造などの整合を確認。不一致はエラー。
- 移植内容は新しいrunの`stage_transfer.json`へ保存。元モデルは上書きしない。

共通観測に対して移植直後のアーム平均出力が一致することをテストした。移動環境での成功や障害物回避の維持は保証しない。

## 実行コマンド

ワークスペース`C:\Users\m-kai\OneDrive\Documents\python`から実行する。以下の長時間学習はユーザーが実行する。

Stage 1：

```powershell
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/joint_stage1.json --output runs/joint_stage1_run --total-timesteps 200000 --check-env --save-initial-model
python -m reserch_test.rl.whole_body.joint_tools evaluate --model runs/joint_stage1_run/best/best_model.zip --episodes 20 --output-dir runs/joint_stage1_eval
python -m reserch_test.rl.whole_body.joint_tools replay runs/joint_stage1_eval/base_000.csv
```

決定的評価が既定。確率的評価は`--stochastic`を付け、別の出力先を指定する。

Stage 2を新規初期化から学習：

```powershell
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/joint_stage2.json --output runs/joint_stage2_fresh_run --total-timesteps 200000 --check-env --save-initial-model
```

Stage 1が成立した後、明示的な重み移植から学習：

```powershell
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/joint_stage2.json --stage1-init runs/joint_stage1_run/best/best_model.zip --output runs/joint_stage2_transfer_run --total-timesteps 200000 --check-env --save-initial-model --no-safety-monitor
python -m reserch_test.rl.whole_body.joint_tools evaluate --model runs/joint_stage2_transfer_run/best/best_model.zip --episodes 20 --output-dir runs/joint_stage2_eval
python -m reserch_test.rl.whole_body.joint_tools replay runs/joint_stage2_eval/base_000.csv
```

同じStageのモデル再開は従来の`--warm-start`を使用できる。`--stage1-init`とは併用しない。

CSV出力：

```powershell
python -m reserch_test.rl.export_trajectory --model runs/joint_stage1_run/best/best_model.zip --output runs/joint_stage1_base.csv --arm-output runs/joint_stage1_arm.csv
python -m reserch_test.rl.whole_body.joint_tools replay runs/joint_stage1_base.csv
```

車体CSVは`t,x,y,yaw,v,omega`、SI単位、速度は次行まで保持、最終行の速度0は終端マーカー。Stage 1では車体Poseは全行同じ。関節CSVは実関節角・絶対目標・速度・加速度・グリッパー状態・EE Pose・カメラ特徴を記録する。EEはbase_link座標、角度rad。通常20 ms間隔、エピソード終端は短い区間の場合もある。

## 可視化・実行結果

専用ビューアは車体・机・物体、URDF関節姿勢、EE軌道、グリッパー状態、カメラ位置・光軸・視錐台、2D画像平面とbbox、関節目標／実角度、閉鎖進行度を同じ時刻で表示する。スライダで再生可能。Stage 1の図中LiDARは参考表示であり、Stage 1方策には入力しない。

今回保存した例：

```powershell
python -m reserch_test.rl.whole_body.joint_tools replay runs/joint_camera_smoke_20261115_complete/stage1_scripted_base.csv
```

- Stage 1スクリプト：0.74 sで幾何学的把持、衝突なし、車体移動0 m。物理把持の再現ではない。
- Stage 2スモーク：0.5 s、車体軌道長約0.143 m、衝突なし、まだ実行途中。成功率評価ではない。
- 未学習PPO：決定的・確率的それぞれ2エピソード、両方0/2成功・0/2衝突・2/2時間切れ。初期状態分布は固定なので決定的2回は同じ条件。統計的な難易度評価ではない。
- 完了結果：`runs/joint_camera_smoke_20261115_complete/`、`runs/joint_camera_stage1_baseline_20261115_complete/`。

## テスト・バックアップ・ファイル

バックアップ：`project_backups/before_joint_camera_20261115_205846/`。230ファイル、13,884,517 bytes、全SHA-256一致。モデル・既存結果は移動・削除・上書きしていない。

新規20件と既存97件の計117件が成功。Gymnasium/SB3 check_env、関節範囲・速度・加速度、IK/投影を呼ばないこと、カメラ座標・背面・部分可視・nearクリップ・画像隅での誤検知防止、YOLO互換・外部検出器、検知・閉鎖遅延・固定車体把持、衝突終了、Stage 2速度条件、観測56/96・行動5/7、明示的重み移植、旧方式、CSV、RGB描画を確認。構文チェックも成功。

```powershell
python -m unittest reserch_test.test_joint_camera
```

追加ファイル：

- `rl/whole_body/camera.py`
- `rl/whole_body/joint_config.py`
- `rl/whole_body/joint_core.py`
- `rl/whole_body/joint_motion.py`
- `rl/whole_body/joint_transfer.py`
- `rl/whole_body/joint_tools.py`
- `rl/whole_body/joint_view.py`
- `rl/experiments/joint_stage1.json`、`joint_stage2.json`
- `test_joint_camera.py`、本書

既存変更：`rl/whole_body/config.py`、`rl/configs.py`、`rl/task_d_core.py`、`rl/base_trajectory_env.py`、`rl/train_ppo.py`、`rl/policy_tools.py`、`rl/evaluate_policy.py`、`rl/export_trajectory.py`。共有のevaluate_policyは新タスクを専用joint_toolsへ案内する。旧アーム・旧軌道生成・旧グリッパー・旧衝突コードは変更していない。

## 残る制限

- 2D車体＋3D運動学モデル。接触力、摩擦、物体の保持・持ち上げ、転倒、実サーボの応答は再現しない。
- 物体3D状態は真値。カメラは理想ピンホールで遮蔽・歪み・照明・ブレを再現しない。カメラ筐体の衝突形状も追加していない。
- アーム・グリッパーの衝突は既存の近似モデルと20 msサンプリング。全自己干渉や連続時間の無衝突保証はない。
- 関節制限は仮の運用値。実機へ移す前に実機制限・カメラ校正・座標変換・安全系を確認する。
- Stage 1は固定単一配置。現在の成功スモークは既知関節目標によるもので、学習成立・汎化は未確認。Stage 2の学習も未実行。
