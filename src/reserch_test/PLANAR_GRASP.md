# 軽量・単一PPOによる移動把持

**現在の仕様は[PLANAR_GRASP_CAMERA.md](PLANAR_GRASP_CAMERA.md)を参照。**
指貫通防止と水平カメラを追加し、観測は75次元になった。以下の72次元仕様は初版の記録であり、旧モデルは新環境へ直接読み込めない。

Stage A/B/Cとは独立した新環境。ランダム初期化のPPOのみを使用する。
旧モデル・設定・結果は保持し、旧方式のIK・Pose投影・カリキュラム・教師軌道・重み移植は使用しない。
車体軌道を与えず、車体とアームの指令を一つのActorから同時に出力する。

## 追加ファイル

`rl/planar_grasp/`:

- `config.py`: 環境・報酬・PPO設定。
- `arm.py`: URDF FK、解析的高さ拘束、従属関節を含む速度・加速度制限。
- `env.py`: Gymnasium環境、局所挟み込み、自動閉鎖、報酬、終了条件。
- `train.py`: 新規PPO、TensorBoard、固定seed評価、最良・最終モデル、チェックポイント。
- `evaluate.py`: 学習前/学習後の同条件評価、指標、CSV。
- `view.py`: 記録済み軌道の上面図とMP4。
- `__init__.py`。

設定: `rl/experiments/planar_grasp.json`。テスト: `test_planar_grasp.py`。
既存ソースを変更せず、差動二輪・車体輪郭・机衝突・LiDAR・関節軌道生成・FK・センサ交差判定・MP4エンコーダを再利用する。

## 高さ拘束と独立自由度

実機URDF `urdf_zentai/urdf/zentai3.urdf` の関節軸・原点を使用する。
Shoulder_Revolveは−Z、Shoulder_Bendは+Y、Elbow_Bendは−Y。
Elbow_Twist/Wrist_Twistをこの簡略環境では0に固定する。これは自由度を減らす設計上の選択であり、
高さ拘束だけで両Twist関節が必ず0になるという意味ではない。

**この環境のEEは指間中心**と定義する。Gripper_Baseの+X方向110 mmにある点で、
旧環境のGripper_Base原点とは異なる。高さは物体中心の795 mm。
URDF FKで指間中心の高さを計算すると、肘曲げ角eに対して

`z(e) = c + a*cos(e) + b*sin(e)`

となる。各肩曲げ角でFKの0、π/2、πから係数を求め、`z(e)=0.795` の解を解析的に計算する。
±90°以内の一意な肘分岐を選ぶ。反復IK・Pose投影は呼ばない。

- 独立関節: Shoulder_Revolve、Shoulder_Bend。
- 従属関節: Elbow_Bend。
- 肩曲げ・肘曲げの機械的範囲: ±90°以内。
- 初期の運用範囲: 肩旋回±1.5 rad、肩曲げ0.2〜1.1 rad。±90°の全域を使用する設定ではない。
- この範囲で肘高さは約827〜1011 mm、EE高さ795 mm以上。
- 運用範囲を変更して高さ・肘・分岐条件が成立しない場合は、初期化エラーで拒否する。

既存の速度・加速度制限付きJointReferenceを独立関節に適用する。
肘角は毎サブステップで高さ拘束から再計算し、5関節すべての実速度・加速度を監視する。
従属関節の増幅を考慮して肩曲げの速度・加速度上限を保守的に下げている。
初期設定では独立関節速度上限 `[1.0, 0.2892]` rad/s、加速度 `[2.0, 0.1446]` rad/s²。
全5関節の上限は1 rad/s、2 rad/s²。高さと肘条件も毎サブステップのFKで確認する。

## 行動・観測・運動モデル

行動: `Box(-1,1,(4,),float32)`。

`[a_v, a_omega, a_shoulder_revolve, a_shoulder_bend]`

- `v=(a_v+1)*0.6/2` m/s、`omega=a_omega*1.2` rad/s。
- 関節行動は各運用範囲の絶対位置目標に線形変換する。
- 車体加速度0.8 m/s²、角加速度2 rad/s²。従来どおり10 Hzの速度更新で制限する。
- アーム拘束・関節指令と衝突検査は20 ms。PPO更新は100 ms。
- 旋回中心は既存の車輪軸中点で、URDF rootからのオフセットを維持する。
- 机と台車本体・左右タイヤの衝突判定、途中姿勢のサンプリングを維持する。

観測: **72次元float32**。順序は `env.py:OBSERVATION_NAMES` に固定する。

|項目|次元|
|---|---:|
|車体速度|2|
|独立関節角・速度・目標|6|
|直前行動|4|
|EE車体相対XY、物体車体相対XY、物体EE相対XY|6|
|物体XY寸法|2|
|EE車体相対Yaw sin/cos、物体EE相対Yaw sin/cos|4|
|グリッパー状態one-hot|4|
|指間検知・閉鎖進行・開口|3|
|肘の高さ余裕・角度・速度|3|
|閉鎖中離脱履歴、残り時間|2|
|LiDAR|36|

速度・角度・目標・開口・LiDARを上限で正規化し、角度周期はsin/cosで表す。
XYは1 m、高さ余裕は1 mを尺度とする。LiDARは0〜1、36方向、+Xから反時計回り10°刻み、最大5 m。
机の2D投影を検出する。物体位置・姿勢・寸法は既知の真値を使用する。
旧Stageモデルとは観測・行動に互換性がなく、読込・転移用の引数は設けていない。

## 把持・報酬・終了条件

物体40×40×90 mm、底面750 mm、中心795 mm。
既存のOBBと検知プリズムの交差判定を使用し、検知でOPEN→CLOSING、0.35秒後に閉鎖完了。
検知領域は指間中心まわり80 mm×開口幅×70 mm。閉鎖中も車体・アームは動作する。
物体全体の8頂点包含は要求しない。8頂点を用いるのは検知用OBB交差だけ。

簡略グリッパーは水平な局所XYモデル。閉鎖時、物体のXY長方形が顎閉鎖断面x=0を横切り、
断面が初期開口に収まり、断面中心の左右偏りが8 mm以内、前後の侵入深さが各12.5 mm以上なら挟み込み成立。
閉鎖中に検知領域から離脱した場合は不成立。実リンクのPitchに対する指形状/力学は再現しない。

報酬はサブステップで次を計算し、各成分をinfoと評価traceに記録する。

- `reach = 8*(d_old-d_new)`、dは指間中心と物体中心のXY距離。
- `insertion = 2*(I_new-I_old)`、`I=exp(-((x/.06)^2+(y/.03)^2))`、x/yは指間座標の物体相対位置。
- `success=+30`。
- `collision=-30`。
- `timeout=-5`。
- 把持失敗、停止把持、領域外は`failure=-5`。
- `time=-0.1*dt`。

係数は設定ファイルで変更可能。BC・模倣・教師行動を使用しない。
成功には「検知→閉鎖→局所挟み込み成立」と同時に **車体速度0.2 m/s以上**を要求する。
幾何学的に挟めても速度不足なら`stopped_grasp`で失敗終了。
台車衝突、閉鎖不成立、走行領域外はterminated、時間切れだけtruncated。
成功判定より衝突を優先する。安全監視による方策指令の上書きは行わない。

## 学習・評価コマンド

作業ディレクトリは `C:\Users\m-kai\OneDrive\Documents\python`。
出力先は未使用のディレクトリを指定する。既存出力先があればエラーにして保護する。

```powershell
python -m reserch_test.rl.planar_grasp.train --config reserch_test/rl/experiments/planar_grasp.json --output runs/planar_grasp_run1 --timesteps 200000 --device auto
```

単一Actor/MLP `[64,64]`、Criticも`[64,64]`。観測は両者共通。
PPO: learning_rate=3e-4、n_steps=1024、batch_size=64、n_epochs=10、gamma=.99、clip_range=.2。
開始前と10000ステップごとに固定seed=1000〜1004で決定的評価する。
評価時の乱数消費を学習Torch RNGへ持ち込まない。
TensorBoard、`monitor.csv`、`success_curve.csv/png`、`checkpoint_*.zip`、`best_model.zip`、`final_model.zip`を保存。
最良モデルの第一基準は成功率、同率なら最終EE距離。
SB3のrollout長により指定学習ステップ数を少し超える場合がある。

```powershell
python -m reserch_test.rl.planar_grasp.evaluate --model runs/planar_grasp_run1/best_model.zip --episodes 20 --seed 1000 --output runs/planar_grasp_eval1 --video
```

確率的方策は`--stochastic`を追加する。最終モデルは`final_model.zip`を指定する。
学習前方策は`--model`を省略し、同じ設定・seedで比較する。

```powershell
python -m reserch_test.rl.planar_grasp.evaluate --config reserch_test/rl/experiments/planar_grasp.json --episodes 5 --seed 1000 --output runs/planar_grasp_baseline --video
```

`--random-actions`を付けると未学習Actorではなく一様ランダム行動になるので区別する。

評価出力:

- `summary.json`, `episodes.csv`: 成功率、衝突率、把持時速度、把持までの時間、軌道長など。
- `episode_000_base.csv`: 既存形式`t,x,y,yaw,v,omega`。単位m,s,rad、速度は次の行まで保持、最終行だけ0。
- `episode_000_arm.csv`: 時刻、URDF5関節角rad、グリッパー状態、車体速度、EE世界位置m。
- `episode_000_trace.json`: 20 msごとの関節速度・加速度・独立関節目標・報酬・センサ・終了状態。
- `trajectory.png`, `policy_top_view.mp4`: 台車輪郭、点/線のアーム、物体、机、指間センサ、グリッパー。
  エピソード全体を収める固定上面カメラ、終了状態を2秒静止。描画はシミュレーションを進めない。

## 今回の確認

長時間・短時間を含めPPOのlearnは実行していない。API確認、単体テスト、未学習方策の5エピソードだけ実行した。

- ランダム初期化Actor・決定的: 0/3成功、衝突0/3、領域外3/3。
- ランダム初期化Actor・確率的: 0/2成功、衝突2/2。
- 新規テスト10件: 高さ、肘、全関節速度/加速度、検知、局所挟み込み、閉鎖遅延、離脱、API、LiDAR、速度条件、衝突、時間切れ、CSVを確認。
- 既存互換性テスト43件と合わせ53件成功。構文チェック成功。旧テストの単体importには`reserch_test`を検索パスへ追加するため、下記の統一コマンドを使用する。
- 机と台車が干渉せず、物体を局所挟み込みできる静的な幾何姿勢も確認した。教師軌道には使用していない。

出力は `../runs/planar_grasp_untrained_smoke_20261118/` と
`../runs/planar_grasp_untrained_stochastic_smoke_20261118/`。
決定的方策の`policy_top_view_full.mp4`はカメラ範囲修正後に保存済み軌道から再描画したもの。

```powershell
python -c "import sys,unittest; sys.path.insert(0,'reserch_test'); unittest.main(module=None,argv=['tests','reserch_test.test_planar_grasp','reserch_test.test_joint_camera','reserch_test.test_taller_object','reserch_test.test_mobile_manipulator_2d','reserch_test.test_trajectory_environment'])"
```

## バックアップと制約

### MP4出力の修正（2026-11-18）

学習済み方策の`runs/planar_grasp_eval1/policy_top_view.mp4`が0.50秒になっていることを確認した。
軌道は5.46秒、PNGは111枚残っていた。Qtハードウェアエンコーダへ画像を一括投入する方式を、
実時間のフレーム周期で1枚ずつ渡す方式へ変更した。入力受付数に加え、生成されたMP4を読み直して
実際の再生時間が期待値と一致することを検査する。
共有出力関数`rl/whole_body/stage1_video.py:encode_qt`のみを修正し、制御・学習設定・方策は変更していない。
実MP4による短時間回帰テスト`test_video_encoding.py`（1.5秒＋繰返し静止フレームを含む30枚）成功。

既存PNGから再出力した修正版は`../runs/planar_grasp_eval1/policy_top_view_fixed.mp4`。
151枚、20 fps、期待7.55秒・実測7.55秒（動作約5.5秒＋終端静止2秒）。
元のMP4は保持し、新しい評価・シミュレーション・学習は実行していない。
修正前バックアップは`../project_backups/before_video_duration_fix_20261118_025609/`（190ファイル、SHA-256照合済み）。

変更前のソース・設定・ドキュメント180ファイル、13,054,114 bytesを
`../project_backups/before_planar_whole_body_20261118_012434/` に保存し、SHA-256照合済み。
既存モデル・結果は移動・削除・上書きしていない。旧環境は引き続き利用可能だが、段階的学習の自動実行はない。

これは2D車体＋高さ拘束付き運動学アーム＋水平グリッパーの幾何モデル。
実メッシュによるアーム・机接触、自己干渉、接触力、摩擦、物体の運動、転倒、物理的保持は再現しない。
実機の把持成功や安全性を保証しない。独立関節を絞った環境でPPOが移動把持を学べるかが次の検証対象。
