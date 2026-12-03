# B方式：Monolithic Whole-Body Policy

車体とアームを単一PPO actorで同時に制御する。走行ライン・車体目標Pose・事前軌道は使わない。
Scene.goalは旧描画形式のためだけに残り、B1/B2の観測・報酬・成功判定では参照しない。
現在は**2D車体＋3D運動学・幾何学的把持**。物理的な把持成功を測る環境ではない。

## モデル調査とバックアップ

- 実URDF：`urdf_zentai/urdf/zentai3.urdf`。アームはこのファイルからFK chainを構築する。
- MJCF：`urdf_zentai/mujoco/zentai3.xml` / `zentai3_floating.xml`も存在するが、今回物理エンジンとしては使用しない。
- 5軸：Shoulder_Revolve、Shoulder_Bend、Elbow_Bend、Elbow_Twist、Wrist_Twist。
- 全5関節がURDF上continuousで、有限角度・速度・加速度の機械仕様は記載されていない。
- 関節角±3.14159、速度1 rad/s、加速度2 rad/s²は**設定上の運用制限**であり、実機仕様から得た値ではない。
  有限URDF関節制限がある場合は運用制限との共通範囲を使う。実機のケーブル・モータ制限の確認は別途必要。
- 既存の車体/タイヤ投影と軸中央オフセットを含む差動二輪を再利用。既存FKとURDF FKの一致をテスト。
- グリッパー本体と指の境界箱はURDF collision originと実binary STLから計算。
  指の最大スライダ量0.0475 m、最大開口約0.09505 m。クランク上限1.3192307267785 radは付属MJCFの値を使用。

変更前バックアップ：`project_backups/before_whole_body_20261115_023521`。
2375ファイル・246847453バイト、全SHA-256一致。ソース・設定・説明・runs・URDF/MJCF・output/scriptsを保存。
以前アーカイブ済みのP1/P2・Y/R・U系列は再移動せず保持。既存モデル・結果は変更しない。
`.venv`はバックアップ対象外。新しい依存ライブラリは追加していない。

## ネットワーク・行動

SB3 PPO MlpPolicy、actorは64→64の単一MLP＋6出力の対角Gaussian。
車体用/アーム用の独立actorは作らない。criticは同じ観測を受ける独立MLP。
共有の`train_ppo.py`、TensorBoard、checkpoint、評価bestを使用。

`Box(-1,1,(6,),float32)`：

1. a_v → 0～0.6 m/s
2. a_omega → ±1.2 rad/s
3. a_x → EE body x（既定−0.3～0.55 m）
4. a_y → EE body y（既定0～0.6 m）
5. a_pitch → ±1.2 rad
6. a_yaw → −π/2～3π/2（全周、中央は机への侵入方向π/2）

EEは`Gripper_Base_Link`原点。bodyはURDF `base_link`、Arm_Base_Link座標ではない。
EE高さ既定0.78 m、Roll指令は常に0。Pitch/Yawは方策が選ぶ。
初期qもこの高さに合わせて確認済み。高さや初期qを変更する場合は初期FKとの整合を再確認する。
指間中心はEEから概ね+X方向0.11 mであり、EE原点そのものとは区別する。
矩形のEE指令範囲は全点の到達保証ではなく、IKで逐次確認する。

## 観測114次元

float32固定ベクトル、スキーマ`whole_body_v1`。旧12/44次元およびT1/T2モデルは非互換。
各indexは`core.OBSERVATION_NAMES`と次表で固定する。

|index|内容・スケーリング|
|---|---|
|0～3|v/0.6、omega/1.2、前回車体行動2|
|4～39|LiDAR36距離 / 5 m|
|40～44|5関節角を運用制限で[-1,1]へ変換|
|45～49|関節速度 / 関節速度上限|
|50～52|実EE body xyz [m]|
|53～58|実EE roll/pitch/yawのsin/cos|
|59～61|平滑化済みEE指令xyz [m]|
|62～65|平滑化済みpitch/yawのsin/cos|
|66～68|PPOの生目標xyz [m]|
|69～72|PPO目標pitch/yawのsin/cos|
|73～77|平滑器内部xyz/pitch/yaw速度を対応上限で正規化|
|78～82|実EEと指令の位置/回転誤差、IK候補位置/回転残差、IK採用フラグ|
|83～85|body座標の物体位置 [m]|
|86～88|EE座標の物体位置 [m]|
|89～91|物体の3寸法 [m]|
|92～97|body座標の物体roll/pitch/yawのsin/cos|
|98～101|OPEN/CLOSING/HOLD/FAILED one-hot|
|102～106|検知、閉鎖進行度、開口[m]、閉鎖中逸脱ラッチ、検知済みラッチ|
|107～110|前回アーム行動4|
|111～112|安全監視有効フラグ、直前介入フラグ|
|113|最低速度を連続して満たした時間 / 履歴窓（上限1）|

物体Pose・寸法は**シミュレーション真値**。`object_state_source=simulation_ground_truth`を出力。
実センサ推定ではない。将来は`object_world()`等の状態入力を推定Pose/寸法へ置き換える必要がある。
既存pointcloud_projectionは保持するが、実LiDAR/TF/物体認識をこの環境へ接続したとは扱わない。
VecNormalizeは使用せず、上記の明示的スケーリングだけを行う。

## EEオンライン軌道・IK

制御0.1秒、軌道/IK/グリッパー更新0.02秒。
位置は速度ベクトル0.25 m/s、加速度ベクトル0.6 m/s²に制限。
角速度0.8 rad/s、角加速度1.6 rad/s²。
各更新で制限した加速度を積分し、位置は台形積分。目標変更時に位置へ直接スナップしない。
単純一次遅れではない。目標を越すことはあるが、指令の速度・加速度は保つ。
Yawは最短角差で連続な内部角へ展開し、±π/全周境界で指令をジャンプさせない。
Roll=0のRz(yaw)Ry(pitch)について、pitch_dot*yaw_dotによる物理角加速度成分の余裕も確保する。
これらは**車体座標でのEE指令**の上限。車体運動を含む実EE世界速度/加速度は別に計測し、同じ上限と混同しない。

IKは前時刻の実関節角からbounded DLS、数値Jacobian、damping、step上限、backtrackingを使用。
XYZとSO(3)回転残差を最小化し、関節運用制限を守る。
三角不等式の到達球外だけを`outside_bound`、それ以外の失敗は`numerical_failure`として区別。
失敗時はNaNを返さず、前回実関節角を目標として速度/加速度制限下で減速・保持する。
関節指令は各軸1 rad/s・2 rad/s²と、境界までの制動距離に従う別のtrajectoryで追従する。

6変数の独立Pose拘束を5関節で任意に満たすことはできない。実Jacobianは6×5、rank5。
Roll目標0を解くが、設定`allow_roll_residual=true`なら位置/Pitch/Yawを満たすRoll残差付き候補も採用できる。
`roll_residual`と実Roll残差を必ず記録。把持成功時はさらに|実Roll|≤roll_tolerance（既定0.1 rad）を要求。
厳格にする場合はallow_roll_residual=false、または許容値を小さくする。0°が常に実現できるとは報告しない。
実指令への追従誤差と、IK候補の残差を分けて記録する。

## 自動グリッパー

`grasp.py`は物理エンジンから独立した幾何センサ/FSM。
物体の全OBBとEE座標系の3D検知領域を15軸SATで交差判定し、中心だけでは判定しない。
検知領域x=[0.07,0.15]、高さ0.07 m、開口既定0.09 m。
成立領域x=[0.085,0.135]、高さ0.065 m。全物体頂点が閉鎖時の領域へ入ることと侵入姿勢を確認する。
検知/成立領域は設定パラメータであり、実機センサの校正済み値ではない。

OPEN→検知→CLOSING（直ちに閉鎖指令）→既定0.35秒以上経過→HOLDまたはFAILED。
閉鎖中も車体とアームは動き続ける。途中で検知領域から一度でも抜けた場合は失敗。
大きすぎる物体、早すぎる閉鎖、姿勢不整合もHOLDにしない。
閉鎖時の開口を物体の投影幅で止めるのは幾何学的な接触近似で、接触力・摩擦ではない。
状態・閉鎖指令・進行度・完了・幾何成立を別々に保持。
`physical_grasp`は常にfalse、物理成功率はnull。HOLD後の物理保持・持ち上げ・搬送は未実装。

成功には検知済み・閉鎖完了・幾何HOLD・Roll許容内・v≥0.2 m/s・衝突なしを要求。
停止把持は`stopped_grasp`で失敗。直前0.5秒の速度履歴/平均を記録。
require_speed_history=trueなら、その窓全体で最低速度を継続したことも要求し、直前だけの加速を防ぐ。
既定falseでは把持時点の速度条件であり、エピソード全体の完全な非停止を保証する条件ではない。

## LiDAR・衝突・安全監視

36方向、10度間隔、最大5 m。sensor_pose=body_pose＋設定取付けoffset/Yawを使い、旋回ごとに更新。
index0はセンサ前方、反時計回り。既定offset/Yaw=0なので車体前方と一致する。
水平高さ0.45 m。机を天板＋4脚の3D箱として定義し、ビーム高さと交差する脚だけを検出。
天板0.75 mが見えると仮定しない。追加障害物もz範囲で可視性を判定。
机の脚幅/厚さはモデル化パラメータで、実測の机形状ではない。

車体は既存の本体・左右タイヤ輪郭、既存の掃引サンプリング/SATを使用。
机の車体衝突は既存互換の保守的な天板全体XY包絡。LiDARが直接見ない箇所も衝突対象になる。
クリアランスはロボット各輪郭と障害物輪郭の最小距離で、LiDAR原点の最小距離とは別。
d<d_safeの判定は輪郭のEuclidean膨張（Minkowski距離）と同等。safe既定0.08 mはsoft penaltyのみ。
実衝突は終了。近接penaltyは−w*max(0,safe−d)²で、机に近づくことを一律禁止しない。
アームは関節原点間capsule、グリッパーは実メッシュ由来AABBで机/脚/障害物への接触を近似。
指先の接触判定は1e-5 mの数値許容を用い、意図した対象物との接触は障害物衝突に数えない。
凹形状・自己衝突・厳密な連続メッシュ衝突は未実装。車体キャスタも既存モデル同様、独立輪郭を持たない。

安全監視は既定OFF。ON時はv*reaction+v²/(2a)と減速予測掃引を使い、必要なら速度/角速度を制限下で減らす。
真値形状を使うシミュレーション検証用であり、実機の安全保証ではない。
停止可能距離を既に下回れば介入しても衝突し得る。瞬間停止で加速度制限を破ることはしない。
policy_onlyとmonitor_onの結果、介入回数、予測衝突回数を分けて出力。
監視有効フラグも観測に入るため、OFFで学習した方策をON評価すると入力分布も変わる点に注意。

## B1/B2・報酬・終了

B1：机固定、対象を手前側の縁に配置。初期車体(-0.9,-0.685,0)に小さなばらつき、初速0.2～0.3。
アーム初期姿勢はURDF IKで確認した側方侵入姿勢。これは車体の事前軌道ではない。
B2：初期位置/Yaw/速度、物体位置/Yaw、机配置を小幅ランダム化。設定で段階的に幅を変更できる。
追加obstaclesは(x,y,z,sx,sy,sz,yaw)、obstacle_jitterで位置/Yawをランダム化可能。
全物体頂点が机上にあり、開始時の車体/アームが衝突しないresetを採用する。

報酬係数はconfig.rewardsで変更可能。各項をtraceとTensorBoardへ出力。

- reach：指間中心と物体中心の距離改善×8。
- alignment：EE侵入軸/上方向と物体姿勢の整合改善×1、近傍gate付き。Pitch/Yawを世界0へ近づける報酬ではない。
- insertion：初回検知+2。
- grasp：非停止幾何成功+30。
- motion：物体近傍で最低速度を満たす走行を最大0.2/sで促進。
- collision：車体/アーム接触−30、clearance：2×二乗近接penalty、margin：0.5×侵入率/s。
- time：−0.1/s、失敗−5、IK失敗−0.05/s。

成功、車体/アーム衝突、閉鎖不成立、停止把持、Roll条件失敗、履歴不成立、通過後の到達球外、領域外はterminated。
時間切れだけtruncated。衝突を成功より優先する。再試行グリッパー制御は未実装。

## 実行

ワークスペース`C:\Users\m-kai\OneDrive\Documents\python`で実行。
長時間学習は今回実行していない。

```powershell
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/b1.json --output runs/b1_run --total-timesteps 200000 --check-env --save-initial-model --no-safety-monitor
```

安全監視を学習時から有効にする場合は新出力先で`--safety-monitor`。
PPO単体の回避能力を評価する基準実験はOFFで行う。
B1成立後のB2追加学習（同じ114×6、重みのみ・optimizer新規）：

```powershell
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/b2.json --warm-start runs/b1_run/best/best_model.zip --weights-only --output runs/b2_run --total-timesteps 200000 --save-initial-model --no-safety-monitor
```

PPOの既定設定は既存と同じ。MlpPolicy、CPU/GPU auto、seed42、1024 rollout、64 batch。
学習中に成功率・各報酬項・KL・entropy loss/value lossを既存SB3 loggerへ記録し、
追加でwhole_body/policy_entropy、IK失敗、検知、閉鎖進行、clearance、介入を記録。
学習CLI既定configはB1。旧タスクは明示configで使用できる。
旧navigation固定Pose probe/selectionオプションはB方式には不適合なので明示的に拒否する。

### 短い学習前baseline

```powershell
python -m reserch_test.rl.whole_body.tools baseline --config reserch_test/rl/experiments/b1.json --output-dir runs/b1_baseline --episodes 2
```

未学習Gaussianの決定的・確率的方策を同じseed状態で比較。
`--max-seconds 0.5`は出力/接続確認用で、全タスク成功率の評価ではない。
今回の0.5秒smokeは成功0・衝突0・NaNなし、物体へ到達する前の短い確認のみ。

### 学習後評価：方策単体と監視付き

```powershell
python -m reserch_test.rl.whole_body.tools evaluate --model runs/b1_run/best/best_model.zip --episodes 20 --safety both --output-dir runs/b1_eval
```

policy_only/monitor_onを分離。新規出力先を使う。
非停止幾何成功、検知/閉鎖率、失敗率、把持時間・速度・直前平均速度、
車体衝突/最小隙間/LiDAR最小/停止時間/軌道長、EE実誤差、IK種別別失敗率、関節制限違反、
EE指令/実速度・加速度、侵入相対速度をJSON/CSVへ出力。
物理成功率は測定していないのでnull。geometric_graspとphysical_graspを混同しない。
共通の`evaluate_policy`もB方式にdispatchする。

### 出力・再生

```powershell
python -m reserch_test.rl.export_trajectory --model runs/b1_run/best/best_model.zip --output runs/b1_base.csv --arm-output runs/b1_arm.csv
python -m reserch_test.rl.whole_body.tools replay runs/b1_base.csv
python reserch_test/trajectory_environment.py replay runs/b1_base.csv
```

専用viewerは2D車体/占有形状/LiDARと3Dアーム/物体/指/検知領域を時刻sliderで同期表示。
評価出力のview/trace PNGにはEE軌道・姿勢、指間領域、閉鎖状態、実/指令Pose、車体速度を表示。
描画は学習ループと分離。共通2D再生も記録済み関節/グリッパーとセンサ取付けPoseに対応。

車体CSVは既存t,x,y,yaw,v,omega、m/s/rad、base_link/world pose、vは車軸中央。
行iの速度は[t_i,t_i+1)保持。最終行0は終端マーカーであり停止指令ではない。
アームCSVは同じ時刻列、q1～q5/qd/qdd、グリッパー状態/モータ角/開口、実EE xyz/rpy、平滑指令、生目標。
先頭JSONに関節名・SI単位・EE/body frame・Roll指令0を記録。
通常サンプル0.02秒、終端区間は短くなることがある。両CSVとmetadataのtrace時刻は対応する。

## 検証と制限

```powershell
python -m reserch_test.rl.whole_body.audit --config reserch_test/rl/experiments/b1.json --output runs/b1_model_audit_new.json
python -m unittest reserch_test.test_whole_body
$env:PYTHONPATH = "$PWD;$PWD\reserch_test"
python -m unittest discover -s reserch_test -p 'test_*.py'
```

`runs/b1_model_audit.json`に実軸・URDF hash・rank・メッシュ境界を保存。
初期qを用いる静的な把持可能姿勢で、車体隙間約0.057 m、机接触なし、幾何HOLDを確認。
これは静的な実現可能性の確認で、移動把持の成功やPPO性能の証明ではない。
短い単体テストとsmokeのみ実施。B1/B2の学習成立は未確認。
MuJoCo物理、接触/摩擦/力、把持後の搬送、厳密な自己衝突、実物体推定、実機安全制御は未実装。
URDFに欠ける実機制限、センサ取付け高さ、机の脚寸法、検知領域は実測による校正が必要。
