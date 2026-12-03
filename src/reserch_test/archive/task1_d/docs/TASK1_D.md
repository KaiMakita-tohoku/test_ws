# Phase 1 / Task 1-D：疑似LiDAR＋経路距離報酬

ゴール姿勢・終端動作の改善条件は [TERMINAL_ALIGNMENT.md](TERMINAL_ALIGNMENT.md) を参照してください。元の本条件と学習済みモデルを維持した別のプリセットです。

Dの構成を直接実装しています。新しいA～C比較実験は追加していません。従来の12次元環境・Task 1-Aは互換用として維持します。

車体の連続速度入力だけを学習します。腕・グリッパ・スライド、成功閾値、衝突判定、制御周期0.1 s、15秒制限、速度/加速度上限、PPOの標準ハイパーパラメータは維持します。Dでは**前進のみ**です。

## 追加・変更ファイル

| ファイル | 役割 |
|---|---|
| `state_observation.py` | 推定車体状態とゴールから8特徴量を生成、時刻・座標系を検証して44次元に結合 |
| `lidar_observation.py` | 36方向の矩形レイ交差と、シミュレータ/実機側で共通の `LidarScan` 契約 |
| `pointcloud_projection.py` | 時刻付き3D点群のTF変換・高さ/自己点群フィルタ・局所占有マップ・距離観測インターフェース |
| `distance_field.py` | 本体・左右タイヤを考慮した保守的占有グリッド、Dijkstra距離場、可視化CLI |
| `task_d_core.py` | 44次元観測、距離場進捗、診断時系列。既存Task 1の状態更新・終了条件を継承 |
| `experiments/task1_d.json` | 固定配置のD標準設定 |
| `configs.py`、`base_trajectory_env.py`、`task_core.py` | モード検証、環境選択、前進のみの行動変換、reset時の前計算 |
| `train_ppo.py`、`policy_tools.py` | 新規学習のD標準化、観測互換性検証、距離場ログ |
| `evaluate_policy.py`、`export_trajectory.py`、`plotting.py` | 診断記録・図・既存CSV出力 |
| `preflight.py` | 学習前に保守的距離場でも開始・ゴールが接続することを検査 |
| `../test_task1_d.py` | 短時間テスト。PPOの学習は実行しない |

実行時にURDF/STLを読み込む必要はありません。ROS 2、Livoxドライバ、FAST-LIO2本体は追加していません。

## 設定と互換性

新規学習CLIの `--config` 省略時と、設定生成CLIの標準出力は `experiments/task1_d.json` です。

```powershell
python -m reserch_test.rl.configs --output runs/task1_d_config.json
```

Dの固定配置は次のとおりです。

- 開始 `(-1.4,0,0)`、ゴール `(1.7,0,0)`。
- 机中心 `(0.15,0)`、寸法 `1.0 × 0.6 m`、Yaw 0。
- 開始・ゴールjitterは0。
- `observation_mode=lidar44`、`progress_mode=path_distance`、`forward_only=true`。
- グリッド解像度0.1 m、安全マージン0.05 m、領域外周余白2 m。
- PPO設定は既存と同じ。位置進捗係数5、姿勢1、時間0.1/s、成功+20、衝突−20。

古いJSONで新しいモード指定がない場合は12次元/ユークリッド距離モードです。`EnvConfig()`、`load_config(None)`、`BaseTrajectoryEnv()` のプログラム上の省略値も既存テスト・呼び出しとの互換性のため12次元のままです。DをPythonから使う場合はプリセットを明示的に読み込みます。

```python
from reserch_test.rl.configs import DEFAULT_TRAINING_CONFIG, load_config
from reserch_test.manipulator_environment import Scene
from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv

config, _, data = load_config(DEFAULT_TRAINING_CONFIG)
env = BaseTrajectoryEnv(config, Scene.from_dict(data['scene']))
obs, info = env.reset(seed=42)
assert obs.shape == (44,)
```

**12次元モデルと44次元モデルは互換性がありません。** 評価・出力時にモデルと設定の観測次元を検証し、不一致はエラーにします。ゼロ埋め・切り詰めや既存モデルの無断流用はしません。Dは新しい出力ディレクトリで再学習してください。

## 44次元観測

全て有限な `float32`。位置/距離はm、角速度はrad/sです。距離を0～1へ正規化していません。

| index | 値 |
|---:|---|
| 0–1 | ゴールの車体相対X/Y |
| 2–3 | ゴールYaw誤差のsin/cos |
| 4–5 | 現在の実並進速度・角速度 |
| 6–7 | 前回の正規化行動 |
| 8–43 | 36方向の疑似LiDAR距離、各 `[0,5]` m |

机中心・寸法・物体位置・距離場・距離場の方向は**方策観測に含みません**。距離場は報酬計算と診断のみで使います。`info` の診断値をMlpPolicyへ入力しません。

### LiDAR

仮想原点は `base_link`。車体ローカル+Xを0度とし、+Z回り反時計回りに10度刻みです。

| ray index | 角度 | 方向 | observation index |
|---:|---:|---|---:|
| 0 | 0° | 前方 +X | 8 |
| 9 | 90° | 左 +Y | 17 |
| 18 | 180° | 後方 −X | 26 |
| 27 | 270° | 右 −Y | 35 |
| 35 | 350° | 前方から時計回り10° | 43 |

各レイを机のローカル座標へ変換し、回転矩形とのslab交差で最初の交点までの距離を求めます。接線を含み、原点が机内部なら0。未検出は5 m、視野360度、ノイズなしです。ゴール・物体・自車は反射体にしません。

## 行動と前進制約

行動空間は従来どおり `Box(-1,1,(2,),float32)` ですが、Dの並進変換は次のとおりです。

```text
v_target = (action[0] + 1) / 2 * 0.6  # [0,0.6] m/s
omega_target = action[1] * 1.2        # [-1.2,1.2] rad/s
```

`[-1,0]` が停止目標、`[0,0]` は0.3 m/sの前進目標です。並進0.8 m/s²・角2.0 rad/s²の離散slew制限後、既存運動学へ区間一定入力として渡します。後退はしません。その場旋回は可能です。互換12次元モードの符号付き前後進変換は変更していません。

## 経路距離場

`base_link` 原点を計画参照点にします。既存の本体・左右タイヤ輪郭の全頂点を原点から測り、全Yawで覆う外接円半径を取得します。現モデルでは約0.6122 mです。

机の回転矩形に対して、次の半径で膨張した占有領域を作ります。

```text
外接円半径 + 設定の安全マージン + グリッド半対角線
```

半対角線分を加えることで、中心だけでなくfreeセル全体が障害物から離れる保守的な近似になります。8近傍グラフ上でゴールからDijkstraを計算し、斜め移動で両脇の占有セルの角を切ることは禁止します。

各状態の `D(s)` は、現在位置から直接接続できる隣接freeセルの距離場値＋接続長の最小値です。セル中心ごとに偽の局所最小を作らないよう、現在セルの中心だけを参照しません。隣接接続も検証されたfreeセル内に限定し、占有領域を横切る補間やユークリッド距離へのフォールバックはしません。ゴール付近ではfreeセル内のゴール点へ直接接続します。

距離場はreset時に事前計算し、同じ固定配置・開始・ゴールでは再利用します。各ステップでは局所参照だけです。開始またはゴールが保守的な距離場で占有/未接続なら、学習前の検証またはresetをエラーにします。

占有セル、未接続セル、領域外では、全てに共通する有限値
`max(定義済み距離) + 2*地図対角長 + 解像度`
を返します。方向は0、`distance_field_valid=false` として診断します。この値は有効な経路距離ではありません。占有境界で報酬が不連続になる可能性も診断図から確認できます。

報酬は位置進捗だけを次に変更します。

```text
5 * (D(s_t) - D(s_(t+1)))
```

Yaw進捗、時間ペナルティ、成功報酬、元の本体/タイヤによる衝突ペナルティは維持します。膨張した距離場は実際の衝突判定の代わりではありません。

`PathDistanceProvider` と `build_distance_provider()` を分離しています。将来SE(2)の姿勢・前進制約を含む計画器へ置き換えられます。現在はXYのみで、距離場の折れ線を前進差動二輪がそのまま実行できるとは限りません。外接円も保守的なので、実際には通れる近傍を使用禁止にする場合があります。

## 計算・学習・評価コマンド

ワークスペース直下から実行します。

距離場と代表的な経路の確認:

```powershell
python -m reserch_test.rl.distance_field --config reserch_test/rl/experiments/task1_d.json --output runs/task1_d_distance_field.png
python -m reserch_test.rl.preflight --config reserch_test/rl/experiments/task1_d.json --output runs/task1_d_preflight
```

学習（今回は自動実行していません）:

```powershell
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/task1_d.json --output runs/task1_d_run --total-timesteps 200000 --seed 42 --device auto --check-env
```

`--config` 省略でもDです。TensorBoard・チェックポイント・最良モデル保存・seedは既存機能を使用します。学習中は描画せず、距離場を1回前計算して参照します。TensorBoardにも経路距離を記録します。

評価・診断図:

```powershell
python -m reserch_test.rl.evaluate_policy --model runs/task1_d_run/best/best_model.zip --episodes 20 --output runs/task1_d_eval.json --episodes-csv runs/task1_d_episodes.csv --plot runs/task1_d_paths.png --distance-field-plot runs/task1_d_field.png --diagnostics-plot runs/task1_d_diagnostics.png --lidar-time 5
```

- 従来の成功率・衝突率・時間切れ率・時間・軌道長・最終位置/Yaw誤差を保存。
- JSONの `time_series` に各エピソードの `t`、`path_distance_m`、`speed_m_s`、`yaw_rate_rad_s`、`distance_field_valid`、`field_direction_world`、`lidar_ranges_m` を保存。
- `--plot` は机・ゴール・軌道・第1エピソードのLiDAR・距離場方向（青）・実際のbase_link移動方向（橙）を同じ図へ表示。
- `--lidar-time` 省略時は終端スキャン。指定時は最も近い記録時刻のスキャン。距離5 mの線はシーン表示範囲で切れる場合があります。
- `--diagnostics-plot` は `D(t)`、速度/角速度、距離場方向と実移動のcos類似度。停止時・距離場無効時の方向比較は欠測扱いで描画しません。
- `--show-plot` で軌道図を画面表示できます。

CSV出力・従来ビューでの再生:

```powershell
python -m reserch_test.rl.export_trajectory --model runs/task1_d_run/best/best_model.zip --output runs/task1_d_policy.csv
python reserch_test/trajectory_environment.py replay runs/task1_d_policy.csv
```

必須CSV列 `(t,x,y,yaw,v,omega)` と区間保持の仕様は変更していません。最終行の速度0は終端マーカーで、到達時実速度はメタデータのままです。CSVメタデータにもDの診断時系列を保存します。時系列の速度は各状態の実速度なので、最後も実際に動いていれば0にはなりません。

CSV再生でもLiDARの**検出点をピンク色の小さな丸**で自動表示します。5 mの未検出点は表示しません。保存スキャンは取得時の車体姿勢からワールド座標へ変換し、シーク・逆再生でも同じ点を表示します。再生周期が観測周期より細かい場合は、次の観測まで取得時の点を保持します。保存観測がない古いCSVはシーンから再計算し、画面に `reconstructed from scene` と明記します。不要なら再生コマンドへ `--hide-lidar` を追加できます。

## FAST-LIO2 / 非一様3D LiDARとの将来の接続

Mid-360等の点群を36個の均一なレーザービームとして扱いません。実機側の処理は以下の契約で分離しています。

1. FAST-LIO2等の推定結果から `PlanarState(pose,speed,yaw_rate,previous_action,stamp,frame_id)` を構築。ゴールと自己位置は同じmap/odom座標系にそろえる。
2. `PointCloudFrame(points,stamp,frame_id)` を入力。
3. 呼び出し側の `transform_at(source,'base_link',cloud.stamp)` で、その点群時刻の剛体4×4 TFを取得。最新TFへの黙った代替はしない。
4. `PointCloudProjector` がbody座標へ変換し、高さ閾値で床面を除去、指定された凸自己マスクで自車点を除去。
5. XY占有グリッドを作り、占有セルの矩形と仮想レイを交差させて `LidarScan` を生成。
6. `assemble_observation(state,goal,scan,now)` でシミュレーションと同じ44次元に変換。

自己マスクは必須で、呼び出し側が点群時刻の**全ての可視自車リンク**を含めて供給します。ここで実装しているのは高さ閾値とXYマスクの変換インターフェースで、実機向けの完全な3D自己フィルタ・地面平面推定・時系列地図融合・点群deskewは未実装です。

`coverage` は36セクタについて5 mまでの空間が観測済みかを、局所地図/自由空間推定から供給する契約です。**生点群が疎で点がないことを、障害物がないこととは解釈しません。** デフォルトcoverageは全て不明です。点群の点数や角度binの空きを根拠に全方向5 mとする処理はありません。非一様な点群を蓄積・補償する局所マップ側は将来のアダプタで実装します。

### 欠測・異常時

- 点群欠落/空、TF取得失敗、非剛体TF、古い/未来の点群、不十分なcoverageは `LidarScan.health != ok`。
- 1セクタでも不明なら44次元の方策入力を生成しません。
- 観測結合時にbase_linkフレーム、鮮度（初期値0.2秒）、状態とスキャンの時刻差（0.05秒）、未来時刻許容量（0.02秒）、ゴール/状態の座標系を検証。
- 異常時は `ObservationUnavailable`。方策を呼ばず**物理目標速度 `(v,omega)=(0,0)`** を要求する契約です。正規化行動 `[0,0]` は停止ではありません。
- 実際の停止・減速・非常停止や、失敗中に古い行動を再利用しない制御は実機側で実装する必要があります。

## 短時間の検証と残る課題

```powershell
python -m unittest discover -s reserch_test -p test_task1_d.py
python -m unittest discover -s reserch_test -p test_rl_phase1.py
python -m unittest discover -s reserch_test -p test_task1_a.py
python -m unittest discover -s reserch_test -p test_trajectory_environment.py
```

新規テストはLiDAR交差・角度順、状態/点群TF、異常時の停止契約、占有膨張・角抜け禁止・迂回経路、有限な未定義値、44次元と前進制限、報酬式、終了条件、CSV、診断図、Gymnasium/SB3 `check_env` を対象にします。未学習PPOの初期化・予測・保存/読込と、評価CLIの**0.2秒・1エピソード**だけを確認します。`PPO.learn()` は呼びません。

`runs/task1_d_preview/` の図・CSVは3ステップの手動入力による機能確認です。学習済みの結果ではありません。

残る課題は、実際の学習での成功率・収束、保守的距離場による制約と境界不連続、15秒内での前進制約を満たす経路、現実の局所地図coverage・遅延・ノイズへの対応です。現在も2次元運動学であり、物理的な把持・転倒・接触力・アーム衝突は再現しません。
