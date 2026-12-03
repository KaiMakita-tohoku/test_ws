# Task 1-D改善：ゴール整列と終端動作

既存のTask 1-Dと学習済みモデルを保持し、`experiments/task1_d_alignment.json` を新しい実験条件として追加しました。44次元LiDAR観測、距離場、運動学・衝突、速度/加速度制限、PPO設定は維持します。

| ファイル | 変更 |
|---|---|
| `terminal_rewards.py` | 新規。近傍姿勢コスト、将来の進入目標生成関数 |
| `terminal_diagnostics.py` | 新規。既存方策の単発診断・CSV・グラフ |
| `experiments/task1_d_alignment.json` | 新規。近傍重み4、半径0.6 m、制限時間20秒 |
| `configs.py`、`task_core.py`、`task_d_core.py` | 追加報酬・終端時系列・評価指標・無効な進入目標フック |
| `train_ppo.py`、`policy_tools.py` | 別runへのウォームスタート、評価集計 |
| `evaluate_policy.py`、`plotting.py` | 終端CSV・グラフ、一定間隔の車体Yaw矢印 |
| `../test_terminal_alignment.py` | 新規。短い終端動作テスト11件 |
| `../test_task1_d.py`、`TASK1_D.md` | 評価出力の互換性テストと文書更新 |

## 変更前の診断

報酬や環境の変更**前**に、`runs/task1_d_run/best/best_model.zip` を元の設定で1エピソードだけ決定的に実行しました。学習は実行していません。

保存先は `runs/task1_d_terminal_diagnosis/` です。

- `terminal_trace.csv`：位置/Yaw誤差、`model.predict` の正規化行動、目標速度、制限前後の速度、報酬成分、条件充足。
- `terminal_trace.png`：これらの時間変化。
- `summary.json`：診断値と独立したその場旋回試験。
- `diagnosed_policy.csv`：再現した軌道。既存モデル・既存評価結果は上書きしない。

結果:

| 項目 | 確認結果 |
|---|---|
| 最接近 | 14.0秒で約0.00694 m、同時刻のYaw誤差は−95.25° |
| 位置条件を初めて満たす時刻 | 13.1秒 |
| 位置・Yaw同時充足 | なし |
| 0.5 m以内の実並進速度 | 平均0.126 m/s、最小0.016 m/s。継続停止していない |
| 同領域の目標並進速度 | 最小0、平均0.115 m/s。停止目標を出す時もあるが持続不足 |
| 同領域の誤差を減らす目標回転割合 | 約35.4% |
| 同領域の誤差を減らす実回転割合 | 約20.8% |
| Yaw観測の符号・座標変換 | 期待値との差は最大約6.9e−8 rad |
| 実角速度とYaw更新 | 最大残差約2.6e−15 |
| 既存姿勢報酬 | 式との差0。正常に計算され、合計−1.2064 |
| 成功判定 | 位置・Yaw同時充足かつ非衝突との一致を確認 |
| その場旋回 | v=0、omega=−0.2でYaw誤差が減少。車軸中心の移動0、接触なし |

Yaw誤差は `wrap(goal_yaw - vehicle_yaw)` です。負の誤差には負のomegaが正しい修正方向です。近傍ではomegaの目標・実値とも逆方向が多く、加速度制限によって目標を反転しても実角速度の符号がすぐ反転しないことも確認できます。

符号バグや旋回禁止ではなく、終端で速度を十分に落とし、正しい向きに回り続ける動作を獲得できていません。元の経路進捗は累積約+21.83で、−1.21の姿勢進捗だけでは向きが悪いままでも高い報酬になっていました。これは原因の推定であり、報酬変更による改善効果は今後の学習で確認します。

診断の再実行（1エピソード）:

```powershell
python -m reserch_test.rl.terminal_diagnostics --model runs/task1_d_run/best/best_model.zip --output runs/task1_d_terminal_diagnosis_recheck
```

## 新しいポテンシャル

`D(s)` は既存の障害物考慮経路距離、`d` は最終ゴールまでのユークリッド距離、`e=wrap(yaw_goal-yaw)` とします。

```text
g(d) = exp(-(d / r)^2)
C(s) = g(d) * (1 - cos(e))
Phi(s) = -w_p * D(s) + w_y * cos(e) - w_n * C(s)

r_progress = Phi(s_next) - Phi(s)
```

報酬成分は次の3項に分けて記録します。

- `position_progress = w_p * (D_old-D_new)`：既存経路距離進捗をそのまま維持。
- `orientation_progress = w_y * (cos(e_new)-cos(e_old))`：既存の全域姿勢進捗。
- `near_goal_orientation = w_n * (C_old-C_new)`：追加した近傍整列進捗。

時間−0.1/s、成功+20、衝突−20は従来どおりです。単に近くで停止し続けても正の整列報酬は出ません。姿勢コストは0～2で有界・有限であり、ゲートは滑らかです。閉じた状態ループのポテンシャル差分は合計0なので、往復による繰り返しボーナスを追加しません。なお、この差分は従来と同じ非割引の差分であり、PPOのgammaを含む形式的な方策不変shapingの保証は主張しません。

新設定の値:

```json
"max_episode_seconds": 20.0,
"terminal_metrics_radius": 0.5,
"rewards": {
  "position_progress": 5.0,
  "orientation_progress": 1.0,
  "time_penalty_per_second": 0.1,
  "success_bonus": 20.0,
  "collision_penalty": -20.0,
  "near_goal_orientation_weight": 4.0,
  "alignment_radius": 0.6
}
```

既存設定では追加重みの省略値は0で、元の報酬のままです。既存Task 1-Dの15秒設定も変更していません。追加姿勢ポテンシャルは連続ですが、元のグリッド距離場には占有境界等の不連続が残ります。

## 終端動作と進入目標

- 44次元観測と行動変換は変更しません。Dでは `[-1,0]` が停止目標、`[-1,+/-1]` が並進0・旋回の目標です。
- 加速度制限後の速度を使用するため、走行中に停止目標を1回出しただけでは即停止しません。
- ゴール近傍の速度を強制的に0にするルールベース制御は入れていません。減速・旋回の組み合わせを方策が学習します。
- 停止やその場旋回そのものを失敗にはしません。既存の時間ペナルティはあります。
- 位置誤差0.10 m未満とYaw誤差10°未満を**同じ状態**で満たし、衝突がない場合だけ成功です。速度0は成功の必須条件ではありません。
- 整列中も同じ本体・左右タイヤの移動区間衝突判定を毎ステップ実行します。
- 旋回中心は車軸中心なので、オフセットのあるbase_linkは小さく移動します。

`goal_approach_pose(goal,offset)` と `LidarPathTaskCore.approach_target()` を将来の進入目標用のフックとして用意しました。offset=0または現在のフックはNoneです。距離providerを拡張する際に使用できますが、**今回のプリセットでは進入目標を有効化していません**。観測も最終ゴールのままです。

## 学習

障害物回避を獲得した既存44次元モデルからウォームスタートする例:

```powershell
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/task1_d_alignment.json --warm-start runs/task1_d_run/best/best_model.zip --output runs/task1_d_alignment_run --total-timesteps 200000 --seed 42 --device auto --check-env
```

元のモデルは読み込むだけで、別の空ディレクトリにモデル・設定・ログを保存します。PPOの重み・optimizer状態を引き継ぎますが、学習ステップのカウンタは新runとして0から開始し、指定ステップ数は追加学習量です。PPOはrollout単位のため指定数を超える場合があります。ネットワーク構造・観測・行動が互換である必要があります。

ウォームスタートは回避行動を引き継いで開始する手段であり、追加学習中の回避性能維持を保証しません。衝突率と元の方策の結果を比較してください。新規初期化から学習する場合は `--warm-start` を省略します。長時間学習は実装作業中に実行していません。

## 評価・可視化

```powershell
python -m reserch_test.rl.evaluate_policy --model runs/task1_d_alignment_run/best/best_model.zip --episodes 20 --output runs/task1_d_alignment_eval.json --episodes-csv runs/task1_d_alignment_episodes.csv --plot runs/task1_d_alignment_paths.png --plot-max-episodes 1 --heading-interval 1 --diagnostics-plot runs/task1_d_alignment_path_diagnostics.png --terminal-plot runs/task1_d_alignment_terminal.png --terminal-csv-dir runs/task1_d_alignment_terminal_csv
```

評価には従来の指標に加えて次を保存します。

- `minimum_position_error_m`、`minimum_yaw_error_rad`、近傍だけの `minimum_near_goal_yaw_error_rad`。
- `first_joint_condition_time_s`：位置・Yawの両方を満たした最初の記録時刻。
- `first_safe_joint_condition_time_s`：さらに非衝突を満たした最初の記録時刻。
- `joint_condition_sample_count`、`joint_condition_duration_estimate_s`。
- ゴールから0.5 m以内（設定可能）の平均速度・平均絶対速度・平均角速度。

最小位置誤差と最小Yaw誤差は別の時刻に生じ得ます。特に今回の開始Yawはゴールと同じなので、全域の最小Yaw誤差は初期値0になり得ます。成功の根拠には同時条件の時刻を使ってください。

滞在時間推定は状態分類を左端保持して区間を積算します。最初の充足時点で成功終了するため、成功しても滞在時間推定が0になる場合があります。正の保持時間を成功条件に追加したものではありません。

JSONには `terminal_time_series` として位置/Yaw誤差、正規化行動、目標/実速度、各進捗報酬、ポテンシャルを保存します。`--terminal-csv-dir` はエピソードごとに同じ状態時系列をCSVに保存します。時刻t_iの行動・目標/実速度は**t_iで終わる区間**のものです。従来の軌道CSVは引き続き**t_iから始まる区間**の入力なので、混同しないでください。初期行には行動を適用していません。

`--terminal-plot` は第1エピソードの位置誤差、符号付きYaw誤差、正規化行動、目標/実並進速度、目標/実角速度、姿勢報酬を描画します。`--plot` の軌道図には一定時間間隔と終端で車体Yawを黒い矢印で表示します。

従来のCSV出力・LiDAR付き再生も同じです。

```powershell
python -m reserch_test.rl.export_trajectory --model runs/task1_d_alignment_run/best/best_model.zip --output runs/task1_d_alignment_policy.csv
python reserch_test/trajectory_environment.py replay runs/task1_d_alignment_policy.csv
```

## テストと制約

```powershell
python -m unittest discover -s reserch_test -p test_terminal_alignment.py
python -m unittest discover -s reserch_test -p test_task1_d.py
python -m unittest discover -s reserch_test -p test_rl_phase1.py
```

Yaw符号・wrap、追加コストの有界性/連続性、進捗報酬の符号・ポテンシャル差分、閉ループ合計0、その場旋回・同時成功・旋回中衝突・時間切れ、CSV・グラフ・ウォームスタート保存元の不変性を短時間で確認します。PPOの `learn()` はテストから呼びません。

今回、新規11件、Task 1-Dの16件、Phase 1の17件、Task 1-Aの7件、既存環境の9件、LiDAR再生の3件、計63件が成功しました。構文とCLIも確認しました。改善条件での長時間学習・大量評価は実行していません。

残る課題は、実際の追加学習による成功率・回避性能の維持、重みと時間制限の妥当性、前進のみの進入経路設計です。距離場はまだXY近似で、アーム衝突・接触力・実機の速度応答は扱いません。必要なら進入目標やSE(2)計画を別の実験として拡張できます。
