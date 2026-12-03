# 車体軌道生成RL — Phase 1 / Task 1

**新規学習の標準は [Task 1-D（44次元LiDAR＋経路距離報酬）](TASK1_D.md) です。** 以下は12次元の互換タスクの説明です。12次元の学習済みモデルを44次元設定で使うことはできません。

学習対象は車体の並進速度・角速度のみです。5軸アーム、グリッパ、スライドは固定します。既存のURDF由来形状、車体本体＋左右タイヤの衝突判定、車軸中心と `base_link` の原点差を含む差動二輪積分を再利用しています。

本実装は2次元運動学モデルです。把持・転倒・接触力・スリップは再現しません。Task 2の指定速度通過、Task 3の把持可能性を考慮した通過は未実装です。

固定配置で机の迂回を学習する **Task 1-A** は [experiments/README.md](experiments/README.md) を参照してください。設定プリセット、学習前の経路存在確認、評価時の軌道図を追加しています。元の直線到達タスクの設定・報酬は維持しています。

## 構成

| ファイル | 役割 |
|---|---|
| `configs.py` | 環境・報酬・PPOの検証付き設定、JSON入出力 |
| `task_core.py` | Gym/Torchに依存しないTask 1の状態更新。Gym環境も同じコードを使用 |
| `base_trajectory_env.py` | `gymnasium.Env` アダプタ。12次元観測、2次元行動、render/close |
| `train_ppo.py` | SB3 PPO学習、TensorBoard、定期評価、チェックポイント、最良モデル保存 |
| `policy_tools.py` | ロールアウト、評価集計、規則ベースCSVとの比較 |
| `evaluate_policy.py` | 複数エピソードの評価CLI、JSON/CSV出力 |
| `export_trajectory.py` | 1エピソードを既存CSV仕様へ出力 |
| `__init__.py` | パッケージ公開。設定・数値処理だけの利用時にGym/Torchを読み込まない |
| `requirements.txt` | RL用の追加依存関係 |

既存ファイルの変更は、`manipulator_environment.py` / `trajectory_tools.py` のパッケージimport対応と、`trajectory_view.py` の固定アーム再生対応のみです。従来の単体スクリプト、デモ、CSVの必須列・単位・保持方式は変更していません。

## セットアップ

ワークスペースのルートから実行します。各CLIは `python -m reserch_test.rl.…` で起動してください。

```powershell
python -m pip install -r reserch_test/rl/requirements.txt
python -m reserch_test.rl.configs --legacy --output runs/phase1_config.json
python reserch_test/trajectory_environment.py scene runs/scene.json
```

生成した設定JSONの `environment.rewards` から報酬係数を変更できます。その他の速度上限・加速度上限・開始姿勢・ランダム化幅・PPOのハイパーパラメータもここで変更できます。

## Gymnasium環境

```python
from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv

env = BaseTrajectoryEnv()  # render_mode=None: 描画しない
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step([0.5, -0.2])
env.close()
```

`reset(options={"start_pose": (x,y,yaw), "goal_pose": (x,y,yaw)})` で開始・目標姿勢を上書きできます。開始・目標で車体が机と衝突する場合は受け付けません。

デフォルトは既存シーン、開始姿勢 `(-1.4,-0.35,0)`、目標姿勢 `(1.7,-0.4,0)`。開始・目標のランダム化は初期値では0です。必要に応じて設定の `start_position_jitter`、`start_yaw_jitter`、`goal_position_jitter`、`goal_yaw_jitter` を非ゼロにします。`self.np_random` に基づくため、同一seed・同一行動列で再現できます。

机の姿勢・寸法、物体位置・寸法は1つの環境インスタンス内では固定です。これらのランダム化は行っていません。机の形状をエピソード間で変える拡張を行う場合は、観測にも姿勢・寸法を追加してモデルを再学習してください。

### 行動

`Box(-1,1,shape=(2,),dtype=float32)`。

| 入力 | 目標値 |
|---|---|
| `action[0]` | `0.6 * action[0]` m/s（符号付き。負は後退） |
| `action[1]` | `1.2 * action[1]` rad/s（正はワールド+Z回りの正Yaw） |

周期0.1秒（10 Hz）。毎ステップ、前回の実速度から並進±0.08 m/s、角速度±0.20 rad/s以内に制限します。設定値は0.8 m/s²と2.0 rad/s²です。制限後の速度を当該区間で一定保持して既存の運動学に渡します。連続時間の加速曲線や慣性応答は再現しません。

`v` は**車軸中心**の速度、位置・Yawは **`base_link`** 基準です。車体原点が車軸中心からずれるため、その場旋回で `base_link` 自体が小円を描くのは正しい挙動です。左右車輪のURDF軸が逆向きなので、前進時の関節角の符号も左右で逆です。

範囲外の有限行動は `[-1,1]` にクリップし、`info.action_clipped` に記録します。NaN、Inf、次元不正は例外です。

### 観測

12次元の有限な `float32` 配列です。位置は車体座標系、距離はm、角速度はrad/s。観測値の距離正規化・VecNormalizeは使用していません。

| index | 値 |
|---:|---|
| 0–1 | 目標位置の車体相対X/Y |
| 2–3 | 目標Yaw誤差のsin/cos |
| 4–5 | 物体位置の車体相対X/Y |
| 6–7 | 机中心の車体相対X/Y |
| 8–9 | 現在の実並進速度・実角速度 |
| 10–11 | 直前に使用した正規化行動（次ステップから見た前回行動） |

### 終了条件

- 成功：位置誤差 **0.10 m未満**、絶対Yaw誤差 **10度未満**。
- 衝突：車体本体・左右タイヤのいずれかが机に接触。移動区間内も既存の細分サンプリングで検査。
- 時間切れ：15秒。通常は150ステップ。
- `terminated=True` は衝突または成功。時間切れのみ `truncated=True`。
- 同時に条件を満たす場合、衝突→成功→時間切れの優先順位。

停止・低速での到達を許容しますが、成功判定に停止条件はありません。到達速度は評価に記録します。衝突を検出した区間は、保持入力で区間末まで積分して終了します。接触時刻で物理的に停止させる処理ではありません。終了後は次の `step()` の前に `reset()` が必要です。

### 報酬

```text
5.0 * (前回目標距離 - 現在目標距離)
+ 1.0 * (cos(現在Yaw誤差) - cos(前回Yaw誤差))
- 0.1 * dt
+ 成功時20.0
- 衝突時20.0
```

`info.reward_components` に `position_progress`、`orientation_progress`、`time`、`success`、`collision` を記録します。`info` は成功・衝突・時間切れ、実/目標速度、位置/Yaw誤差、終了理由、車軸中心の累積軌道長も含みます。把持可能性の報酬・IK計算はPhase 1にはありません。

## PPO学習

以下は実行用コマンドです。実装作業中に長時間学習は実行していません。

```powershell
python -m reserch_test.rl.train_ppo --config runs/phase1_config.json --scene runs/scene.json --output runs/phase1_run --total-timesteps 200000 --seed 42 --device auto --check-env
tensorboard --logdir runs/phase1_run/tensorboard
```

`MlpPolicy`、デフォルト層幅64×64、rollout 1024、batch 64、学習率3e-4。`--device cpu` / `--device cuda` も指定可能です。学習と定期評価はいずれも描画しません。

出力:

- `experiment.json`：解決済みの環境・報酬・PPO設定、シーン、観測名、seed。
- `monitor.csv`：学習エピソード結果。
- `tensorboard/`：学習ログ、報酬成分、位置/Yaw誤差。
- `checkpoints/`：定期モデル。
- `best/best_model.zip`：定期評価の**平均報酬**が最良のモデル。
- `evaluations/`：評価履歴。
- `final_model.zip`：最後のモデル。Ctrl+C時は `interrupted_model.zip`。

出力先は空のディレクトリを使用します。PPOは完全なrollout単位で更新するため、実際のステップ数は指定値を超える場合があります。短い学習でも完了すれば少なくとも1回は評価・チェックポイント保存が行われるよう頻度を調整します。

seedはPython/NumPy/PyTorchと環境に設定します。同一ソフトウェア・CPU条件での再現性を重視していますが、GPUやライブラリ版をまたぐビット単位の一致は保証しません。学習の収束・成功率はまだ検証していません。

## 方策評価

```powershell
python -m reserch_test.rl.evaluate_policy --model runs/phase1_run/best/best_model.zip --episodes 20 --seed 1000 --output runs/phase1_eval.json --episodes-csv runs/phase1_episodes.csv
```

モデルの隣または1つ上のディレクトリの `experiment.json` を自動使用します。別の設定は `--config`、シーンの上書きは `--scene`。変更した机形状への汎化は保証しません。

JSONには集計とエピソード別結果を保存します。成功率、衝突率、時間切れ率、成功時平均時間、平均車軸軌道長、最終位置・Yaw誤差、到達時の並進/角速度を含みます。成功がない場合の成功時平均値は `null`。到達並進速度は符号付き平均と絶対値平均の両方を保存します。

デフォルトシーンと開始姿勢は固定なので、決定的な方策の評価を繰り返すと同じ結果になります。分布上の評価をする場合は、設定の開始・目標jitterを変更して学習・評価してください。

### 規則ベースとの比較

```powershell
python reserch_test/trajectory_environment.py generate --scene runs/scene.json --side right --output runs/rule.csv
python -m reserch_test.rl.evaluate_policy --model runs/phase1_run/best/best_model.zip --baseline-csv runs/rule.csv --episodes 5 --output runs/comparison.json
```

比較時は**規則軌道の開始姿勢と同じ目標姿勢**に方策のresetを固定します。シーンが異なればエラーにします。規則軌道にも同じTask 1の成功閾値と15秒の上限を適用します。規則軌道は元の入力のまま再生し、速度・加速度制限の遵守は別フィールドに報告します。規則軌道を勝手に加速度制限して別経路に変えることはしません。元の低速迂回軌道が15秒以内に完了するとは限りません。

## 方策軌道のCSV出力・可視化

```powershell
python -m reserch_test.rl.export_trajectory --model runs/phase1_run/best/best_model.zip --seed 1000 --output runs/policy.csv
python reserch_test/trajectory_environment.py replay runs/policy.csv
```

任意の開始・目標を指定する場合は、exportに `--initial-pose X Y YAW --goal-pose X Y YAW` を追加します。

CSVは既存の `(t,x,y,yaw,v,omega)` 仕様です。**行iの速度は加速度制限後に区間 `[t_i,t_(i+1))` で実際に保持した入力**です。前の区間の入力や目標速度ではありません。各区間を既存の運動学で積分して次の行と一致することを検証できます。

最終行の `v,omega` は既存仕様に従い0です。これは**終端マーカーであり、その時点で実速度が0になったことを意味しません**。成功時の実速度はメタデータ `episode.arrival_speed_m_s` / `arrival_yaw_rate_rad_s` と評価JSONに保持します。

`arm_mode=fixed` と固定関節値をCSVメタデータに保存します。既存ビューはこの情報がある場合のみ腕を固定し、従来のIK追従CSVの再生は従来どおりです。

## テスト

```powershell
python -m unittest discover -s reserch_test -p test_rl_phase1.py
python -m unittest discover -s reserch_test -p test_trajectory_environment.py
python -m py_compile reserch_test/rl/__init__.py reserch_test/rl/configs.py reserch_test/rl/task_core.py reserch_test/rl/base_trajectory_env.py reserch_test/rl/policy_tools.py reserch_test/rl/train_ppo.py reserch_test/rl/evaluate_policy.py reserch_test/rl/export_trajectory.py
```

Gym/SB3導入後は上のテストにGym API・RGB描画・SB3 `check_env` が含まれます。`--check-env` を指定した学習CLIでも学習開始前に検証します。

Phase 1の初回実装時にはRL依存が未導入で、数値処理と既存ビュー互換性の14件を実行し、Gym API・RGB描画・SB3 `check_env` の3件はスキップしていました。その後のTask 1-A追加時には依存が導入されており、17件全てと既存環境9件が成功しました。実装作業中に長時間学習や大量エピソード評価は実行していません。

公式API参照: [Gymnasium Env](https://gymnasium.farama.org/api/env/)、[SB3 custom environment](https://stable-baselines3.readthedocs.io/en/master/guide/custom_env.html)、[SB3 callbacks](https://stable-baselines3.readthedocs.io/en/master/guide/callbacks.html)。

## 今後の課題

- Task 1-Aの障害物配置で、元の報酬による収束・成功率・ハイパーパラメータを評価する。
- Task 2：停止せず指定速度での通過。Task 3：把持可能時間・アームとの協調。
- 机形状ランダム化をする際の観測拡張、より広い初期状態分布。
- 現在のサンプリング衝突判定を超える連続衝突検出、アームの自己/環境衝突。
- 実機に向けた遅延、速度追従、スリップ、物理モデルの検討。
