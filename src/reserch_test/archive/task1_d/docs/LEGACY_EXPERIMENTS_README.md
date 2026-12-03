# Task 1-A：固定障害物回避

`task1_a.json` は既存のTask 1に**固定配置だけを追加するプリセット**です。環境、成功条件、PPO、報酬係数、15秒の制限、速度・加速度制限は従来と同じです。Task 1-A用の別の報酬や中間目標は有効にしていません。

| 要素 | 設定 |
|---|---|
| 車体開始姿勢 | `(-1.4, 0.0, 0.0)` |
| ゴール姿勢 | `(1.7, 0.0, 0.0)` |
| 机中心・Yaw | `(0.15, 0.0, 0.0)` |
| 机の全寸法 | `1.0 × 0.6 m` |
| 物体位置 | `(0.15, -0.2)`、把持基準高さ0.78 m。Task 1の報酬には使わない |
| ランダム化 | 開始・ゴールのjitterは全て0 |

設定ファイルに `environment`、`ppo`、`scene`、`preflight` をまとめています。将来の開始・ゴール分布は既存の `start_position_jitter`、`start_yaw_jitter`、`goal_position_jitter`、`goal_yaw_jitter` で設定できます。ただし現在の事前検証が確認するのは**公称の開始・ゴール**のみです。ランダム化範囲全体での到達可能性を保証するものではありません。机の寸法・Yawは今回も固定です。

## 学習前の検証

ワークスペース直下で実行します。

```powershell
python -m reserch_test.rl.preflight --config reserch_test/rl/experiments/task1_a.json --output runs/task1_a_preflight --plot runs/task1_a_preflight/reference.png
```

既存の本体・左右タイヤ輪郭とSAT衝突判定を使い、次を確認します。

1. 開始姿勢・ゴール姿勢が机と衝突しない。
2. `base_link` の開始からゴールへの直線補間は机と衝突する。
3. 既存の規則ベース生成器で机の下側を通過できる。
4. その参照軌道が差動二輪運動学を満たし、接触せず指定姿勢に到達する。

出力は `preflight.json`、既存形式の `preflight_reference.csv`、指定時のPNGです。通常の学習CLIでも、プリセットの `preflight.enabled=true` により**PPOの初期化・学習より前**に同じ検証を行います。失敗すれば学習を開始しません。学習runにも検証結果と参照CSVを保存します。

今回確認した結果は以下です。

- 開始・ゴール：接触なし。
- 直線：車体本体・左右タイヤとも机と衝突。
- 迂回参照：衝突なし。終端位置・Yawの誤差は数値丸め程度。
- 参照の運動学上の所要時間：約12.76秒。

これは既存の細分サンプリング（並進20 mm、旋回0.03 rad以下）による**幾何学・運動学的な確認**です。厳密な連続衝突証明ではありません。また、規則参照は入力切り替え時に加速度制限を課さないため、加速度制限込みで15秒以内に到達することや、PPOが学習できることを保証しません。その点はレポートに明記しています。

## 学習

```powershell
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/task1_a.json --output runs/task1_a_run --total-timesteps 200000 --seed 42 --device auto --check-env
```

プリセットにシーンが含まれるため `--scene` は不要です。以前の直線タスクの `runs/scene.json` を上書き指定しないでください。直線経路が通る配置に変更すると事前検証で検出されます。

既存の直線到達タスクは従来どおり実行できます。

```powershell
python -m reserch_test.rl.train_ppo --config runs/phase1_config.json --scene runs/scene.json --output runs/straight_new_run --total-timesteps 200000 --seed 42 --device auto
```

既存設定に `preflight.enabled` がなければ事前検証は追加されません。既存のモデル・学習結果・設定は変更していません。

## 評価と同一図上の表示

```powershell
python -m reserch_test.rl.evaluate_policy --model runs/task1_a_run/best/best_model.zip --episodes 20 --seed 1000 --output runs/task1_a_eval.json --episodes-csv runs/task1_a_episodes.csv --plot runs/task1_a_paths.png
```

成功率・衝突率・時間切れ率・成功時平均所要時間・平均車軸軌道長・最終誤差を従来どおり保存します。`--plot` は机、物体、ゴール、車体軌道を同じMatplotlib図へ保存します。`--show-plot` を加えると画面表示します。図にはデフォルトで先頭10エピソードまで載せ、`--plot-max-episodes` で変更できます。

固定シーン・固定初期状態・決定的方策なので、同じモデルでは複数回の軌道が重なることがあります。これは開始分布上の汎化性能を測る評価ではありません。

幾何学参照も同じ図で比較する場合:

```powershell
python -m reserch_test.rl.evaluate_policy --model runs/task1_a_run/best/best_model.zip --episodes 20 --output runs/task1_a_comparison.json --baseline-csv runs/task1_a_preflight/preflight_reference.csv --plot runs/task1_a_comparison.png
```

基準軌道に加速度制限を後付けすることはせず、遵守状況を別項目に報告します。学習の実速度と幾何学参照の時間をそのまま同一条件の性能として扱わないでください。

アニメーションは従来のCSV出力・再生機能を使用できます。

```powershell
python -m reserch_test.rl.export_trajectory --model runs/task1_a_run/best/best_model.zip --output runs/task1_a_policy.csv
python reserch_test/trajectory_environment.py replay runs/task1_a_policy.csv
```

## 報酬拡張への備え

今回も位置進捗は `5 * (前回のユークリッド距離 - 現在のユークリッド距離)` です。障害物を避ける際に一時的にゴールから遠ざかる動きを、今の報酬で学べるかを調べる実験です。

`Task1Core.position_potential(pose)` を独立したフックにしました。現在は負のユークリッド距離のみを返します。将来、ここを障害物を考慮した経路距離や中間目標用ポテンシャルへ差し替えられます。成功判定の `goal_errors()` は別なので、報酬を拡張しても最終ゴール判定と混同しません。プリセットにはこれらを有効にする設定を追加していません。

## 短時間の検証

```powershell
python -m unittest discover -s reserch_test -p test_task1_a.py
python -m unittest discover -s reserch_test -p test_rl_phase1.py
python -m unittest discover -s reserch_test -p test_trajectory_environment.py
```

今回、新規7件・Phase 1の17件・既存環境9件が成功しました。Phase 1のテストにはGym API・SB3 `check_env` も含まれます。長時間のPPO学習・学習済みモデルの大量評価は実行していません。
