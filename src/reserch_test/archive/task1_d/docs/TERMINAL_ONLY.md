# 現在角速度感度と終端整列専用学習

既存モデル、既存実験JSON、既存診断を保持する。長時間学習は自動実行しない。

## オフライン感度診断

```powershell
python -m reserch_test.rl.angular_sensitivity --model runs/task1_d_alignment_run/best/best_model.zip --observations runs/task1_d_oscillation_diagnosis/summary.json --output-dir runs/task1_d_angular_sensitivity_new
```

保存された周期2観測の各々についてindex 5（現在角速度）だけを−0.3～+0.3 rad/s、0.001刻みで置換する。
既存44次元観測はSI単位の生値で、既存train_ppoはVecNormalizeを使用しない。
PPO.predictへ生値を渡し、ネットワーク内部処理はそのまま通す。外部で正規化したモデルは対象外。
他の状態、前回行動、LiDARを固定し、環境は更新しない。
CSVに正規化行動と1.2倍した目標角速度、JSONに符号反転境界の区間を記録。

今回の結果 `runs/task1_d_angular_sensitivity`：

|固定観測|入力−0.1の角速度指令|入力+0.1の角速度指令|
|---|---:|---:|
|0|−0.45863|−0.46417|
|1|+0.46470|+0.45430|

単位rad/s。両観測とも範囲内で出力符号の反転なし。
現在角速度単独の切替感度が周期2振動を引き起こす説明は支持されない。
実閉ループでは複数の入力が同時に変化している。前回行動と現在角速度の単独介入で
説明できないため、今後は前回並進行動、ゴール相対位置、Yaw、LiDARなどの複合感度を調べる余地がある。
オフライン反実仮想は学習データ分布外にもなり得るため、因果原因の完全な特定ではない。

## 終端整列専用設定

`experiments/task1_d_terminal_only.json`：10秒、forward-only、同じ速度/加速度制限、44次元。
ゴール固定。初期距離を[0.05, 0.5] mで一様、方位とYaw誤差を[−π,π]で一様に抽選。
距離一様なので面積一様ではない。すでに位置/Yawが同時成立する抽選は棄却する。
明示start_poseが初期成功ならValueError。初期v/omegaは0。seedで再現可能。
既存のnear-goal alignmentと同じ報酬係数を使用し、フィルタは使用しない。
経路距離providerは障害物のない場合の正確な直線距離。姿勢ポテンシャル、衝突優先、同時成功判定は共通処理。
Sceneのtable_enabled=falseにより机を衝突・LiDAR・描画から除外し、全LiDAR値は5 m。
机のダミー寸法は既存Scene形式の互換性のため保存するが、物理的障害物として使用しない。
旧Sceneの省略値はtable_enabled=true。旧設定はterminal_only=false。

## 学習

```powershell
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/task1_d_terminal_only.json --warm-start runs/task1_d_alignment_run/best/best_model.zip --output runs/task1_d_terminal_only_run --total-timesteps 200000 --check-env
```

ステップ数は例。既存のwarm-start処理を再利用し、出力先は新規ディレクトリ。
44次元のモデルはロード可能だが、全LiDARが未検出になる分布へ適応する。
終端専用学習によって元の障害物回避能力が低下する可能性がある。

## 評価・可視化

```powershell
python -m reserch_test.rl.evaluate_policy --model runs/task1_d_terminal_only_run/best/best_model.zip --episodes 20 --output runs/task1_d_terminal_only_eval.json --episodes-csv runs/task1_d_terminal_only_episodes.csv --plot runs/task1_d_terminal_only_paths.png --plot-max-episodes 3 --terminal-plot runs/task1_d_terminal_only_terminal.png --terminal-csv-dir runs/task1_d_terminal_only_csv
```

成功率・最終位置/Yaw誤差・時間に加え、angular_command_sign_flip_rateとactual_yaw_rate_std_rad_sをエピソード/集計へ保存。
反転率は全エピソードの非初期隣接指令の積が−1e-12未満となる割合。
終端誤差グラフとCSVは既存terminal diagnosticsを使用する。

元の机配置での回帰評価は必ず元設定を明示する：

```powershell
python -m reserch_test.rl.evaluate_policy --model runs/task1_d_terminal_only_run/best/best_model.zip --config reserch_test/rl/experiments/task1_d_alignment.json --episodes 20 --output runs/task1_d_terminal_only_obstacle_eval.json --episodes-csv runs/task1_d_terminal_only_obstacle_episodes.csv --plot runs/task1_d_terminal_only_obstacle_paths.png --plot-max-episodes 1 --terminal-plot runs/task1_d_terminal_only_obstacle_terminal.png
```

本環境は2D運動学モデルであり、把持、接触、転倒の物理を再現しない。
訓練未実行のため終端整列の学習成立は未確認。幾何経路距離は姿勢制約を含まない。

## 短時間の確認結果

新規5テストと既存51テストが成功（既存の直接importを含むテストにはreserch_testをPYTHONPATHへ追加）。
構文チェックも成功。ウォームスタート試験は未学習モデルの保存・ロード・predictのみでlearnは実行しない。
既存モデルを新設定で1エピソードだけ動かした出力確認は `runs/task1_d_terminal_only_smoke*`。
seed1000では成功なし・時間切れ、最終位置誤差0.15679 m、Yaw誤差1.78205 rad。
これは出力経路の動作確認で、集中学習後の性能評価ではない。
