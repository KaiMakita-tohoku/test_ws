# 終端整列 E1/E2

E1は新規初期化、E2は最初の迂回モデル `runs/task1_d_run/best/best_model.zip` から追加学習。
姿勢報酬追加後・終端専用追加後のモデルはE2に使用しない。
元モデル・設定は変更しない。生成ファイルは `runs/task1_d_terminal_e1_e2`。

両設定の環境・PPO dataclassの一致、E2の入力パス、学習ステップ数の一致をtrainラッパーが検査する。
既存のtrain_ppoを呼び、同じseed42、ネットワーク、PPOハイパーパラメータ、44D、速度変換、報酬を使う。
変更はtrain_ppoへの任意のstep-zeroモデル保存オプションのみ。
E2は既存warm-startと同様、重みとoptimizer stateを引き継ぐ。重みだけの効果に限定した比較ではない。
PPOはn_steps単位で学習するため要求200000に対し実際は200704ステップとなる。両条件で同じ。
訓練中の通常EvalCallbackの乱数列は固定状態集合による最終評価とは区別する。
厳密な比較には両者の `final_model.zip` を用い、bestモデル比較は補助評価にする。

## 初期分布

距離0.05～0.5 m一様、位置方位一様、Yaw誤差−π～π一様。初期v/omega=0。
10秒、障害物なし。初期に位置/Yaw同時成功なら再抽選する既存分布を保持。
128状態（seed2000～2127）の集計：位置条件12/128=9.375%、Yaw条件11/128=8.594%、同時条件0%。
位置誤差の最小/中央値/最大は0.05784/0.25809/0.49932 m。
Yaw誤差の最小/中央値/最大は−2.99776/−0.02074/+3.12957 rad。
車軸を固定して許容Yaw範囲内201姿勢を検査し、旋回のみで同時条件へ到達できる状態は12/128。
これは幾何学的可能性の有限サンプル近似で、方策による実行成功率ではない。
初期位置条件を満たさなくても車軸オフセットのため旋回で位置条件へ入る場合がある。

`states.json`に同一初期姿勢・ゴール・生44D観測を保存。
`initial_distribution.csv/png`と`initial_summary.json`に分布を保存。
学習中のreset分布を保存128状態へ制限するわけではない。

## 準備（すでに生成済み）

```powershell
python -m reserch_test.rl.terminal_comparison prepare --output-dir runs/task1_d_terminal_e1_e2_new --count 128 --seed 2000
```

以降は今回生成済みの `runs/task1_d_terminal_e1_e2` を使用。

## 学習（自動実行していない）

```powershell
python -m reserch_test.rl.terminal_comparison train --experiment-dir runs/task1_d_terminal_e1_e2 --condition E1 --output runs/task1_d_terminal_e1_run --total-timesteps 200000
python -m reserch_test.rl.terminal_comparison train --experiment-dir runs/task1_d_terminal_e1_e2 --condition E2 --output runs/task1_d_terminal_e2_run --total-timesteps 200000
```

両方新規出力先を使用。E2の入力はmanifestに元迂回モデルの絶対パスとして保存。
移動した場合は再prepare。既存出力は上書きしない。

## 行動分布監視

```powershell
python -m reserch_test.rl.terminal_comparison monitor --states runs/task1_d_terminal_e1_e2/states.json --runs runs/task1_d_terminal_e1_run runs/task1_d_terminal_e2_run --output-dir runs/task1_d_terminal_e1_e2_monitor
```

学習途中でも保存済みチェックポイントに対して実行できる（書込中zipの読込みは避ける）。
初期モデル、checkpoints、最終モデルをロードし、同じ保存128観測だけでオフライン比較。
実際のpolicy.num_timestepsを横軸にCSV/PNGを出力。チェックポイント間隔は既存10000ステップ。
並進mean/std、mean≤−1率、決定的前進率、確率的前進確率、角速度mean/stdを記録。
確率的前進確率はGaussianのP(a_v>−1)の解析値で、サンプル誤差なし。
決定的前進はmean>−1+1e-6。stdは観測間変動ではなくGaussian分布std。
新しい監視実行には新しい出力先を指定する。

## 同一状態セットでの評価

```powershell
python -m reserch_test.rl.terminal_comparison evaluate --states runs/task1_d_terminal_e1_e2/states.json --models runs/task1_d_terminal_e1_run/final_model.zip runs/task1_d_terminal_e2_run/final_model.zip --episodes 20 --output-dir runs/task1_d_terminal_e1_e2_eval
```

既存rollout_policyと環境を再利用し、終端環境と元の机配置を同時評価する。
終端は保存セットの先頭20状態を両モデルへ明示指定。机配置は元の固定初期状態なので20回同一条件。
全結果をepisodes.csv、比較平均をcomparison.csv/summary.json、軌道をE1/E2のterminal/obstacle PNGへ出力。
成功率（mean_success）、最終位置/Yaw誤差、軌道長、並進速度0の時間割合、
各ロールアウトでの並進生mean/std/停止側mean飽和率、角速度指令反転率を記録する。
ゼロ速度時間はOutgoing CSVの各区間の実速度で時間積分し、末尾ゼロ行は滞在時間に含めない。
固定観測セットでの分布監視と、各方策が訪れた状態での評価分布統計は別の値である。

## 制限

まだE1/E2を学習していないため性能や停止収束の原因の結論は出せない。
単一学習seedの比較なので、原因の一般化には複数学習seedでの再現が必要。
E1は障害物回避を訓練しないため、机配置での成功は期待・保証しない。
128状態の集計は母分布の推定であり、9.4%が一般的な成功率上限という意味ではない。
