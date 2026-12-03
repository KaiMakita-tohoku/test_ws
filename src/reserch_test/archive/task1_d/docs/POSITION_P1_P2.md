# 位置補正と姿勢報酬 P1/P2

P3（元のterminal_only設定）と既存モデル・結果は変更しない。
P1/P2は10秒、障害物なし、距離[0.2,0.5] m一様、位置方位一様。
初期Yawはゴールへの方位±5°一様、ゴールYawは初期Yawに一致。
初期速度は0、44D生SI観測、行動空間とPPO設定は共通。

新設定：`experiments/task1_d_position_p1.json` と `task1_d_position_p2.json`。
追加フラグの既定値は旧動作を保持する。
P1はorientation_progress/near_goal_orientation_weightを0にし、位置のみで成功。
P2は位置進捗係数5を維持し、既存のorientation係数1・near-goal係数4・半径0.6を使用。
両方とも既存の時間ペナルティ0.1/s、成功報酬20を共通に保持する。
「位置報酬のみ」は姿勢整形なしを意味し、時間・終端成功報酬まで消すものではない。
P1/P2で成功の意味が違うのでposition_condition_achieved（途中一度でも位置条件を達成）も比較する。

## 準備・報酬診断

生成済み：`runs/task1_d_position_p1_p2/states.json`、128状態。

```powershell
python -m reserch_test.rl.position_experiment prepare --output-dir runs/task1_d_position_p1_p2_new --count 128
```

両環境を同じseedで初期化し、全観測・開始姿勢の完全一致を検証して保存。
最初の3状態へ停止/最大前進/低速前進/左旋回/右旋回を毎回resetして1ステップずつ適用。
速度・角加速度制限、車軸オフセットを含む実core.stepの結果をreward_probe.csvへ保存。
低速前進はa_v=−0.9（目標0.03 m/s）。最大前進は目標0.6、初回実速度0.08 m/s。
旋回はv=0、初回実角速度±0.2 rad/s。根元位置は車軸オフセットによりわずかに変化する。

seed3000での合計報酬：

|行動|P1|P2|
|---|---:|---:|
|停止|−0.010000|−0.010000|
|最大前進|+0.029998|+0.029998|
|低速前進|+0.004999|+0.004999|
|左旋回|−0.009966|−0.010697|
|右旋回|−0.009963|−0.010693|

P1の位置整形は5*(D_old−D_new)。P2の姿勢整形は
cos(e_new)−cos(e_old)+4*(C_old−C_new)、C=exp(−(distance/0.6)^2)*(1−cos(e))。
コードは単純なポテンシャル差分で、gamma*Phi(next)−Phi(current)ではない。
報酬式に割引率は含まれないが、PPOの将来報酬割引gamma=.99は共通に使用する。
この報酬が割引MDPで方策不変性を保証するとは主張しない。今回は式を変更しない。
初期Yaw一致・直進では姿勢コスト0なので前進報酬は両条件で一致。
一段の診断は全軌道での報酬競合の否定・証明にはならない。

## 学習：新規初期化（未実行）

```powershell
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/task1_d_position_p1.json --output runs/task1_d_position_p1_run --total-timesteps 200000 --save-initial-model --position-probes runs/task1_d_position_p1_p2/states.json
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/task1_d_position_p2.json --output runs/task1_d_position_p2_run --total-timesteps 200000 --save-initial-model --position-probes runs/task1_d_position_p1_p2/states.json
```

warm-startを指定しない。同じseed42、同じ要求ステップ数（PPOロールアウト単位で端数切上げ）。
任意のposition-probesを指定した場合のみ固定プローブcallbackを有効化。
学習前・通常評価間隔（10000）・学習終了時に固定128観測の生mean/std/飽和率/前進率を計算し、
先頭20初期状態で決定的方策を評価して成功率・最終位置/Yaw誤差・位置条件達成率を記録する。
`fixed_probe_metrics.csv`とTensorBoard `fixed_probe/*`へ保存。
プローブは独立環境で実行し、学習環境の状態やランダムな初期化列は変更しない。
プローブ分の実行時間は増えるが学習ステップ数には数えない。

```powershell
python -m reserch_test.rl.position_experiment plot-monitor --runs runs/task1_d_position_p1_run runs/task1_d_position_p2_run --output runs/task1_d_position_p1_p2_monitor.png
```

## 最終評価：共通20初期状態

```powershell
python -m reserch_test.rl.position_experiment evaluate --states runs/task1_d_position_p1_p2/states.json --models runs/task1_d_position_p1_run/final_model.zip runs/task1_d_position_p2_run/final_model.zip --episodes 20 --output-dir runs/task1_d_position_p1_p2_eval
```

20以上を要求する。上限は保存状態数。学習量を揃えるためfinal_modelを使う。
`comparison.csv/summary.json`：成功率、途中位置条件達成率、最終位置条件率、最終誤差、
軌道長、実速度0の時間割合、固定観測の並進分布統計。
`P1/P2_episodes.csv`：各エピソード結果。
`P1/P2_NNN_trace.csv`：全エピソードの位置/Yaw誤差・行動・報酬時系列。
`P1/P2_errors.png`：最初のエピソードの誤差等。
`P1/P2_path_NN.png`：最初の3エピソードを各々正しいゴールYawで描画。
観測集合の停止側飽和率とロールアウトのゼロ速度滞在率は異なる指標。

## 制限

P3の初期分布はP1/P2と違うので、E1/E2結果との比較は参考値。
P1/P2は報酬に加えて成功条件も異なり、成功時の打切りとボーナスの影響がある。
したがって差のすべてを姿勢整形だけの因果効果と解釈しない。
今回学習は未実行。単一学習seedの結果は追加seedでの検証が必要。
2D運動学モデルであり、把持・接触・転倒の物理は扱わない。
