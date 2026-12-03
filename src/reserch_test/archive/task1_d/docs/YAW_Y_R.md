# 初期Yaw幅と目標Yaw：Y/R 6条件

P2の報酬・10秒・44D・行動空間・PPOハイパーパラメータを維持。
初期距離0.2～0.5 m一様、位置方位一様、停止開始。
初期Yawはゴール方向から±15/30/60度一様。
Y系列の目標Yawは初期位置からゴールへの方位、R系列は初期車体Yaw。
同じ幅のY/Rは同じ乱数列で位置・初期Yaw・速度を完全一致させ、目標Yawのみ変更。
幅をまたぐ条件でも位置・偏差の正規化乱数は共通。
旧設定の既定値±5度/initialは変えない。

新設定6件：`experiments/task1_d_yaw_{y15,r15,y30,r30,y60,r60}.json`。
追加の共通設定はterminal_yaw_deviation_degとterminal_goal_yaw_modeだけ。

## 保存済み初期状態

`runs/task1_d_yaw_experiment/states.json`は各条件32状態（seed4000～4031）。
各条件の`Y15_states.json`等は既存の固定プローブcallbackで読める形式。
開始姿勢・ゴール姿勢・44D観測を保存。初期速度0は観測index4/5に記録。

再生成時は新しい出力先を使用：

```powershell
python -m reserch_test.rl.yaw_experiment prepare --output-dir runs/task1_d_yaw_experiment_new --count 32
```

## 学習前評価

```powershell
python -m reserch_test.rl.yaw_experiment baseline --states runs/task1_d_yaw_experiment/states.json --output-dir runs/task1_d_yaw_baseline_new --episodes 20
```

今回の結果は `runs/task1_d_yaw_baseline`。
すべての条件で同じseed42・同じネットワーク初期化の未学習PPO。
未学習Gaussianの決定的平均出力と確率的サンプル出力を区別する。
これは毎ステップ一様ランダム行動ではない。確率出力はエピソードseedでTorch RNG固定。
比例制御はゴール相対方位へP旋回、方位誤差が0.4 rad未満ならP前進（上限0.3 m/s）、
位置誤差0.075 m未満なら並進0・目標YawへのP旋回。角ゲイン2.0、前進ゲイン1.2。
全て既存coreの速度/加速度/差動二輪制約を通す。机・障害物なし。
比例制御はこの初期分布に対する解の存在確認であり、障害物回避ベースラインではない。

各条件20エピソード×3方策、計360エピソードを学習前診断として実行。
結果：

|条件|未学習決定的|未学習確率的|比例制御|
|---|---:|---:|---:|
|Y15|60%|45%|100%|
|R15|90%|50%|100%|
|Y30|35%|40%|100%|
|R30|50%|35%|100%|
|Y60|25%|15%|100%|
|R60|30%|15%|100%|

Y60決定的の初期偏差0～15度は5/6成功、15～30度0/3、30～60度0/11。
R60決定的では同じビンで6/6、0/3、0/11。件数が小さく閾値の断定はできない。
全エピソード指標はcomparison.csv/episodes.csv、角度別はangle_bins.csv。
新規3件と既存21件の計24単体テスト、構文チェックが成功。
初期距離が成功許容値より大きいので全条件の初期同時成功率は0%。
R系列では初期Yaw条件が元から成立する。yaw_condition_achieved（途中一度でも成立）は
Rで容易に100%になるため、final_yaw_conditionも必ず併せて見る。

## 学習コマンド（未実行）

```powershell
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/task1_d_yaw_y15.json --output runs/task1_d_yaw/Y15_run --total-timesteps 200000 --save-initial-model --position-probes runs/task1_d_yaw_experiment/Y15_states.json
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/task1_d_yaw_r15.json --output runs/task1_d_yaw/R15_run --total-timesteps 200000 --save-initial-model --position-probes runs/task1_d_yaw_experiment/R15_states.json
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/task1_d_yaw_y30.json --output runs/task1_d_yaw/Y30_run --total-timesteps 200000 --save-initial-model --position-probes runs/task1_d_yaw_experiment/Y30_states.json
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/task1_d_yaw_r30.json --output runs/task1_d_yaw/R30_run --total-timesteps 200000 --save-initial-model --position-probes runs/task1_d_yaw_experiment/R30_states.json
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/task1_d_yaw_y60.json --output runs/task1_d_yaw/Y60_run --total-timesteps 200000 --save-initial-model --position-probes runs/task1_d_yaw_experiment/Y60_states.json
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/task1_d_yaw_r60.json --output runs/task1_d_yaw/R60_run --total-timesteps 200000 --save-initial-model --position-probes runs/task1_d_yaw_experiment/R60_states.json
```

warm-startなし、各条件独立したPPOインスタンス。同じseedによる対応比較。
固定32観測の生mean/std/停止側飽和率を既存fixed_probe_metrics.csvとTensorBoardへ保存。
通常の評価間隔10000ステップと学習前後に、同じ先頭20状態の成功率・誤差も記録。

## 学習後評価

```powershell
python -m reserch_test.rl.yaw_experiment evaluate --states runs/task1_d_yaw_experiment/states.json --runs-dir runs/task1_d_yaw --episodes 20 --baseline-report runs/task1_d_yaw_baseline/summary.json --output-dir runs/task1_d_yaw_evaluation
```

各条件の`final_model.zip`をロード。基準と同じ先頭20状態を再使用。
`comparison.csv/summary.json`：成功率、途中の位置/Yaw達成率、終端位置/Yaw条件率、
最終誤差、平均時間・軌道長・実速度0時間割合、固定観測集合での停止側mean飽和率。
比例制御はGaussianを持たないので飽和率はnull。
`before_after.csv`は指定した学習前レポートと学習後を並べる。
`angle_bins.csv`は初期偏差絶対値0～15、15～30、30～60度の成功率と件数。
各条件・方策の全エピソードtrace CSV、先頭1軌道図・誤差時系列図も保存。
位置/Yaw達成率は同時成立ではないので、最終成功率と区別する。

## 制限

20試行では角度別ビンの件数が小さい。特定角度を学習難易度の閾値と断定しない。
未学習決定的方策の成功は、初期化がほぼ前進出力になることと初期配置の組み合わせ。
学習後に角度依存性が改善するかは未検証。複数学習seedでの再現が必要。
物理的な接触・転倒・把持・LiDAR欠測は扱わない。
