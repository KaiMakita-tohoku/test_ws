# R30/R60途中モデルと最終モデル

既存モデル・設定・報酬・行動空間を変更せず評価した。学習は実行しない。

```powershell
python -m reserch_test.rl.checkpoint_regression --output-dir runs/task1_d_checkpoint_regression_new
```

主比較は実在するR30 `ppo_170000_steps.zip`、R60 `ppo_160000_steps.zip`と各final_model（200704steps）。
比較前後でモデルのSHA256が一致。R30の160000/180000、R60の150000/170000も同じ32観測で分布比較。
近傍モデルの成功率推移は既存fixed_probe CSVを使用し、新規100状態での評価は主比較4モデルのみ。
ないモデルはmissing_modelsへ記録し、再現したとは扱わない。

## 評価状態

Aは元の監視用32状態の先頭20状態、seed4000～4019。
Bは同じ初期化分布からseed100000～100099で独立生成した100状態。
いずれもモデル間で開始姿勢・目標姿勢を完全共通化しJSONへ保存。
Bを方策更新には使用しない。連続ランダムresetで訓練していたため、学習時の全訪問状態との
完全非一致までは証明できないが、監視・モデル選択に使用していなかった独立seed集合である。
本診断は4モデル×120状態の計480エピソード。決定的方策。

|条件/モデル|固定20成功率|新規100成功率|固定20位置達成率|新規100位置達成率|
|---|---:|---:|---:|---:|
|R30 170k|70%|61%|70%|61%|
|R30 final|0%|0%|0%|0%|
|R60 160k|40%|30%|40%|30%|
|R60 final|0%|0%|0%|0%|

Yaw条件を一度でも満たす割合は全比較で100%（R系列では初期からYaw条件成立）。
終端Yaw条件率はR30途中95%/98%、最終100%/100%、R60途中85%/74%、最終60%/74%（固定/新規）。
途中モデルは実際に移動するが最終モデルは位置条件前で停止する。
新規100状態の最小隙間等の幾何学診断は今回対象外（障害物なし）。

## 同一32観測での行動分布

|条件/モデル|並進mean|並進Gaussian std|mean≤−1|決定的前進率|角速度mean|角速度Gaussian std|
|---|---:|---:|---:|---:|---:|---:|
|R30 170k|−0.672|0.826|0%|100%|−0.111|0.597|
|R30 final|−1.029|0.799|84.4%|15.6%|−0.032|0.564|
|R60 160k|−0.749|0.802|0%|100%|+0.016|0.735|
|R60 final|−0.839|0.725|9.4%|90.6%|−0.187|0.649|

R60は初期観測の飽和率だけでは説明しきれない。最終モデルの新規100状態での実停止時間率は64.8%。
R30最終の同値は99.7%。走行中の状態変化も停止への退行に関与する。

## 退行時期と学習ログ

R30：170k成功70%→180k 0%→190k15%→200k0%。最終の固定観測飽和率84.4%。
R60：160k40%→170k0%、190k30%へ一時回復→200k0%。単調な退行ではなく更新に伴う性能変動。
最初の成功率低下は初期観測飽和が大幅に増えるより先なので、飽和だけを唯一の原因とは断定しない。

TensorBoardからepisode reward、policy_gradient_loss、value_loss、entropy_loss、approx_kl、clip_fractionを
生のタグ・記録step・ファイルと共にCSVへ抽出。未記録のentropyそのものは復元しない。
成功率・位置条件達成率・飽和率は固定プローブCSVの実記録stepを優先。
TensorBoardはdumpのタイミングが異なるので、各stepの補間や欠測復元は行わない。
R30のrollout報酬平均は169984で9.14、200704で13.36と上がる一方、決定的固定評価は悪化。
訓練中の確率的ロールアウト平均報酬と、決定的成功率は同じ指標ではない。
R60の200000付近のapprox KLは約0.0218だが、記録されたKL等だけで退行原因は断定できない。

## 出力

`runs/task1_d_checkpoint_regression`：

- comparison.csv / episodes.csv / summary.json：評価集計、個別結果、実在モデルとhash。
- distributions.csv / distribution_comparison.png：同じ固定32観測での分布。
- R30/R60_training_scalars.csv / training.png：損失・報酬と成功率/停止飽和率の同一step軸。
- seed4000/4002のpaired.png：途中モデルの成功例と失敗例を最終モデルと重ねる。
- paired CSV：既存再生形式。末尾速度0は既存仕様の終端マーカー。

## 今後の成功率優先モデル保存

新規オプション `--selection-states`。指定しなければ従来の動作のまま。
選択評価は独立環境の決定的ロールアウトで、状態を訓練バッファへ入れない。
既存の平均報酬best保存も維持し、それとは別に成功率優先のモデルを保存。
比較順：成功率 → 途中位置条件達成率 → 小さい最終Yaw誤差 → 小さい最終位置誤差。

```powershell
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/task1_d_yaw_r30.json --output runs/task1_d_yaw/R30_selection_run --total-timesteps 200000 --save-initial-model --position-probes runs/task1_d_yaw_experiment/R30_states.json --selection-states runs/task1_d_checkpoint_regression/R30_selection_states.json
```

R60もconfig/output/probes/selectionをR60へ変更する。
選択用はseed900000～900031の32状態。監視20/32・診断新規100とは別集合。
監視集合との重なりはCLIで拒否。訓練resetとの完全非一致は連続分布のため保証しない。
`success_selection/evaluations.csv`とTensorBoard `heldout_selection/*`へ記録。
改善ごとに `best_step_NNNNNNNNN.zip` を新規保存し、既存モデルを上書きしない。
`best.json`に現在の最良モデルの参照・選択基準・状態JSONパスを記録。
この選択集合は検証用であり、最終性能の独立テスト集合とは区別する。
単一seedの結果であり、複数seedや報酬変更の効果は未検証。
