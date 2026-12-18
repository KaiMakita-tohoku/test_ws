# C-IR-Auto-Forward-v4 の STEP_DISTANCE_WEIGHT のOptuna探索

`../reproduction_C_inequality_retreat_auto_forward_v4_gpu.ipynb` のコードをそのまま使います（Notebookは変更しません）。

## 流れ
1. Notebookのセル1〜8を実行します。セル8の学習前CUDA照合と、学習構成の短縮検証も含みます。照合はNotebookの既定値（重み0.03）で行います。
2. 試行ごとに `STEP_DISTANCE_WEIGHT` だけを変え、短い予算で学習します。そのあと決定的評価を100話（seed 31000+i）行います。
   - 重みは報酬に線形に入るだけで、物理と学習経路は変わりません。
3. 最初の試行はv4の既定値0.03です。探索範囲は既定で0.01〜1の対数一様です。

## 目的関数
報酬の大きさは重みで変わるので、報酬ではなくタスクの結果で評価します。

  成功率 ＋ 0.1×把持率 ＋ 0.01×自動閉鎖が起きた話の率 ＋ 0.01×近さ

- 近さは、最終の手先と物体の距離 d から mean(clip(1−d/1 m, 0, 1)) で求めます。
- 危険終了率と最終距離の中央値は、記録だけします。

## 実行
```bash
cd src/reserch_test
../../.venv/bin/python paper_reproduction_forward_auto_v4_optuna/optuna_c.py --trials 12 --trial-timesteps 1000000
```
- 結果は `paper_reproduction_inequality_runs/optuna/<study>/` に出ます（study.db、trial_XXXX/、trials.csv、summary.json）。
- 同じコマンドで再開できます。設定が違う場合は `--study` で別名にする必要があります。
- 再開時は、TPEの乱数seedを「seed＋既存の試行数」にします。同じ提案が繰り返されないようにするためです。
- `--smoke` は配線の確認用です。CUDA照合を省くので、結果を使ってはいけません。
