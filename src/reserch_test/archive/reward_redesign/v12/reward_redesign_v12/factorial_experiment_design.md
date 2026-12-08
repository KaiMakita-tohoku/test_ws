# 2×2比較

| 条件 | 報酬 | 探索 |
|---|---|---|
| V12-A | Record-positive | 独立ガウス |
| V12-B | Record-positive | gSDE 4 step |
| V12-C | Record-positive＋乖離0.20 m・係数0.5 | 独立ガウス |
| V12-D | Record-positive＋乖離0.20 m・係数0.5 | gSDE 4 step |

A→BとC→Dは探索差、A→CとB→Dは報酬差。共通20評価seed 20000〜20019の決定論的評価を使用。各65,536遷移、64並列×64 step、16更新、32,768と65,536で評価。学習seed42、γ=.995、既存gentleとMLPを維持。各条件は新規に初期化。条件開始前に詳細設定を表示し `factorial_plan.json` に保存する。初期重みハッシュと周辺行動のRMS標準偏差、分布ごとのlog_stdは `initialization_receipts.json`。報酬絶対値を性能比較から外し、4辺の評価差を `paired_factorial_effects.json` に保存する。

候補を長い予算で確認するときは利用者が選ぶ。262,144・1,003,520遷移の独立新規学習を用意した。今回の短比較の保存モデルを途中から読み込む機能ではない。
