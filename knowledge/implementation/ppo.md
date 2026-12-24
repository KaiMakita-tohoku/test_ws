# ppo

Updated: 2026-12-13
Status: current
Use: ppo

v23は単一Actor、4 Critic Head、PopArt、独立Optimizer、共通clipのPCGrad。GAEは実報酬単位。

Source: git efd18901:src/reserch_test/reward_redesign_v23/algorithm23.py

v24 C/DはPPOバッファに潜在Gaussianのサンプルを保存する。実行時のみtanhを用い、学習時のlog-probは安定なJacobianを含む。A/Bは旧log-probとclipを維持する。

Source: git efd18901:src/reserch_test/reward_redesign_v24/distribution24.py

v25 GPU警告の発生元は独自StablePPOの初期重み生成に使う一時的な標準SB3 PPO（ActorCriticPolicy）。実学習はStablePPO/StablePolicy。SB3の警告は実測の性能比較を行わない。デバイス選択の判断には同一Checkpointの短時間ベンチマークを使い、本学習中のデバイスを変更しない。

Source: git efd18901:src/reserch_test/reward_redesign_v25/runs/reports/device_benchmark.md

v26は元のGaussian生行動と旧log-probをPPOに用いる。Filter後の正規化指令、物理台車指令、介入情報は別のrollout項目として保存する。前回行動観測はFilter後の正規化指令を保持する。

Source: git efd18901:src/reserch_test/reward_redesign_v26/runner26.py

v27のE1〜E3は、初期Actorの固定座標で正規化した生行動履歴をカルマン条件付けし、そのシフト・標準偏差比を各ステップのPPOデータに保存する。生行動の条件付きGaussian log-probを再計算する。環境観測およびCritic入力幅は147次元。履歴推定は保存された行動系列と固定座標の関数なので、Actor重みの更新で過去の尤度条件は変化しない。

Source: git efd18901:src/reserch_test/reward_redesign_v27/colored27.py

## v31 rollout境界再開と希少イベント診断

v31は既存V25-A学習器を使用し、rollout終端でモデル、Optimizer、gSDE行列、乱数、VecEnvと個々のC2参照状態を保存する。C2の係数メモ化は再構築。実ミニバッチの生行動ratioとclip発動、更新後の周辺Gaussian尤度を別ファイルに記録する。ロールアウトの自然イベントは診断履歴にのみ保存。時間予算は個別承認された累積Stageを上限とする。

Source: git efd18901:src/reserch_test/reward_redesign_v31/runner31.py
