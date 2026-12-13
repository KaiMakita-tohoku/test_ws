# ppo

Updated: 2026-12-13
Status: current
Use: ppo

v23は単一Actor、4 Critic Head、PopArt、独立Optimizer、共通clipのPCGrad。GAEは実報酬単位。

Source: src/reserch_test/reward_redesign_v23/algorithm23.py

v24 C/DはPPOバッファに潜在Gaussianのサンプルを保存する。実行時のみtanhを用い、学習時のlog-probは安定なJacobianを含む。A/Bは旧log-probとclipを維持する。

Source: src/reserch_test/reward_redesign_v24/distribution24.py
