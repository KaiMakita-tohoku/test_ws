# reward

Updated: 2026-12-13
Status: current
Use: reward

報酬はv23実行設定とv22 DistanceReward実装を照合。

Source: git efd18901:src/reserch_test/reward_redesign_v22/rewards22.py

v28ではZ2を共通とするCountとRNDを追加し、外発報酬をそのままrolloutに保つ。探索報酬には別のGAE・PopArt値を用い、alphaをAdvantage正規化後に適用する。違反終端とセンサ把持済みを主比較の内発的報酬から除く。

Source: git efd18901:src/reserch_test/reward_redesign_v28/results/intrinsic_reward_definition.md
