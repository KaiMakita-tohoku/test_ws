# action_space

Updated: 2026-12-13
Status: current
Use: action_space

## EVD-BASE-003

関節目標角を基準とする。関節速度・EE速度の比較履歴がある。C2の介入・fallbackと政策側の飽和は別に記録。

Source: src/reserch_test/reward_redesign_v20/action_space_specification.md

Source: src/reserch_test/reward_redesign_v18/action_sensitivity_analysis.md

## EVD-V24-002

固定観測128状態・32,768共通サンプルで、前進速度ゼロ指令率はclip約20.3%、tanh 0%。正規化前進指令の標準偏差は0.762→0.676。これは指令分布であり、実速度や安全性の改善を意味しない。

Source: src/reserch_test/reward_redesign_v24/runs/fixed_distribution.json
