# action_space

Updated: 2026-12-13
Status: current
Use: action_space

## EVD-BASE-003

関節目標角を基準とする。関節速度・EE速度の比較履歴がある。C2の介入・fallbackと政策側の飽和は別に記録。

Source: git efd18901:src/reserch_test/reward_redesign_v20/action_space_specification.md

Source: git efd18901:src/reserch_test/reward_redesign_v18/action_sensitivity_analysis.md

## EVD-V24-002

固定観測128状態・32,768共通サンプルで、前進速度ゼロ指令率はclip約20.3%、tanh 0%。正規化前進指令の標準偏差は0.762→0.676。これは指令分布であり、実速度や安全性の改善を意味しない。

Source: git efd18901:src/reserch_test/reward_redesign_v24/runs/fixed_distribution.json

## EVD-V29-002

C/Dの台車実運動を差し引く方式は解析・有限差分が一致し、固定診断の世界速度追従を改善した。これとアームの制約つき実行可能性は別。C/Dは4,096遷移CPU試験で速度制約による飽和約96%、C2フォールバック約60%。通常状態のA成功軌跡を事後逆算した場合C/Dは今回の暫定指令尺度で84.5%が範囲外。回避策や新しい学習条件は未決定。

Source: git efd18901:src/reserch_test/reward_redesign_v29/reports/cpu_validation.md

## EVD-V30-002

R1の絶対EE指令の範囲外60/71は固定尺度拡大で7/71に減った。それでも通常軌跡の正常進入を再現できなかった。制約付きIKの解、C2連続区間の候補認証、実行された周期平均速度は別の量として評価する。

Source: git efd18901:src/reserch_test/reward_redesign_v30/results/action_reconstruction_comparison.csv
