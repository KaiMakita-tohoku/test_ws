# known_bugs

Updated: 2026-12-13
Status: current
Use: known_bugs

## EVD-BASE-009

前進台車の停止は−1。v21の一部停止比較に0が使われ修正された。v22の古い報告書はGPU実行状態と不一致の場合がある。Actor/Critic共通クリップ、低分散EV、把持と違反の同時発生に注意。Checkpoint再開時は未保存の環境状態を再現しない。

Source: git efd18901:src/reserch_test/reward_redesign_v21/reports/historical_stop_audit.md

Source: git efd18901:src/reserch_test/reward_redesign_v23/runs/reports/critic_audit.md

Source: git efd18901:src/reserch_test/reward_redesign_v23/export23.py
