# exploration

Updated: 2026-12-13
Status: current
Use: exploration

## EVD-BASE-002

学習seed42、共通決定論的評価。49,152: n=20, EE 0.328225 m, 30 cm 11, 速度 0.176324 m/s, 停止 1.3021%, 違反 20, 正常移動把持 0, 搬送 0。 65,536: n=20, EE 0.626242 m, 30 cm 0, 速度 0.054557 m/s, 停止 14.6477%, 違反 6, 正常移動把持 0, 搬送 0。 単一学習seed。安全経験不足は仮説。

Source: git efd18901:src/reserch_test/reward_redesign_v23/runs/gpu/V23-D/evaluation_49152.json

Source: git efd18901:src/reserch_test/reward_redesign_v23/runs/gpu/V23-D/evaluation_65536.json

## EVD-V24-001

共通潜在Actorを使用した5秒・20 seedの探索では、8 step clipで30 cm以内到達後2秒間の安全継続1件。45秒の別20 seedでは再現しなかった。4 step clipと16 step tanhの最短EE距離平均は0.951 mと0.774 m、違反はそれぞれ20/20。探索性能の記述であり、学習後の成功率は未確認。

Source: git efd18901:src/reserch_test/reward_redesign_v24/runs/physical5/8-clip.json
Source: git efd18901:src/reserch_test/reward_redesign_v24/runs/physical_e1.json
Source: git efd18901:src/reserch_test/reward_redesign_v24/runs/physical_a.json
Source: git efd18901:src/reserch_test/reward_redesign_v24/runs/physical_d.json

v25では観測だけを比較するためV23-DのClipped GaussianとgSDE 4 stepを継承する。v24はCPUで探索の変更を調べた段階であり、GPU本学習は未実施。

Source: git efd18901:src/reserch_test/reward_redesign_v24/runs/reports/selection.md

v27では環境や報酬の変更を伴わない時間相関探索を検証する。v24の4/8/16ステップgSDEでは、再サンプリング周期と実現行動の連続性は異なる。固定特徴に対するgSDEのノイズ比は同じ行列を保持する区間で持続し、特徴が変わる物理軌跡ではその実現相関も変動する。

Source: git efd18901:src/reserch_test/reward_redesign_v27/results/gsde_audit.json

v27の独立40 seedで、既存gSDEに比べ時間相関方式は1,000遷移当たりの安全接近を増やさなかった。E0を維持し、E1/E2 GPU比較と追加調整を保留する。v28の内発的報酬は状態訪問の改善を狙う未検証の仮説である。

Source: git efd18901:src/reserch_test/reward_redesign_v27/results/independent.csv

## EVD-V29-003

初期Actorの独立40 seedではDの30 cm到達後2秒安全が1件（0.324件/1,000遷移）。A/B/Cは0件。全条件で安全性違反40件、正常進入・移動把持・搬送0件。探索指標の一部に差があっても、把持に有用な反復経験の増加を確認できなかった。GPU比較は保留。

Source: git efd18901:src/reserch_test/reward_redesign_v29/results/exploration_comparison.json
