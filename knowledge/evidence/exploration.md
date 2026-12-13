# exploration

Updated: 2026-12-13
Status: current
Use: exploration

## EVD-BASE-002

学習seed42、共通決定論的評価。49,152: n=20, EE 0.328225 m, 30 cm 11, 速度 0.176324 m/s, 停止 1.3021%, 違反 20, 正常移動把持 0, 搬送 0。 65,536: n=20, EE 0.626242 m, 30 cm 0, 速度 0.054557 m/s, 停止 14.6477%, 違反 6, 正常移動把持 0, 搬送 0。 単一学習seed。安全経験不足は仮説。

Source: src/reserch_test/reward_redesign_v23/runs/gpu/V23-D/evaluation_49152.json

Source: src/reserch_test/reward_redesign_v23/runs/gpu/V23-D/evaluation_65536.json

## EVD-V24-001

共通潜在Actorを使用した5秒・20 seedの探索では、8 step clipで30 cm以内到達後2秒間の安全継続1件。45秒の別20 seedでは再現しなかった。4 step clipと16 step tanhの最短EE距離平均は0.951 mと0.774 m、違反はそれぞれ20/20。探索性能の記述であり、学習後の成功率は未確認。

Source: src/reserch_test/reward_redesign_v24/runs/physical5/8-clip.json
Source: src/reserch_test/reward_redesign_v24/runs/physical_e1.json
Source: src/reserch_test/reward_redesign_v24/runs/physical_a.json
Source: src/reserch_test/reward_redesign_v24/runs/physical_d.json

v25では観測だけを比較するためV23-DのClipped GaussianとgSDE 4 stepを継承する。v24はCPUで探索の変更を調べた段階であり、GPU本学習は未実施。

Source: src/reserch_test/reward_redesign_v24/runs/reports/selection.md
