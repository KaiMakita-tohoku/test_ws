# safety

Updated: 2026-12-13
Status: current
Use: safety

## EVD-BASE-008

V23-Dの49,152時点は共通20 seedで20違反、最終は6。原因分類は詳細軌跡を参照。単一学習seed。

Source: git efd18901:src/reserch_test/reward_redesign_v23/runs/gpu/V23-D/evaluation_49152.json

Source: git efd18901:src/reserch_test/reward_redesign_v23/runs/gpu/V23-D/evaluation_65536.json

## EVD-V25-001

V23-D 49,152遷移の決定論的20件は車体衝突20件。左車輪17、シャーシ3。既存CPU再生の終端行で生行動範囲外とC2継続はともに0件。v25再生で、既存7 cmを診断閾値とした現在運動0.5秒予測の初回警告中央値は左車輪1.42 s、シャーシ1.12 s。衝突が観測された評価に限定する。

Source: git efd18901:src/reserch_test/reward_redesign_v25/runs/results/v23_original_audit.json
Source: git efd18901:src/reserch_test/reward_redesign_v25/runs/results/collision_analysis.json

## EVD-V25-002

同一seedの決定論的プリフィックスを再生した8状態で元指令保持は8件衝突。旋回変更で前進指令を維持した1秒安全分岐が3状態。分岐前の観測・姿勢・関節を照合した。全乱数状態の同一性、1秒以降、把持・搬送の改善は未確認。

Source: git efd18901:src/reserch_test/reward_redesign_v25/runs/results/branch_results.json

v25 GPU比較準備では安全継続の打ち切りを別集計し、危険通知前後の実速度と指令、物理的な接近後の衝突・離脱を記録する。CPUの警告と分岐結果は比較を行う根拠であり、学習性能や安全性は未確認。

Source: git efd18901:src/reserch_test/reward_redesign_v25/telemetry25.py

v26の局所フィルタはCPUの短時間探索で安全な接近経験を増やしたが、偽安全と減速が残った。

Source: git efd18901:src/reserch_test/reward_redesign_v26/results/exploration_pilot_5s.json

v26の過去ログの偽安全は共通147次元観測・指令・実速度・経過時刻で照合し、V26-B/Dで一致する6件の重複を除くと10件。過去の探索4件を再現したところ、制御区間終点の台車姿勢は既存運動学で再現され、P3も危険を識別しなかった。遮蔽とビーム間見逃しの分離は未特定。

Source: git efd18901:src/reserch_test/reward_redesign_v26/additional/results/false_safe_analysis.json
Source: git efd18901:src/reserch_test/reward_redesign_v26/additional/results/false_safe_replays.json
