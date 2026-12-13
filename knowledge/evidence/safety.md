# safety

Updated: 2026-12-13
Status: current
Use: safety

## EVD-BASE-008

V23-Dの49,152時点は共通20 seedで20違反、最終は6。原因分類は詳細軌跡を参照。単一学習seed。

Source: src/reserch_test/reward_redesign_v23/runs/gpu/V23-D/evaluation_49152.json

Source: src/reserch_test/reward_redesign_v23/runs/gpu/V23-D/evaluation_65536.json

## EVD-V25-001

V23-D 49,152遷移の決定論的20件は車体衝突20件。左車輪17、シャーシ3。既存CPU再生の終端行で生行動範囲外とC2継続はともに0件。v25再生で、既存7 cmを診断閾値とした現在運動0.5秒予測の初回警告中央値は左車輪1.42 s、シャーシ1.12 s。衝突が観測された評価に限定する。

Source: src/reserch_test/reward_redesign_v25/runs/results/v23_original_audit.json
Source: src/reserch_test/reward_redesign_v25/runs/results/collision_analysis.json

## EVD-V25-002

同一seedの決定論的プリフィックスを再生した8状態で元指令保持は8件衝突。旋回変更で前進指令を維持した1秒安全分岐が3状態。分岐前の観測・姿勢・関節を照合した。全乱数状態の同一性、1秒以降、把持・搬送の改善は未確認。

Source: src/reserch_test/reward_redesign_v25/runs/results/branch_results.json
