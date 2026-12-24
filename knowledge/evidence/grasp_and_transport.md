# grasp_and_transport

Updated: 2026-12-13
Status: current
Use: grasp_and_transport

## EVD-BASE-007

W2の把持報酬3件のうち1件は衝突同時。学習イベントと正常把持・評価成功を区別。

Source: git efd18901:src/reserch_test/reward_redesign_v22/runs/v21_w2_audit.json

## EVD-V30-003

seed 90016のv29基準Aを通常初期状態で再現。既存の固定接近指令と搬送診断ドライバで3.20秒に正常移動把持し、7.02秒に搬送。学習済みActorによる自律成功とは区別する。独立4保存witnessのうち3件でもAで搬送を再現した。

Source: git efd18901:src/reserch_test/reward_redesign_v30/results/dynamic_feasibility.json
Source: git efd18901:src/reserch_test/reward_redesign_v30/results/independent_witnesses.json
