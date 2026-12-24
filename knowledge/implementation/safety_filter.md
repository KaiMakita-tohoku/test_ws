# v26 Safety Filter

Use: local collision avoidance
Status: provisional

台車指令をクリップ後に物理単位へ変換する。各レーンを独立に評価し、LiDAR、実速度、車体3部位、運動学、加速度制約で短時間の干渉を予測する。サブステップに最大変位の余裕を適用する。P1/P2は隣接反射点の覆域を近似する。無効スキャンでは制動を選び、有限な最大距離値は反射なしとして扱う。遮蔽、ビーム間障害物、移動障害物の残留リスクがある。

適用後の正規化指令が前回行動観測に入り、既存の加速度制限が実速度を決める。PPOは元の生行動とlog-probを使用する。

Source: git efd18901:src/reserch_test/reward_redesign_v26/filter26.py
Source: git efd18901:src/reserch_test/reward_redesign_v26/runner26.py

## v26連続幾何の追加候補

P3は接続条件を通過した隣接LiDAR反射点を連続線分として扱う。各車輪・シャーシの向き付き矩形に対し、線分のslab交差と端点・角への距離を計算する。接触・交差は0、分離は正。時間方向は既存のサブステップ変位上限を維持する。遮蔽と、反射点が異なる障害物に属していても接続条件を通る場合は残留リスク。

F4は0.8秒、2 cm、元の前進速度を優先するP3候補。粗い旋回候補に対し安全閾値付近を追加探索する。CUDAや主比較で自動適用しない。

Source: git efd18901:src/reserch_test/reward_redesign_v26/continuous26.py
Source: git efd18901:src/reserch_test/reward_redesign_v26/additional/workflow.py
