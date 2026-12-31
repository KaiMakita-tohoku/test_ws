# ee_whole_body：全身ロボットによる物理追従

全身探索（運動学）で成立した軌道を、車輪・モータ・重力・接触のある物理でどこまで追従できるかを調べる。学習なし。設計・規則・結果は `knowledge/tasks/ee_whole_body.md`。

`src/` から実行する：`python -m ee_whole_body.check`（モデルの確認）、`plans choose|load|grip|slower`（64本の選択、必要な摩擦と転倒の余裕）、`track run|soft|report|film N ..`。

車輪の力・机と平行な走行・解き直し（`knowledge/tasks/ee_parallel.md`）：`wheels ball|cylinder [mu]`、`parallel poses|carry|speed|window|report`、`resolve solve [条件]`、`resolve follow ball|cylinder [hand]`、`resolve report`。力の計算は `dynamics.py`。

前進だけの走行（`knowledge/tasks/ee_forward.md`）：`forward solve BN|BF|BFP pilot|rest`、`forward old|follow ball|cylinder|report`（初期値の経路探しは `drive.py`）、`pitch_grasp run|report`、`running poses|march|prices|report`、`labels choose|choose_dev|solve|tilt|compare|why|where|across`、試験 `tests.test_forward`。評価関数は `ee_geometry_rl/reach.py`（報酬には未使用）、試験 `ee_geometry_rl.tests.test_reach`。

標準の全身評価（`knowledge/tasks/ee_pitch.md`）：`standard search|follow|report|decide 名前`（`ee_motion/cache/cand_<名前>.pt` の128条件）。2つの方策の比較・動画・時系列：`compare why|pick|level|film|series`。把持時の誤差の分析と、時刻のずれを直した数え直し：`miss`。

`cache/`（軌道、記録）と `results/videos/` はGit管理外。全身のUSDは `src/ee_reachability/cache/isaac_floating`（URDFから自動で作られる）。
