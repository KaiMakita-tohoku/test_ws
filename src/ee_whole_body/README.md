# ee_whole_body：全身ロボットによる物理追従

全身探索（運動学）で成立した軌道を、車輪・モータ・重力・接触のある物理でどこまで追従できるかを調べる。学習なし。設計・規則・結果は `knowledge/tasks/ee_whole_body.md`。

`src/` から実行する：`python -m ee_whole_body.check`（モデルの確認）、`plans choose|load|grip|slower`（64本の選択、必要な摩擦と転倒の余裕）、`track run|soft|report|film N ..`。

車輪の力・机と平行な走行・解き直し（`knowledge/tasks/ee_parallel.md`）：`wheels ball|cylinder [mu]`、`parallel poses|carry|speed|window|report`、`resolve solve [条件]`、`resolve follow ball|cylinder [hand]`、`resolve report`。力の計算は `dynamics.py`。

`cache/`（軌道、記録）と `results/videos/` はGit管理外。全身のUSDは `src/ee_reachability/cache/isaac_floating`（URDFから自動で作られる）。
