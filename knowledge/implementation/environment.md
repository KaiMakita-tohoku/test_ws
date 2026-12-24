# environment

Updated: 2026-12-23
Status: current
Use: environment

v21の埋め込みランタイムをv23で再利用。C2と安全終了は探索変更から分離。

Source: git efd18901:src/reserch_test/reward_redesign_v23/runner23.py

v25ではTensorGeometryの左右タイヤとシャーシの平面投影を台車座標で使用する。タイヤの向きを保つ3枚の矩形、LiDAR外部パラメータと車軸オフセットを特徴計算へ渡す。衝突判定は元の物理swept SATを残す。

Source: git efd18901:src/reserch_test/reward_redesign_v25/runs/configs/footprint_spec.json


## 2026-12-23の実機CADモデル（第2出力）

`src/urdf_zentai`の現行モデルは61リンク・60関節。CAD出力の複数座標系を部品群ごとに補正し、左右スライド・受動キャスター・指・センサーの接続を検証した。MuJoCoの固定版・自由版は同じURDFから生成し、独立制御入力は10個。肩旋回ゼロではグリッパーが車体前方（+X）を向く。過去の実験モデルと方策は各実験成果物を参照する。

Source: src/urdf_zentai/README.md

[差し替えの完了記録](../archive/completed_tasks/zentai3_cad_20261223_2.md)
