# environment

Updated: 2026-12-13
Status: current
Use: environment

v21の埋め込みランタイムをv23で再利用。C2と安全終了は探索変更から分離。

Source: src/reserch_test/reward_redesign_v23/runner23.py

v25ではTensorGeometryの左右タイヤとシャーシの平面投影を台車座標で使用する。タイヤの向きを保つ3枚の矩形、LiDAR外部パラメータと車軸オフセットを特徴計算へ渡す。衝突判定は元の物理swept SATを残す。

Source: src/reserch_test/reward_redesign_v25/runs/configs/footprint_spec.json
