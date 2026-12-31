# ee_grasp_field：把持可能領域と全身の到達可能領域

どの位置・Yaw・Pitch・速度・進入方向・直径で把持できるかを物理で測り、全身の静的な姿勢と重ねる。学習なし。規則・結果・学習案は `knowledge/tasks/ee_grasp_field.md`。`src/` から実行する。

| ファイル | 内容 |
|---|---|
| `crank.py` | AK40-10 V3.0とスライダクランクの運動学・トルク・閉鎖時間 |
| `sim.py` | グリッパの切り替え（`GRIPS`：`old` が以前のモデル、`v040` が新しい既定）、直進の試行と判定 |
| `closing.py` | `bench|pick GRIP`、`report`：閉鎖時間、設定の選択、遅延 |
| `field.py` `field_report.py` | `run|edge|offset|wide|aim|aimed|aimed_edge GRIP 直径`、`report`：把持可能領域 |
| `lookup.py` | 表の補間（未計測と範囲外はNaN）、将来の費用の案 |
| `common.py` | 全身の静的な姿勢（`ee_whole_body/cache/parallel_*.pt`）との共通部分、図 |
| `replay.py` | g2・g3の軌道を別のグリッパで再実行 |
| `film.py` | 動画と時系列 |
| `tests/` | `test_crank`（CPU）、`test_field` |

`cache/`（試行の記録、表）と `results/videos/` はGit管理外（この端末の `/home/makita/test_ws-ee-fast/src/ee_grasp_field`）。
