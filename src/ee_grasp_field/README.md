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
| `fine.py` `fine_report.py` | `first|second|fit|check|report`：角度2°格子＋境界0.5°の地図と検証。参照は `lookup.Fine` |
| `explore/` | 16変数の自動探索（下） |
| `replay.py` | g2・g3の軌道を別のグリッパで再実行 |
| `film.py` | 動画と時系列 |
| `tests/` | `test_crank`（CPU）、`test_field`、`test_fine`、`test_explore` |

## 多次元の自動探索

```bash
cd src; P=/home/makita/test_ws/env/isaaclab_venv/bin/python
$P -m ee_grasp_field.explore.speed 4096 15680          # 並列数ごとの速度とGPUメモリ
$P -m ee_grasp_field.explore.run 名前 --config ee_grasp_field/explore/pilot.json   # 開始。同じコマンドで再開
$P -m ee_grasp_field.explore.run 名前 --max-trials 5000000 --max-seconds 20000      # 予算を変えて続ける
$P -m ee_grasp_field.explore.report 名前                # 途中・最後の集計、関数、図
$P -m ee_grasp_field.explore.region plan 名前           # 「90%以上」の領域を新しい試行で確かめる（表示された区分を worker で実行し、region report）
$P -m ee_grasp_field.explore.film 名前                  # 代表的な成功・失敗の動画
```

本番 `main1`（213万試行で終了、結果は `results/explore_main/`、図は `results/figures/main_*.png`）は、パイロットの試行を再利用する重点探索：

```bash
$P -m ee_grasp_field.explore.run main1 --config ee_grasp_field/explore/main.json   # 監視で頭打ちなら自動で終了し、最終判定用の試行を作る
$P -m ee_grasp_field.explore.judge main1      # 最終判定（1回だけ。2回目は拒否する）
$P -m ee_grasp_field.explore.cause main1      # 頭打ちの原因の診断
$P -m ee_grasp_field.explore.analyse main1    # 狙い、重要度、速度、自由度、全身との重なり、図
```

- 結果は `cache/explore/名前/`：`config.json`、`shards/`（計画）、`data/区分/バッチ.pt`（条件・乱数・結果）、`function.pt`、`report.json`、`figures/`、`log.txt`。止めるには `touch cache/explore/名前/STOP`。
- 設定：`explore/default.json`（本番、300万試行）、`explore/pilot.json`（42万試行、約35分）。範囲・並列数・割合・予算はここで変える。始めた後の設定は変えられない（別の名前にする）。
- 停止する異常：自己診断の不合格（起動時に時々起きる。同じコマンドで再開）、有限でない値、摩擦の設定失敗、1000 Hzとの一致95%未満。
- 関数の使い方：`explore.model.read_json('.../results/explore_main/function.json')(X)`。X の列は `config.json` の変数の順。

`cache/`（試行の記録、表）と `results/videos/` はGit管理外（この端末の `/home/makita/test_ws-ee-fast/src/ee_grasp_field`）。
