# ee_field_rl：把持可能領域を使うEE軌道生成（V0・V1・V2）

g2（`ee_geometry_rl`）の軌道・報酬・PPO・判定をそのまま使い、グリッパを `v040` に替え、把持の自由度を広げる。`ee_geometry_rl` のコードと g1〜g3 は変更していない。本学習は未実行。規則と結果は `knowledge/tasks/ee_field_rl.md`。`src/` から実行する。

| ファイル | 内容 |
|---|---|
| `config.py` | V0・V1・V2の違い（`VARIANTS`）、Pitchを止める時間、保持の途切れの許容 `GAP` |
| `trajectory.py` | 行動37個→軌道。把持の移動方向＝Yaw＋α、狙いは移動方向の座標で 42 mm×sin α＋補正 |
| `field.py` | 軌道の把持付近から場の入力を作る。探索範囲外・曲がりの大きい軌道は「判断しない」 |
| `reward.py` | g2の報酬＋（V2だけ）場の費用 |
| `policy.py` | Actorと使用する行動のマスク、保存と読み込み |
| `train.py` | 新グリッパの物理、本学習のループ（**要承認**） |
| `check.py` `check_report.py` `figures.py` `search_labels.py` | 短時間の確認（重みの更新なし）、集計、図と動画 |
| `evaluate.py` | 128条件の軌道と物理を `ee_whole_body/standard.py`（B-F）の形式で出力 |
| `tests/test_all.py` | 単体試験12項目（シミュレータなし） |

```bash
P=/home/makita/test_ws/env/isaaclab_venv/bin/python
$P -m ee_field_rl.tests.test_all
$P -m ee_field_rl.check report
```

`cache/`（物理の記録）と動画はGit管理外（この端末の `/home/makita/test_ws-ee-fast/src/ee_field_rl`）。
