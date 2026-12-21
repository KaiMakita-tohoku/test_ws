# 掴んで行先の領域へ（前方LiDAR付き、A・B・C）

`build.py` が元のNotebookを読み、次の5つを生成します（元のNotebookは変更しません）。

| 生成されるNotebook | モード | 元 |
|---|---|---|
| `reproduction_A_jung_inequality_auto_v5_goal_push_fast_gpu.ipynb` | `A_I_AUTO_V5_RUNAWAY_PUSH_GOAL` | A押し版の走り去る版 |
| `reproduction_B_fastgrasp_inequality_auto_v6_goal_fast_gpu.ipynb` | `B_I_AUTO_V6_RUNAWAY2_GOAL` | B走り去る版の2つ目 |
| `reproduction_C_inequality_retreat_auto_forward_v5_goal_gpu.ipynb` | `C_IR_AUTO_FORWARD_V5_RUNAWAY_GOAL` | C-v5走り去る版 |
| `reproduction_A_jung_inequality_auto_v5_goal_push_forward_fast_gpu.ipynb` | `A_I_AUTO_V5_RUNAWAY_PUSH_GOAL_FORWARD` | 上のAの行先版に前進のみの拘束（`build.py AF`） |
| `reproduction_A_jung_inequality_auto_v5_goal_push_forward_nostop_fast_gpu.ipynb` | `A_I_AUTO_V5_RUNAWAY_PUSH_GOAL_FORWARD_NOSTOP` | 前進のみ版に把持前の停止への罰（`build.py AFS`） |

- 成功：物体を保持したまま、台車中心が行先の円（`GOAL_CENTER` (0.15, −2.0)、`GOAL_RADIUS` 0.4 m）に入り、台との間が0.2 m以上。
- 観測：元の観測に、前方LiDAR（`LIDAR_BEAMS` 16本、`LIDAR_FOV` 180°、`LIDAR_RANGE` 2 m、台だけが見える）と台車座標系での行先の中心を加えます（+18）。
- 報酬：離れた距離の項を、行先への進み具合（0：掴んだ位置、1：領域内、−1まで）に置き換えます。重み・ボーナスは元のまま。
- 後退：Aは可、B・Cは不可（元のまま）。A前進のみ版は、並進指令を `(a0+1)/2`（B・Cと同じ、a0=−1で停止）にして後退を禁止します。試験は `validate_goal_forward.py`。
- 停止への罰（NOSTOP）：物体を保持していない間、台車の並進速度の絶対値が `STOP_SPEED`（0.05 m/s）未満のstepごとに `−STOP_PENALTY×dt`（0.2／秒）。`STOP_PENALTY`×エピソード長が `unsafe_penalty` を超える設定は拒否します。実装 `nostop_method.py`、試験 `validate_goal_nostop.py`。
- 実装：`goal_method.py`（セル4に入ります）。レーンごとの状態は増やしていません。

```bash
cd src/reserch_test
python3 paper_reproduction_goal/build.py            # 生成（A B C AF AFS）
python3 paper_reproduction_goal/test_cpu.py A B C AF AFS   # CPU試験と、元のモードが元Notebookとビット一致すること
```

試験の中身：`validate_goal_common.py`（LiDARの独立実装との一致、射程の境界、設定値の範囲）、`validate_goal_ab.py`（A・B）、`validate_goal_c.py`（C）。どれもNotebookのセル7に入ります。
