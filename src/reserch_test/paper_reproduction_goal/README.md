# 掴んで行先の領域へ（前方LiDAR付き、A・B・C）

`build.py` が元のNotebookを読み、次の8つを生成します（元のNotebookは変更しません）。

| 生成されるNotebook | モード | 元 |
|---|---|---|
| `reproduction_A_jung_inequality_auto_v5_goal_push_fast_gpu.ipynb` | `A_I_AUTO_V5_RUNAWAY_PUSH_GOAL` | A押し版の走り去る版 |
| `reproduction_B_fastgrasp_inequality_auto_v6_goal_fast_gpu.ipynb` | `B_I_AUTO_V6_RUNAWAY2_GOAL` | B走り去る版の2つ目 |
| `reproduction_C_inequality_retreat_auto_forward_v5_goal_gpu.ipynb` | `C_IR_AUTO_FORWARD_V5_RUNAWAY_GOAL` | C-v5走り去る版 |
| `reproduction_A_jung_inequality_auto_v5_goal_push_forward_fast_gpu.ipynb` | `A_I_AUTO_V5_RUNAWAY_PUSH_GOAL_FORWARD` | 上のAの行先版に前進のみの拘束（`build.py AF`） |
| `reproduction_A_jung_inequality_auto_v5_goal_push_forward_nostop_fast_gpu.ipynb` | `A_I_AUTO_V5_RUNAWAY_PUSH_GOAL_FORWARD_NOSTOP` | 前進のみ版に把持前の停止への罰（`build.py AFS`） |
| `reproduction_A_jung_inequality_auto_v5_goal_push_forward_layout_fast_gpu.ipynb` | `A_I_AUTO_V5_RUNAWAY_PUSH_GOAL_FORWARD_LAYOUT` | 前進のみ版に配置のランダム化（`build.py AFL`） |
| `reproduction_A_jung_inequality_auto_v5_goal_push_forward_layout_tanh_fast_gpu.ipynb` | `A_I_AUTO_V5_RUNAWAY_PUSH_GOAL_FORWARD_LAYOUT_TANH` | 配置のランダム化版で並進指令を滑らかに（`build.py AFLT`） |
| `reproduction_A_jung_inequality_auto_v5_goal_push_forward_layout_tanh_clear_fast_gpu.ipynb` | `A_I_AUTO_V5_RUNAWAY_PUSH_GOAL_FORWARD_LAYOUT_TANH_CLEAR` | さらに初期位置と行先を台から0.5 m以上離す（`build.py AFLTC`） |

- 成功：物体を保持したまま、台車中心が行先の円（`GOAL_CENTER` (0.15, −2.0)、`GOAL_RADIUS` 0.4 m）に入り、台との間が0.2 m以上。
- 観測：元の観測に、前方LiDAR（`LIDAR_BEAMS` 16本、`LIDAR_FOV` 180°、`LIDAR_RANGE` 2 m、台だけが見える）と台車座標系での行先の中心を加えます（+18）。
- 報酬：離れた距離の項を、行先への進み具合（0：掴んだ位置、1：領域内、−1まで）に置き換えます。重み・ボーナスは元のまま。
- 後退：Aは可、B・Cは不可（元のまま）。A前進のみ版は、並進指令を `(a0+1)/2`（B・Cと同じ、a0=−1で停止）にして後退を禁止します。試験は `validate_goal_forward.py`。
- 停止への罰（NOSTOP）：物体を保持していない間、台車の並進速度の絶対値が `STOP_SPEED`（0.05 m/s）未満のstepごとに `−STOP_PENALTY×dt`（0.2／秒）。`STOP_PENALTY`×エピソード長が `unsafe_penalty` を超える設定は拒否します。実装 `nostop_method.py`、試験 `validate_goal_nostop.py`。
- 配置のランダム化（LAYOUT）：エピソードごとに、机を±`LAYOUT_TABLE_SHIFT`（0.5 m）・±`LAYOUT_TABLE_YAW`（30°）、机上の物体を長辺に沿って±`LAYOUT_OBJECT_SHIFT`（0.3 m）、行先の中心を机の中心から `LAYOUT_GOAL_DISTANCE`（1.5〜2.5 m）・全方向（台・作業範囲の端から外接半径＋0.2 m以上）で選びます。初期位置は最初から最も広い範囲（評価と同じ）。観測・報酬が相対値だけなので、台は固定のまま他を逆変換して実装（作業範囲の端は台と一緒に動く扱い）。実装 `layout_method.py`、試験 `validate_goal_layout.py`（実際に台を動かした場面との一致を含む）。
- 滑らかな前進指令（TANH）：並進指令を、−1〜1に切り詰める前の a0 から `(tanh(a0)+1)/2` で作ります（切り詰め後の (a0+1)/2 では a0≤−1 が全て停止になり、配置のランダム化版の方策は持っている間ここに張り付いた）。旋回・報酬・観測は切り詰めた行動のまま。試験 `validate_goal_tanh.py`（a0'=tanh(a0) を与えた配置のランダム化版と物理・報酬・終了が一致、平らな部分なし、後退なし）。
- 初期位置と行先を離す（CLEAR）：初期位置は台車の外形がどの台からも `LAYOUT_START_CLEARANCE`（0.5 m）以上の候補だけ（候補を32個足して64個、それでも無ければ既存の打ち切り、`start_fallback` に記録）。行先の中心は台と作業範囲の端から外接半径＋`LAYOUT_GOAL_CLEARANCE`（0.5 m）以上（元は＋0.2 m）。成功の条件は元のまま。実装 `start_clearance_method.py`、試験 `validate_goal_clear.py`。
- 実装：`goal_method.py`（セル4に入ります）。レーンごとの状態は増やしていません。

```bash
cd src/reserch_test
python3 paper_reproduction_goal/build.py            # 生成（A B C AF AFS AFL AFLT AFLTC AFLTC）
python3 paper_reproduction_goal/test_cpu.py A B C AF AFS AFL AFLT AFLTC   # CPU試験と、元のモードが元Notebookとビット一致すること
```

試験の中身：`validate_goal_common.py`（LiDARの独立実装との一致、射程の境界、設定値の範囲）、`validate_goal_ab.py`（A・B）、`validate_goal_c.py`（C）。どれもNotebookのセル7に入ります。
