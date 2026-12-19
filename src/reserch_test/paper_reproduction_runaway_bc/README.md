# B・C：掴んだまま走り去る

`build.py` は次の2つのNotebookを生成します。元のNotebookは変更しません。

| 生成されるNotebook | 元のNotebook | TASK_MODE |
|---|---|---|
| `reproduction_B_fastgrasp_inequality_auto_v6_runaway_fast_gpu.ipynb` | B-v6 | B_I_AUTO_V6_RUNAWAY |
| `reproduction_C_inequality_retreat_auto_forward_v4_runaway_gpu.ipynb` | C-v4（STEP_DISTANCE_WEIGHT 0.3） | C_IR_AUTO_FORWARD_V4_RUNAWAY |

Aは `paper_reproduction_a_runaway/` で生成します。成功条件と値はA・B・Cで共通です。

## 成功条件（A・B・C共通）

次の3つがそろったとき成功です。

- 物体を保持している。
- 車体が、掴んだ地点（`grasp_base`）から `RUNAWAY_DISTANCE`（1.5 m）以上離れた。
- 車体と把持台の間が `RUNAWAY_CLEARANCE`（0.2 m）以上あいた。

Cの退避と同じ形で、距離はCの0.75 mの2倍です。A・B・Cの作業空間（x −3〜5 m、y −4〜3 m）と把持台の位置は同じです。

## B（元はB-v6）

- 成功条件：元の条件（2 s保持し、物体がガイドから0.15 m以上離れる）を、上の共通条件に置き換えました。
- 加えた項：
  - Φ=`RUNAWAY_PROGRESS`×[保持中]×min(離れた距離, 1.5)/1.5（既定10）のポテンシャル差。2つ目のシェーピング成分に入れます。
  - 成功ボーナス `RUNAWAY_SUCCESS_BONUS`（既定20。Aのsuccess_bonusと同じ値です）。元のBには成功ボーナスがありません。5つ目の成分（v6では0）に入れます。
- v6の保持ポテンシャルなど、Bのほかの報酬は残します。
- Bは制限時間15 s、最高速度1 m/s、前進のみです。

## C（元はC-v4、重み0.3）

- 退避の距離を0.75 mから1.5 mに変えました。
- Cの退避報酬（Φ=min(離れた距離/D, 台との間/0.2) の重み5のポテンシャル差）と成功ボーナス10は、そのまま残します。
- 統計照合用の固定状態（レーン3の成功）は、掴んだ地点を「成功の距離＋0.25 m」先に置くようにしました。元のNotebookでは1.0 mで、元のモードでは同じ値になります。

## 検証

```
python paper_reproduction_runaway_bc/build.py
python paper_reproduction_runaway_bc/test_cpu.py      # B と C
```

- `validate_runaway`（B）：
  - 成功条件の境界を両側から確かめます。距離は1.5 m±1e-9 m、台との間は0.2 m±1e-6 mです。保持していなければ成功しません。
  - 成功したときだけ、成功ボーナスが入ります。
  - 元の成功（2 s保持し0.15 m）では、話は終わりません。元のモードでは成功します。
  - ポテンシャルの差は、P×[保持中]×min(d, D)/D になります。
  - 設定値が範囲外なら拒否し、境界値なら受け入れます。
- `validate_runaway`（C）：
  - 保持したレーンを、掴んだ地点からD−0.1、D+0.1、0.85、0.65 m離して置きます。新しいモードでは [0,5,0,0]、元のモードでは [5,5,5,0] になります。
  - 続いているレーンのシェーピングは、5×0.99×Φ' になります。
  - 設定値が0なら拒否します。
- 古い規則の試験は `LEGACY_MODE` で実行します。短縮学習、Checkpoint、graph、統計照合は、新しいモードで実行します。
- 元のモードで動かすと、元のNotebookとビット単位で一致します。
