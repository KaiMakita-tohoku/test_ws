# A：掴んだまま走り去る（A_I_AUTO_V5_RUNAWAY、A_I_AUTO_V5_RUNAWAY_PUSH）

`build.py` は、A-v5から `reproduction_A_jung_inequality_auto_v5_runaway_fast_gpu.ipynb` を、A-v5の押し版から `reproduction_A_jung_inequality_auto_v5_runaway_push_fast_gpu.ipynb` を生成します。元のNotebookは変更しません。

## 変更点

- **成功**：次の3つがそろったとき、成功ボーナス20を与えて話を終えます。
  - 物体を保持している。
  - 車体が、掴んだ地点（`grasp_base`）から `RUNAWAY_DISTANCE`（1.5 m）以上離れた。
  - 車体と把持台の間が `RUNAWAY_CLEARANCE`（0.2 m）以上あいた。

  Cの退避と同じ形で、距離はCの0.75 mの2倍です。
- **外した項**：
  - 搬送の項（置き場所への向き、物体と置き場所の近さ、置き場所の近さ）と、v5の搬送ポテンシャル
  - 支持ボーナス、解放ボーナス
  - 退避の項
- **加えた項**：Φ=`RUNAWAY_PROGRESS`×[保持中]×min(離れた距離, 1.5)/1.5（既定10）のポテンシャル差です。2つ目のシェーピング成分に入ります。物体を落とすと、この分が戻ります。

自動閉鎖のAでは物体を離さないので、元の成功条件（置き場所で離して退避）には到達できませんでした。

## 検証

```
python paper_reproduction_a_runaway/build.py
python paper_reproduction_a_runaway/test_cpu.py      # base と push
```

`validate_runaway` は、次のことを確かめます。

- 新しいモードと元のモード（`LEGACY_MODE`）に同じ行動を与えて並べて動かす（直進して掴み、そのあと後退する）。
  - 話が続いている間は、物理と観測が一致する。
  - 外した項は0になる。
  - 接近・把持・罰の成分は、元のモードと一致する。
  - 2つ目の成分は、検出のΔΦと距離のΔΦの和になる。
  - 成功するのは条件を満たしたときだけで、そのとき成功ボーナス20が入る。元のモードでは成功しない。
- 成功条件の境界を、両側から調べる。距離は1.5 m±1e-9 m、間隔は0.2 m±1e-6 m（二分法で配置）。保持していなければ成功しない。
- 設定値が範囲外なら拒否し、境界値なら受け入れる。

v2〜v5の試験と、`validate_ab` の中の解放・退避の固定条件の試験は、元のモードで実行します。短縮学習、Checkpointからの再開、graph照合は、新しいモードで実行します。
