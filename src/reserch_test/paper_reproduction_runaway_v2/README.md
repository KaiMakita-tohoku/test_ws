# 掴んだまま走り去る（2つ目の版：B・C）

`build.py` が元のNotebookを読み、次の2つを生成します（元のNotebookは変更しません）。

| 生成されるNotebook | モード | 元 |
|---|---|---|
| `reproduction_B_fastgrasp_inequality_auto_v6_runaway2_fast_gpu.ipynb` | `B_I_AUTO_V6_RUNAWAY2` | B走り去る版（`B_I_AUTO_V6_RUNAWAY`） |
| `reproduction_C_inequality_retreat_auto_forward_v5_runaway_gpu.ipynb` | `C_IR_AUTO_FORWARD_V5_RUNAWAY` | C-v5 |

- B：保持している間、接近用の項を止めます（把持前の地点への向き罰を0、接近のポテンシャルは把持したステップの後は変えない、グリッパのポテンシャルはガイド近くの形）。成功・ボーナス・離れた距離のポテンシャルは走り去る版と同じです。
- C：C-v5の接近（横ずれのポテンシャル）に、走り去る成功（1.5 m、台との間0.2 m）を組み合わせます。

```bash
cd src/reserch_test
python3 paper_reproduction_runaway_v2/build.py          # 生成
python3 paper_reproduction_runaway_v2/test_cpu.py B C   # CPU試験と、元のモードが元Notebookとビット一致すること
```

試験の中身：`validate_runaway2_b.py`（B、Notebookのセル7に入ります）。Cは `paper_reproduction_runaway_bc/validate_runaway_c.py` を使います。
