# B-I-Auto-v6

`reproduction_B_fastgrasp_inequality_auto_v6_fast_gpu.ipynb`（TASK_MODE `B_I_AUTO_V6`）の生成元です。v5 Notebookは変更しません。

v5との違いは1点です。保持中の毎ステップ項 `hold×保持秒数＋held×[保持中]` を、ポテンシャル差に置き換えます。

- ポテンシャルは `Φ=hold×min(保持秒数, 2 s)＋held×[保持中]` で、グリッパのシェーピングのポテンシャル（成分3）に足します。
- 上限の2 sは、成功の保持時間と同じです。
- v5では保持が長いほど1ステップの報酬が大きくなり、成功せずに保持し続けるのが得でした。最終方策は約12 s保持して時間切れでした。

## 使い方

```
python paper_reproduction_b_auto_v6/build.py      # Notebookを生成
python paper_reproduction_b_auto_v6/test_cpu.py   # CPU試験
```

`validate_auto_v6` はv5と同じ行動で並べて動かします。観測・終了判定・保持時間が一致し、報酬の差が次のとおりであることを確かめます。

- 成分3：ΔΦ
- 成分4：v5の保持項の符号反転
- その他の成分：0

2 sを過ぎて保持したステップでは、報酬が0であることも確かめます。

v5の保持項の `held` は、Pythonのfloatとboolテンソルの積なのでfloat32に丸められていました（0.2との差は約3e-9）。v6のポテンシャルはfloat64で計算します。
