# C-IR-Auto-Forward-v5

`reproduction_C_inequality_retreat_auto_forward_v5_gpu.ipynb`（TASK_MODE `C_IR_AUTO_FORWARD_V5`）の生成元です。v4 Notebookは変更しません。

v4（STEP_DISTANCE_WEIGHT 0.3）との違いは1点です。物体の近くでは、接近のポテンシャルに物体の位置ずれと向きのずれを加えます。

```
Φ = −d − ALIGN_WEIGHT × clamp(1 − d/ALIGN_RADIUS, 0, 1) × m
m = |y| + (sx/2·|sin t| + sy/2·|cos t|) − min(sx, sy)/2
```

- y：グリッパ座標で見た物体の横ずれ
- t：グリッパに対する物体の向き
- m：物体の外形が、中央にあって向きもそろった場合より横にはみ出す量。全開の指（0.09 m）の間に入るのは m < 0.025 m のときです。
- 既定値：ALIGN_WEIGHT 1.0、ALIGN_RADIUS 0.3 m、STEP_DISTANCE_WEIGHT 0.3
- 毎ステップの罰は、v4と同じ −STEP_DISTANCE_WEIGHT×距離（距離だけ）です。

```
python paper_reproduction_forward_auto_v5/build.py
python paper_reproduction_forward_auto_v5/test_cpu.py
```

`validate_auto_v5` は次のことを確かめます。

- 幾何：中央で向きがそろっていれば0、向きがそろっていれば|y|、45°では h(√2−1)。半径の外では、追加の項が効かない。
- 報酬の式：成分0 = ΔΦ − w·d
- ALIGN_WEIGHT=0 のとき、v4モードとビット単位で一致する。
- 上下の境界：ALIGN_WEIGHT −1e-6 は拒否し、0 は受け入れる。ALIGN_RADIUS 0 は拒否し、1e-6 は受け入れる。

v4の試験は、v4の既定値（重み0.03）で実行します。
