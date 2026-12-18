# A-I-Auto-v4・B-I-Auto-v4（接近報酬の強さと形）

A/B-I-Auto-v3 の学習結果（2026-12-19）を受けた改良系列です。v3のNotebookは変更していません。

生成Notebook：
- `../reproduction_A_jung_inequality_auto_v4_fast_gpu.ipynb`（TASK_MODE `A_I_AUTO_V4`）
- `../reproduction_B_fastgrasp_inequality_auto_v4_fast_gpu.ipynb`（TASK_MODE `B_I_AUTO_V4`）

## v3からの変更（各タスク1点）
- A：接近のポテンシャル Φ=0.5·exp(−25d²)+0.5·exp(−d²) を `APPROACH_POTENTIAL_SCALE` 倍にしました。
  - 既定は10で、1にするとv3と同じです。
  - v3では、接近全体で1話あたり最大約1にしかなりませんでした（評価の合計は+0.31）。
- B：approach_velocity項を、−`APPROACH_RING_POTENTIAL`·min(手先とガイド点の距離, 0.25 m) のポテンシャル差に替えました。
  - 元の項は、手先が0.25 m以内のときに毎ステップ 0.1·exp(min(速さ,3)) を払うものです。
  - 既定は20で、0.25 mから物体まで詰めると+5になります。この差分は1つ目のシェーピング項（記録上の成分0）に入ります。
  - v3では、止まっていても毎ステップ+0.1が入りました。そのため手先は、0.1 mから始まる把持前の罰のすぐ外（0.12〜0.14 m）で待ちました。
- PPO（target_kl 0.02）、IRブレークビームによる自動閉鎖、指の停止、その他の報酬・観測・行動・物理はv3と同じです。

## 検証
```bash
cd src/reserch_test
../../.venv/bin/python paper_reproduction_ab_auto_v4/build.py
../../.venv/bin/python paper_reproduction_ab_auto_v4/test_cpu.py
```
`validate_auto_v4` は、v4とv3を同じ行動で並べて動かし、次を確かめます。
- 観測と終了判定が一致すること。
- 報酬の成分の差が、変更した式だけから生じていること。
  - A：成分0が（倍率−1）×v3の増分。
  - B：成分0がリング・ポテンシャルの差、成分4がv3のapproach_velocity項の分だけ減る。
  - 他の成分の差は0。
  - Bでは、ガイド点（報酬と観測の目標だけ）を手先の0.3 m以内に置き、0.25 m以内を通るステップも確かめます。
- 重みの下限の上下（A：1e-9は受理、0は拒否。B：0は受理、−1e-9は拒否）。
- A：倍率1がv3モードとビット一致すること。

`test_cpu.py` は、これに加えてv3・v2の試験、短縮学習と途中再開、v3モードの40ステップ×8環境がv3 Notebookとビット一致することを確かめます。

学習結果は `paper_reproduction_ab_runs/{A,B}_I_AUTO_V4_<preset>_<backend>_<日時>/` に出ます。
