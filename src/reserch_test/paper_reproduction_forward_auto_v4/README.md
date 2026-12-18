# C-IR-Auto-Forward-v4（ポテンシャル差＋小さな毎ステップ距離罰）

C-IR-Auto-Forward-v3 の学習結果（2026-12-19）を受けた改良系列です。v3のNotebookは変更していません。

生成Notebook：`../reproduction_C_inequality_retreat_auto_forward_v4_gpu.ipynb`（TASK_MODE `C_IR_AUTO_FORWARD_V4`）

## v3からの変更
- 把持前の距離項は、v3のポテンシャル差 Φ(s')−Φ(s)（Φ=−距離）に、毎ステップの罰 −`STEP_DISTANCE_WEIGHT`×距離を加えたものです。
  - 既定は0.03です。設定セルで変えられ、範囲は[0, 1]です。
  - 0にするとv3と同じ報酬になります。
- 重みを選んだ理由
  - v2（毎ステップ罰の重み1）は、早く衝突して終える方策になりました。
  - v3（重み0）は、物体の約0.6 m手前でタイムアウトまで待つ方策になりました。
  - 0.03なら、1話150ステップの罰の合計は距離2.2 m未満で衝突の罰10を下回ります。リセット時の最大距離は約2.03 mです。
- IRブレークビームによる自動閉鎖、指が物体の幅で止まる処理、その他の報酬・観測・行動・成功条件・PPO・アームはv3と同じです。

## 検証
```bash
cd src/reserch_test
../../.venv/bin/python paper_reproduction_forward_auto_v4/build.py
../../.venv/bin/python paper_reproduction_forward_auto_v4/test_cpu.py
```
`test_cpu.py` は次を確かめます。
- v4の試験
  - 距離項の差分が、Φの差＋重み×Φと一致すること。
  - 重み0のv4がv3モードとビット一致すること。
  - 範囲外の重み（−1e-6、1+1e-6）を拒否すること。
  - 1話止まり続けた場合の罰の合計が−10より大きいこと。
  - 1024環境のリセット距離から求めた1話の罰の上限が10未満であること。
- v3・v2・v1の試験、短縮学習と途中再開、短縮統計照合。
- v3モードの40ステップ×8環境が、v3 Notebookとビット一致すること。

検証ログは `forward_auto_v4_validation/`、学習結果は `paper_reproduction_inequality_runs/C_IR_AUTO_FORWARD_V4_<preset>_v4_<日時>/` に出ます。
