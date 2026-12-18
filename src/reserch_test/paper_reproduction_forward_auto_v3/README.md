# C-IR-Auto-Forward-v3（距離報酬のポテンシャル化）

C-IR-Auto-Forward-v2 の学習結果（2026-12-18）を受けた改良系列です。v2のNotebookは変更していません。

生成Notebook：`../reproduction_C_inequality_retreat_auto_forward_v3_gpu.ipynb`（TASK_MODE `C_IR_AUTO_FORWARD_V3`）

## v2からの変更
- 把持前の毎ステップの罰「−手先と物体の距離」を、ポテンシャル差 Φ(s')−Φ(s)（Φ=−距離）にしました。割引なしで、終了時も最終状態のΦを使います。
- 1話の合計は Φ(終了)−Φ(開始) になり、早く終わっても罰が減りません。v1・v2では、ほぼ全話が約20ステップで衝突か貫通で終わりました。
- IRブレークビームによる自動閉鎖、指が物体の幅で止まる処理、その他の報酬・観測・行動・成功条件・PPO・アームはv2と同じです。

## 検証
```bash
cd src/reserch_test
../../.venv/bin/python paper_reproduction_forward_auto_v3/build.py
../../.venv/bin/python paper_reproduction_forward_auto_v3/test_cpu.py
```
`test_cpu.py` は次を確かめます。
- v3の試験：距離項の差分が、各ステップのΦの差と一致すること。停止中は0。v2モードでは罰が残ること。
- v2・v1の試験、短縮学習と途中再開、短縮統計照合。
- v2モードの40ステップ×8環境が、v2 Notebookとビット一致すること。

検証ログは `forward_auto_v3_validation/`、学習結果は `paper_reproduction_inequality_runs/C_IR_AUTO_FORWARD_V3_<preset>_v3_<日時>/` に出ます。
