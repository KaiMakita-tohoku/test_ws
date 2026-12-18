# A-I-Auto-v3・B-I-Auto-v3

A/B-I-Auto-v2 の学習結果（2026-12-18）を受けた改良系列です。v2のNotebookは変更していません。

生成Notebook：`../reproduction_A_jung_inequality_auto_v3_fast_gpu.ipynb`、`../reproduction_B_fastgrasp_inequality_auto_v3_fast_gpu.ipynb`（TASK_MODE `A_I_AUTO_V3`・`B_I_AUTO_V3`）

## v2からの変更
1. **PPOの target_kl（A・B）。** 各epochの後、そのepochの近似KLの平均が `PPO_TARGET_KL`（設定セル、既定0.02）を超えたら、そのrolloutの残りのepochを省きます。
   - 確認はepochごとに1回だけで、毎ステップの同期はありません。0にすると無効（v2と同じ）です。
   - 実際に回したepoch数は、学習ログの `ppo_epochs` に出ます。
   - v2では、学習の途中で方策のばらつきが潰れました（エントロピーが−9、KLのスパイクが1,000超）。
2. **Bの報酬のポテンシャル。** 車体から把持前位置までの直線距離を、手先からガイド点（対象）までの距離に替えました。係数（base_speed/dt）は同じです。v2では、車体が机の際で止まりました。

IRブレークビームによる自動閉鎖、指が物体の幅で止まる処理、その他の報酬・観測・行動・物理はv2と同じです。

## 検証
```bash
cd src/reserch_test
../../.venv/bin/python paper_reproduction_ab_auto_v3/build.py
../../.venv/bin/python paper_reproduction_ab_auto_v3/test_cpu.py
```
`test_cpu.py` は次を確かめます。
- v3の試験（`validate_auto_v3.py`）：target_kl の打ち切り（極小の閾値なら1 epoch、0なら全epoch）と、Bのポテンシャルの式。
- v2の試験。
- 短縮学習と途中再開の一致。
- v2モードの40ステップ×8環境が、v2 Notebookとビット一致すること。
