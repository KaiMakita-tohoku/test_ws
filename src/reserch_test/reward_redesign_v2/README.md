# 報酬再設計 v2

上位フォルダの `planar_grasp_colab_single_ppo_reward_redesign_v2.ipynb` をColabで開く。すべての実験フラグは既定False。既存Notebookやローカルモジュール、既存モデルは実行時に不要。成功軌道の数値は報酬・センサ検証セルだけで使われる。

- `RUN_IR_COMPARISON=True` で単一IRと2本IRの比較を再現。
- `RUN_PAIRED_VALIDATION=True` で同一初期観測・複数行動列のR0/R1/R2検証。
- `RUN_REWARD_VALIDATION=True` で通常の検証レポートを生成。学習比較の入力に再利用できる。
- `RUN_REWARD_SMOKE=True` はR2で64×64の1 rollout。開発CPUテストは64×2の短縮経路。
- 比較を実行する場合はGPUを選び、`RUN_REWARD_SHORT_COMPARISON=True` と `APPROVE_GPU_COMPARISON=True`。各131072遷移。既定設定は同梱のCPU検証を自動利用するため、`VALIDATION_REPORT_PATH=None` で実行できる。設定変更時は同じ設定で検証を生成するか `VALIDATION_REPORT_PATH` で指定する。既定はR0、R1、R2すべてを2本IRの同じ89観測で比較。通常Aから新規初期化、gentle、64×64、同一seed・重みhash・評価seed。旧相対速度項のR2とは別。
- `RUN_REWARD_FINAL_EVALUATION` は `FINAL_CHECKPOINTS` の保存モデルを固定別seedで評価。通常Aの決定論評価は8 rolloutごと。学習中の確率方策の把持イベントは transport_rollouts.jsonl を参照。KL、clip、entropy、value lossは既存診断JSONLに記録。

センサのモードと位置等は `SENSOR_SETTINGS`。報酬比較の全条件で同じ設定を使用する。CPUでの再生成は `python tools/validate_v2.py R2`（R0/R1も可）、`python tools/validate_v2.py sensors`、`python tools/cycling_probe.py`。集計・図は `tools/summarize.py`。Notebook再生成は `python tools/build_notebook.py`、展開済みコードは src/runtime/。各実験のログは既存結果ZIPに収録される。

同梱の検証結果を更新する場合は、CPUで `python tools/build_validation_receipt.py` を実行してからNotebookを再生成する。レポートは既定設定のR0〜R2の停止・衝突・搬送成功の再生から作る。比較出力の `comparison_validation_used.json` に実際に使われた検証結果が残る。明示ファイル、同一実行での検証、同梱結果の順で選ぶ。
