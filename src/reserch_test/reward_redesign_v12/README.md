# v12 Colab

Notebookを一つアップロードし、依存セルから実行。既存Notebookや履歴フォルダは実行時不要。5フラグは既定False。

- `RUN_REWARD_SMOKE=True` で4条件をCPUで各512遷移・1更新。
- `RUN_REWARD_VALIDATION=True` で共通20 seedの診断を再実行。行動ごとにJSONを更新する。
- CUDAで `RUN_FACTORIAL_GPU_COMPARISON=True` と `APPROVE_GPU_COMPARISON=True` にすると4条件のGPU比較を開始する。v11でCPU選定が空だったことによる制限はない。
- 結果を確認後、長い予算の新規学習を実行する場合は `RUN_LONG_TRAINING=True`、`APPROVE_GPU_COMPARISON=True`、`LONG_CONDITION`、`LONG_TRANSITIONS` を設定する。短比較と同時には実行できない。

学習中の診断は `approach_events.jsonl`、`value_advantage.jsonl`、`action_sequences.jsonl`。PPO指標は `ppo_updates.jsonl`、報酬と把持イベントは `transport_rollouts.jsonl`。成功と失敗の最初の代表窓は、最大64 stepの実バッファ観測・行動・報酬・GAEを `representative_rollout.jsonl` に保存する。該当イベントが発生した場合のみ出力する。全結果をZIPで取得できる。

開発時は `python tools/build_notebook.py`。検証手順は [validation_report.md](validation_report.md)。
