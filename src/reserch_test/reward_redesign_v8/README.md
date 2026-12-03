# v8 Colab手順

配布NotebookだけをColabへアップロードし、依存関係セルから実行する。v7 Notebook、既存checkpoint、開発フォルダは新規学習に不要。すべての実験フラグは既定でFalse。

- CPU共通20 seedの診断は `RUN_REWARD_VALIDATION=True`。
- CPU短縮PPOは `RUN_REWARD_SMOKE=True`。R8c、64環境×2 step、1更新。
- GPU比較はCUDAランタイムで `RUN_REWARD_GPU_COMPARISON=True` と `APPROVE_GPU_COMPARISON=True`。埋め込みCPU判定の候補だけを対象に、seed42、各65,536遷移、32,768・65,536で共通20 seed評価する。初期ネットワーク重みハッシュを照合する。
- v8保存モデルの独立評価は `RUN_REWARD_FINAL_EVALUATION=True` と `FINAL_CHECKPOINTS`。checkpointと対応する実験の `R8c_task.json`（条件に応じた名前）を元の位置関係で配置する。

開発環境では `python tools/build_notebook.py` で再生成、`python -m unittest discover -s tests`、`python tools/smoke.py`、`python tools/check_standalone.py` で確認できる。CPU診断は `python tools/validate_v8.py 0 1`、候補集計は `python tools/summarize_v8.py`。速度試験は `python tools/speed_probe.py`、v7再生は `python tools/replay_v7.py EXPERIMENT_DIR R7c`（R7bも同様）、描画は `python tools/plot_v8.py`。
