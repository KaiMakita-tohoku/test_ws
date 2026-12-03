# v9 Colab手順

配布NotebookのみをColabへアップロードし、依存関係セルとバンドル展開を実行する。v8のNotebook、モデル、開発用フォルダは新規学習に不要。全実験フラグは既定False。

- CPU診断は `RUN_REWARD_VALIDATION=True`。診断行動ごとに結果JSONを更新する。
- CPU短縮PPOは `RUN_REWARD_SMOKE=True`。R9c進入型・0.07 mで64環境×2 step、1更新。
- GPU比較はCUDAランタイムで `RUN_REWARD_GPU_COMPARISON=True` と `APPROVE_GPU_COMPARISON=True`。CPUで選定された条件のみを実行する。seed42、各65,536遷移、32,768および65,536遷移で共通20 seed評価。条件間の初期重みハッシュを照合する。
- v9保存モデルの独立評価は `RUN_REWARD_FINAL_EVALUATION=True` と `FINAL_CHECKPOINTS`。対応する `<条件名>_task.json` を元の位置関係で保管する。

開発用の再生成は `python tools/build_notebook.py`、回帰は `python -m unittest discover -s tests`、単体展開は `python tools/check_standalone.py`。CPU診断は `python tools/validate_v9.py 0 1`、集計は `python tools/summarize_v9.py`。形状とセンサ試験は `python tools/geometry_probe.py`、v8保存モデルの再生は `python tools/replay_v8.py EXPERIMENT_DIR R8c`（R8aとR8bも同様）、図は `python tools/plot_v9.py`。
