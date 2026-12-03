# v7 Colab手順

配布NotebookをColabで開き、依存関係とバンドル展開を実行する。開発用ソース、v6 Notebook、学習済み重みはColabの新規学習に不要。

- CPU診断は `RUN_REWARD_VALIDATION=True`。通常Aの共通20 seedを行動条件ごとに実行し、各条件完了ごとにJSONを更新する。
- CPU短縮PPOは `RUN_REWARD_SMOKE=True`。R7cの128遷移・1回更新を確認する。
- GPU比較はCUDAランタイムで `RUN_REWARD_GPU_COMPARISON=True` と `APPROVE_GPU_COMPARISON=True`。対象はCPU検証で選定したR7bとR7c。初期seed42、各65,536遷移。32,768・65,536遷移で通常Aの共通20 seedを評価し、初期重みハッシュを照合する。
- 保存したv7モデルの独立評価は `RUN_REWARD_FINAL_EVALUATION=True` と `FINAL_CHECKPOINTS={'R7c': '/content/.../R7c/latest_single_ppo.zip'}`。同じ実験で保存した `R7c_task.json` を元の位置関係で置く。

すべての実験フラグの既定値はFalse。実験結果ZIPは各実行時に生成する。

開発時はこのフォルダで `python tools/build_notebook.py` を実行する。元Notebookは再生成スクリプトの入力のみ。検証は `python -m unittest discover -s tests`、`python tools/smoke.py`、`python tools/check_standalone.py`。診断の再集計は `python tools/ablation_v7.py`、`python tools/validate_v7.py 0 1`、`python tools/summarize_v7.py`、`python tools/plot_v7.py`。分割CPU再実行では `validate_v7.py INDEX WORKERS` のINDEXを0からWORKERS−1まで指定する。
