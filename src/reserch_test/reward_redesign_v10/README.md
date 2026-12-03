# v10 Colab手順

配布NotebookのみをColabにアップロードし、依存関係セルから実行する。v9のNotebook、既存モデル、開発用ファイルは新規学習に不要。すべての実験フラグは既定False。

- CPU診断は `RUN_REWARD_VALIDATION=True`。通常Aの共通20 seedで診断し、行動条件ごとにJSONを更新。
- CPU短縮PPOは `RUN_REWARD_SMOKE=True`。把持範囲距離＋Record-positive、64環境×2 step、1更新。
- GPU比較はCUDAランタイムで `RUN_REWARD_GPU_COMPARISON=True` と `APPROVE_GPU_COMPARISON=True`。Notebookに埋め込んだCPU選定条件だけを、seed42、各65,536遷移で比較。32,768・65,536で通常Aの共通20 seed評価。条件ごとの初期重みハッシュを照合する。
- v10保存モデルの独立評価は `RUN_REWARD_FINAL_EVALUATION=True` と `FINAL_CHECKPOINTS` を指定。対応する `<条件名>_task.json` も元の位置関係で保管する。

開発用再生成は `python tools/build_notebook.py`、回帰は `python -m unittest discover -s tests`、単体展開は `python tools/check_standalone.py`。CPU診断と集計は `python tools/validate_v10.py 0 1`、`python tools/summarize_v10.py`。閉往復は `python tools/closed_cycle.py`。v9の保存モデルは `python tools/replay_v9.py EXPERIMENT_DIR R9a`（R9b_entry_07とR9c_entry_07も同様）。学習ログ集計は `python tools/analyze_exploration.py EXPERIMENT_DIR`、図生成は `python tools/plot_v10.py`。

既定のGPU候補は `R10_grasp_record_positive`、`R10_ee_record_positive`、`R10_ee_record_signed`。検証根拠と未確認事項は [validation_report.md](validation_report.md)。
