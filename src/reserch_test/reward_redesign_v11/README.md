# v11 Colab手順

配布NotebookをColabへアップロードし、依存関係セルと埋め込みセルを実行する。過去Notebook、アーカイブ済みデータ、開発フォルダは不要。全実験フラグの既定はFalse。

- CPU診断は `RUN_REWARD_VALIDATION=True`。通常Aの共通20 seedを同じ制御で再走する。
- CPU短縮は `RUN_REWARD_SMOKE=True`。64環境・2 step・128遷移。
- 第1段階はCUDAランタイムで `RUN_REWARD_GPU_COMPARISON=True`。CPUで選定した候補と、同じ距離指標のRecord-positiveを独立ガウスで新規学習する。候補が空なら開始しない。
- 第2段階は第1段階の結果を確認した後、同じ報酬名を `REWARD_FOR_EXPLORATION` に設定して `RUN_EXPLORATION_GPU_COMPARISON=True`。独立ガウスと選定gSDEをそれぞれ新規初期化。
- 長時間学習は両比較を確認した後に `RUN_LONG_TRAINING=True`、`REWARD_FOR_LONG_TRAINING`、`EXPLORATION_FREQ` を設定する。既定245 rollout＝1,003,520遷移。

短いGPU比較は各65,536遷移、64×64、16更新、32,768／65,536で共通20 seed評価。v11は過去モデルを学習初期値に使わない。

開発用再生成は `python tools/build_notebook.py`。自己完結の元データは `base_runtime.json`、展開ソースは `src/`。CPU診断は `python tools/validate_v11.py 0 1`、`python tools/summarize_v11.py`。探索短縮は `python tools/smoke_v11.py 0`（4/8/16も同様）。履歴分析と再採点は `python tools/replay_v10.py EXPERIMENT_DIR CONDITION`。候補と未確認事項は [validation_report.md](validation_report.md)。

現在のCPU選定では第1段階の候補は0件。報酬比較・探索比較・長時間学習のフラグは保持しているが、現時点の評価ではCPU診断に留める。
