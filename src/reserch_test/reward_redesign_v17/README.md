# v17 Colab実行手順

1. `planar_grasp_colab_single_ppo_reward_redesign_v17.ipynb` をColabへアップロードする。
2. 最初の2セルを実行して依存ライブラリと埋め込みソースを展開する。
3. CPU動作確認では `RUN_REWARD_SMOKE` を有効化して最終セルを実行する。B・C・Dを各128遷移、24勾配更新する。
4. GPU比較ではGPUランタイムを選び、`RUN_GPU_COMPARISON` と `APPROVE_GPU_COMPARISON` を有効化する。既定はB・C・D。Aを追加する場合は `GPU_CONDITIONS` へ追加する。
5. 65,536遷移の比較を実行すると、32,768・65,536遷移の評価、チェックポイント、学習ログが結果ZIPに含まれる。チェックポイントには約225 MBのReplay Bufferが含まれるため、保存容量を確保する。
6. 保存済みSACを評価する場合は信頼できるチェックポイントのパスを `CHECKPOINT` に指定して `RUN_FINAL_EVALUATION` を有効化する。確率的な評価は `EVALUATE_STOCHASTIC` を使う。
7. v16のZIP分析を実行する場合は `ARCHIVE_ZIP` に元のZIPを指定する。新規学習では過去のファイルは不要。

ローカルでの再生成には `build.py` を使用する。再生成元のv16 Notebookはアーカイブ先も検索する。配布済みv17 Notebookはアーカイブに依存しない。

CPU探索の代表動画を生成する場合は `RUN_EXPLORATION_VALIDATION` と `RENDER_REPRESENTATIVE` を有効にする。短縮チェックポイントの復元は再サンプリングと追加の勾配更新を確認するために使用する。物理状態も含む厳密な中断再開には対応していない。

ローカル検証はリポジトリのPython環境から `run_cpu.py units markov`、`run_cpu.py regression`、`standalone.py` を実行する。図の再生成には `diagnostics_plots.py` と `report.py` を使用する。

v16保存モデルの再生を行う場合は `RUN_V16_CHECKPOINT_REPLAY` を有効にする。チェックポイント2本を共通20 seedで決定論的・確率的に再生するため、CPUで数分以上かかる。V17-Aの保存モデルを評価する場合は `CHECKPOINT_CONDITION = 'V17-A'` を指定する。
