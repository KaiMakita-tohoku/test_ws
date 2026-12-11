# v18 低レベル速度制御

Colabで `planar_grasp_colab_single_ppo_reward_redesign_v18.ipynb` を開き、最初の2セルで依存関係と埋め込みランタイムを準備する。必要なCPUフラグを有効にして最終セルを実行する。v17のデータ分析には元のZIPを `ARCHIVE_ZIP` に指定する。学習・CPU制御試験には過去のZIPは不要。

GPU比較用のマトリクスはB・C・Dを既定とする。今回の追従試験ではC・DのGPU学習を推奨しない。観測追加だけを検証する場合は `GPU_CONDITIONS = ('V18-B',)` を指定する。GPU実行には `RUN_GPU_COMPARISON` と `APPROVE_GPU_COMPARISON` の両方を使用する。今回GPU学習は行っていない。

ローカルでは `build.py` でNotebookを再生成し、`run_cpu.py tracking`、`run_cpu.py sensitivity`、`run_cpu.py markov`、`run_cpu.py benchmark`、`run_cpu.py smoke` でCPU試験を起動できる。 `report.py` と `videos.py` が図と動画を再生成する。保存済みv17 Actorの5秒再生は信頼できるローカルチェックポイントを使用する `replay_v17.py V17-C 65536 deterministic 50` で再現できる。

全エピソードのCPU探索には `EXPLORATION_STEP_CAP = None` を指定する。GPU学習前の通常Aでの診断はCPUで実行できる。
