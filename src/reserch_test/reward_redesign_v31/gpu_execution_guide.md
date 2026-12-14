# GPU実行ガイド

Notebookの設定セルで、明示承認されたStageに対応する RUN_GPU_STAGE1〜RUN_GPU_STAGE4 の一つだけを True にする。同時に APPROVE_GPU_TRAINING=True、APPROVED_GPU_STAGE=同じStage番号とする。DEVICE は cuda:0。全フラグの既定はFalse。承認が違う場合、CUDAがない場合、前段階が未完了の場合はエラーで止まる。

| Stage | 累積上限 | 新規遷移 | 累積rollout |
|---|---:|---:|---:|
| 1 | 65,536 | 65,536 | 16 |
| 2 | 262,144 | 196,608 | 64 |
| 3 | 524,288 | 262,144 | 128 |
| 4 | 1,048,576 | 524,288 | 256 |

完了・中断後は同じ results/gpu を使う。Checkpointは4,096遷移ごと。16,384遷移ごとに決定論的評価を行い、Stage末尾は確率的評価も保存する。独立評価のフラグは既定False。途中の停止・性能を見て次段階を手動で判断する。PPOは累積上限で停止し、次段階へ自動移行しない。

時間は results/performance_benchmark.json を参照。過去V25-Aの同構成GPU実績に基づく。v31上でCUDAの速度・完全再開は未確認。CheckpointはCUDAの場合、同じTorch版・デバイス・C2基準実装を要求する。外部へ配布された信頼できないCheckpointをロードしない。

過去V25-Aからの概算は累積約0.46 / 1.62 / 3.18 / 6.30時間。過去の学習rollout中央値57.9秒、通常決定論的評価中央値119.2秒を用いた。独立40 seed、v31の追加保存、長いエピソード、マシンの差には別途時間がかかる。

## Stage 1の起動と再開

新規Stage 1は results/gpu を排他的に確保する。既存ディレクトリがあれば停止する。中断した同じrunを意図的に再開する場合だけ RESUME_GPU_STAGE1=True を指定する。完成済みStage 1は再開できない。

Stage 1に独立評価を含める場合は RUN_INDEPENDENT_EVALUATION=True、ZIP生成には RUN_EXPORT=True を指定する。ZIPセルはStage 1完了後に保存ログを読み、V25-A比較と後半区間の診断を results/stage1_analysis に生成する。独立評価はStage 1末尾の決定論的・確率的各40 seed。
