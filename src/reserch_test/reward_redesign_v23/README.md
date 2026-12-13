# v23 CriticとAdvantageの比較

ワークスペースの既存 .venv をJupyter Kernelに指定し、同梱Notebookを開く。親ディレクトリのv21・v22ランタイムと保存データを読み取り、v23成果物は runs/ 以下へ書く。CLIは不要。

GPU比較は RUN_GPU_COMPARISON と APPROVE_GPU_COMPARISON の両方が必要。CUDAが使えない場合はエラー。延長も別のフラグと承認が必要。各条件は新規初期化する。再開時はCheckpointに保存したOptimizer、乱数、PopArt、Head信頼度を復元し、物理エピソードはリセットする。

RUN_V22_AUDIT / RUN_CRITIC_AUDIT は原ログ監査。RUN_CRITIC_FIXED_DATA_TEST は固定データ適合、各 OPTUNA はK/N/GのSQLite探索、各 NORMALIZATION・GRADIENT・ACTOR TEST は固定rolloutの診断。RUN_CPU_VALIDATION は回帰試験、RUN_CPU_SMOKE_TRAINING は通常45秒設定のCPU短縮学習。RUN_GPU_BENCHMARK は短いCUDA性能試験。RUN_FINAL_EVALUATION / RUN_VIDEO_EXPORT は選択したチェックポイントを評価・描画。各 ANALYSIS / PLOT は保存済み結果を可視化する。RUN_RESULT_ARCHIVE は現在のログからレポートを再生成し、指定ZIPを出力する。

K/N/Gの最大試行数を STUDY_TRIALS で指定する。RESUME_OPTUNA_STUDY はSQLiteの再読込。RESUME_INTERRUPTED_TRIAL はPPOのCheckpoint再開。DEVICE、N_ENVS、N_STEPS、TRAIN_SEED、TOTAL_TIMESTEPS、N_EVAL_EPISODES、EVAL_INTERVALS はデバイス、rollout構成、seed、予算、評価設定。65,536遷移×4のCPU実測速度から約3.5〜4.5時間に評価・保存を加えた値が概算。GPU所要時間は実GPUベンチマーク後に見積もる。
