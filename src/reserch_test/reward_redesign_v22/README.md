# v22 ローカルJupyter実験

実験NotebookをVS CodeのJupyter機能などで開き、ワークスペースの仮想環境のPythonをKernelに指定する。外部ディレクトリから開く場合は環境変数 V22_PROJECT_ROOT にリポジトリまたはv22フォルダを指定する。v21は凍結ランタイムと診断データの読み出しに使用する。

- RUN_V21_AUDIT は主要ファイルの保全照合、RUN_W2_EVENT_ANALYSIS は原ログのイベント・保存方策の固定観測再評価。
- RUN_CPU_VALIDATION は回帰と数値照合、RUN_REWARD_REPLAY_VALIDATION は軌跡上の報酬比較。
- RUN_REWARD_OPTUNA と RUN_MIXING_DIAGNOSTICS は独立したStudy R/M、RUN_CPU_SMOKE_TRAINING は4条件の短縮学習。
- RUN_GPU_BENCHMARK はCUDA側の計測。RUN_GPU_COMPARISON と APPROVE_GPU_COMPARISON が両方Trueの場合に本学習。CUDAが必要。延長はRUN_EXTENDED_TRAINING と APPROVE_EXTENDED_TRAINING の別の承認を使用する。
- RUN_FINAL_EVALUATION・RUN_VIDEO_EXPORT はCHECKPOINTSの指定モデル、RUN_ADVANTAGE_ANALYSIS・RUN_GRADIENT_ANALYSIS・RUN_PLOT_EXPORT は保存結果を使用する。
- RUN_RESULT_ARCHIVE と ARCHIVE_KINDS は summary、full_logs、models_videos、results のZIPを選ぶ。元ログは runs に保持される。v21データが変化した場合はハッシュ監査が失敗する。

結果ZIPのマニフェストはSHA-256と省略データの保存場所を含む。Studyの継続とPPOの継続は別設定。PPO再開ではエピソードの物理状態がresetされる。全実行フラグと承認フラグは既定False。

[実験Notebook](planar_grasp_single_ppo_reward_redesign_v22.ipynb) · [CPU検証](reports/validation_report.md) · [W2再集計](reports/v21_w2_analysis.md)
