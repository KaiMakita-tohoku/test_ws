# v14 Colab実行

親ディレクトリの planar_grasp_colab_single_ppo_reward_redesign_v14.ipynb をColabへアップロードして実行する。過去のZIPやモデルは不要。すべての実験フラグは既定False。

| 操作 | フラグ |
|---|---|
| CPU短縮PPO | RUN_REWARD_SMOKE=True |
| CPUの20 seed接近分岐を再計算 | RUN_REWARD_VALIDATION=True |
| GPU比較用の学習 | GPUランタイムでRUN_GPU_COMPARISON=True |

GPU_CONDITIONSの既定は対照V14-Aのみ。B・C・DはCPUで意図的な早期衝突に正の相対利得が生じたため候補外。新規PPOを各65,536遷移学習し、32,768と65,536で通常A共通20 seedを決定論的に評価する。各実行で結果ZIPが生成される。近接イベントの前後、実Advantage、距離正進捗、乖離、時間精算を記録する。

ローカルでは build.py で再生成、check_cpu.py で単体CPU短縮、test_terminal.py で精算の単体試験、native_check.py で実際の終端を照合、regression.py で既存回帰を実行する。analyze_v13.py はアーカイブ内の結果ZIPを読み、summarize.py はCPU試行と元の再生結果を集計する。
