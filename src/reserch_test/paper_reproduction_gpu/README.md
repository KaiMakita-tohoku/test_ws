# 既存研究3手法の再現用ハイブリッド実装

元Notebookからシミュレータ、タスクアダプタ、設定を抽出し、共通コードを埋め込んだ3本のNotebookを生成する。連続時間の軌道認証と接触イベントの順序を保つため、シミュレータは共通のCPU実装を使う。Cの減衰最小二乗逆運動学はTorchでバッチ化した。GPUネイティブのシミュレータは開発途中。

## Jupyter

新しいカーネルで notebooks/ の該当ファイルを開き、上から実行する。必要なライブラリは PyTorch、Gymnasium、Stable-Baselines3、NumPy、SciPy、pandas、Matplotlib。環境のソース、設定、数値モデルはNotebookに内蔵。依存ライブラリはローカル環境のものを使う。

- CPU短時間試験は RUN_CPU_SMOKE_TEST を True。
- CUDA短時間試験は DEVICE を cuda:0、ENV_BACKEND を hybrid、RUN_CUDA_SMOKE_TEST を True。
- 固定行動と速度の比較は RUN_BENCHMARK を True。CPUだけで実行するなら DEVICE を cpu、ENV_BACKEND を torch_cpu。大きな環境数の計測は NUM_ENVS_LIST を設定する。
- RUN_TRAINING と承認の設定は初期状態で無効。CUDAトレーニングには RUN_TRAINING と APPROVE_GPU_TRAINING が必要。
- Checkpointはモデル・Optimizer・乱数・カリキュラム履歴を保存する。環境を復元する再開機能は未実装。

Notebookの再生成は build_notebooks.py。元の3本は読み取り専用の入力として使う。詳細は [実装と検証](validation/implementation_report.md) を参照。
