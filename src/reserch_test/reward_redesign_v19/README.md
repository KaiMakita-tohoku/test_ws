# v19 Colab

`planar_grasp_colab_single_ppo_reward_redesign_v19.ipynb` を開く。最初の2セルで依存パッケージと埋め込みランタイムを準備する。既定では全試験フラグはFalse。CPU短縮学習と位相試験は `RUN_CPU_VALIDATION`、軌跡検証は `RUN_REWARD_DIAGNOSTICS`、動画は `RUN_VIDEO_EXPORT` を使う。

GPU比較はCPU採用判断を確認してから条件名を設定し、`RUN_GPU_COMPARISON` と `APPROVE_GPU_COMPARISON` を指定する。独立に初期化し、0、16,384、32,768、65,536遷移を共通20 seedで決定論的に評価する。最終は確率評価も実施。GPUは今回未実行。

延長は同条件の `model.zip` を指定し、`RUN_EXTENDED_TRAINING` と `APPROVE_EXTENDED_TRAINING` を指定する。262,144または1,048,576まで進める。Actor・Critic・Optimizer・λを継承する。観測は固定スケールで、学習型観測正規化は使用しない。シミュレータの途中状態とRNGの厳密な中断再開は行わず、通常Aで再開する。

実行結果はZIPにまとめる。ローカルでは `build.py`、`run_cpu.py smoke`、`run_cpu.py regression`、`report.py` を使用できる。

現時点のGPU既定条件は空集合。CPUで採用基準を満たした方式がなかったため、選定結果と診断上の限界を `validation_report.md` に記録した。
