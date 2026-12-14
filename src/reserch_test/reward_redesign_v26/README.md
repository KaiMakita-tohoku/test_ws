# v26 旋回優先Safety Filter

ローカルJupyterで `planar_grasp_single_ppo_reward_redesign_v26.ipynb` を開く。既定ではすべての実行フラグがFalse。
まず監査と単体試験を実行し、分岐、初期探索、CPU短時間学習の順に結果を確認する。
GPU比較は実行・承認フラグの両方、CUDAおよびCPU結果に基づく明示的な実施判断を必要とする。

学習は毎回v25の新規初期化を使用する。過去のモデルは診断セルだけで読み込む。
結果は本ディレクトリの `results/`、報告は `reports/` に保存する。
同一出力フォルダへの上書きを避けるため、再計測時はNotebookのCPU実行タグを変更する。

C2_BACKEND は reference または numba。CPU短時間学習では指定を全条件に共通適用する。
RUN_C2_BACKEND_VALIDATION は固定候補、物理環境、人工イベント、固定rollout更新の検証用。
RUN_C2_DEVICE_BENCHMARK は同じ初期Checkpointで4,096遷移を各デバイス・各方式3反復し、方式順を交互にする。アイドル時に実施する。
CUDAの対照ではC2のCPU認証を両方式に明示し、テンソル環境とPPOはCUDAを使用する。
CUDA学習の既定はreference。Numbaが利用できないときはエラーで停止する。
