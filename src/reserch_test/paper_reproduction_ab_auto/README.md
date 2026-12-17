# A-I-Auto・B-I-Auto

`build.py` は A-I・B-I の元Notebookに CUDA Graph 版（`paper_reproduction_ab_fast`）の変更と C-IR-Auto の自動グリッパ規則を加え、次を生成する。元Notebook と既存の `_fast` Notebook は読むだけ。

- `reproduction_A_jung_inequality_auto_fast_gpu.ipynb`（TASK_MODE `A_I_AUTO`）
- `reproduction_B_fastgrasp_inequality_auto_fast_gpu.ipynb`（TASK_MODE `B_I_AUTO`）

規則（2026-12-17 ユーザー指示、A の開放なしはユーザー選択）

- 指の掃引判定が正常進入を認めると閉鎖を開始する。捕捉前に物体が指間を出ると同じ速度で開く。閉鎖速度・捕捉条件は従来の幾何モデル。実機IRを模擬する追加観測はない。
- 把持行動を削除（6→5成分：台車2＋腕関節3）。把持後は reset まで保持し、開放（理由4）は起きない。
- A：直前行動の観測が5成分になり観測35次元。配置・開放・退避（stage 4・5）と成功条件には到達できない。B：観測23次元、成功条件（2秒保持・0.15 m移動）は不変。
- 報酬の式・重み、物理、PPO は不変。行動正則化（A action_rate、B action_penalty）は5成分に掛かる。
- 自動閉鎖の開始回数を `automatic_closure_starts`（学習ログ）として記録する。

設定セルの既定は、学習・評価・動画・出力・Optuna をすべてオフ（GPU承認待ち）。起動時に `validate_auto_gripper`、`validate_ab`、`validate_graph` を実行する。

検証（2026-12-17）：`test_cpu.py`（CPU）、CUDA実機で `validate_auto_gripper`・`validate_ab`・`validate_graph` を A・B とも通過。graph と eager はビット一致（A 64環境、B 48環境 × 48ステップ＋1 rollout）。学習は未実施。
