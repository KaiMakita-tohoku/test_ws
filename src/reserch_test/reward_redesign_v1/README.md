# Reward redesign v1

上位の `planar_grasp_colab_single_ppo_reward_redesign_v1.ipynb` をColabで開く。既定では全実験フラグFalse。既存v1〜v5のモデルやローカルソースは不要。保存された未把持再生データは検証セルにだけ提供される。PPOは常に通常Aから新規初期化し、78観測・5行動、64×64、gentle。

- `RUN_REWARD_VALIDATION=True` でR0/R1の実軌道検証。R2は `REWARD_VARIANTS` に追加できる。カメラ任意報酬やセンサ配置を変更した場合も先に検証を再実行する。
- `RUN_REWARD_SMOKE=True` は公開の64×64、1 rolloutの配線確認。開発CPU検証は2 stepだけの縮小fixture。
- 報酬検証をレビューし、ユーザーが比較を承認した後、`APPROVE_GPU_COMPARISON=True` と `RUN_REWARD_SHORT_COMPARISON`（131072遷移）または `RUN_REWARD_FULL_COMPARISON`（397312遷移）。同一設定の成功検証レポートをその実行で生成するか、`VALIDATION_REPORT_PATH` を指定する。R0とR1は同じ初期重みhash・seed・予算・通常A評価seedを使う。
- `RUN_REWARD_FINAL_EVALUATION=True` では `FINAL_CHECKPOINTS` にR0/R1/R2とモデルパスを設定する。task設定JSONが保存先に必要。最終タスクbestは `best_original_start_single_ppo.zip`、把持bestは `best_pickup_probe_single_ppo.zip`。前者のファイル名は共用ログ互換だが、中身は配置なしのセンサ搬送成功で選ぶ。
- 追加の軌道・評価・学習ログは、セル終了時に結果ZIPに入る。学習中は8 rolloutごとに独立通常Aの評価を保存。

`python tools/build_notebook.py` で生成。展開済みruntimeは `src/runtime`、依存を除いてNotebookに同梱。CPUケースを再生成するには `tools/check.py --variant R0` または `--variant R1`。配布時の比較済み `reward_validation.json` は2条件の集約で、再計測は条件別JSONへ出力する。

把持力・モータ電流のモデルがなく、IRが幾何捕捉を見逃すことがある。現状態の成功率を実機性能とはみなさない。推定器のレビューには `grasp_estimator_validation.json` とセンサ設計書を使用する。
