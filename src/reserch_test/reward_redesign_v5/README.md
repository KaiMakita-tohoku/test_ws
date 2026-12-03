# 報酬再設計 v5

上位の v5 NotebookをColabで開く。全実験フラグは既定False。依存パッケージ以外の外部ソースや旧モデルは不要。旧成功軌道を数値として同梱しているが、報酬再生にのみ使う。

- RUN_EXPLORATION_VALIDATION=True は共通20通常A seedの短時間診断。
- RUN_REWARD_SMOKE=True はR5c、64台×64 stepの1 rollout。CPU短縮は tools/smoke.py。
- RUN_REWARD_SHORT_COMPARISON=True と APPROVE_GPU_COMPARISON=True はR4a／R5a／R5b／R5cの各65,536遷移。通常Aで新規PPO、同一seedと初期重みを照合。32,768と65,536で独立評価。既定パラメータのCPU検証は同梱済み。設定変更時は同じ設定で検証を生成する。
- 予測設定の診断は tools/validate_v5.py R5c 0.5 command 等。第2引数なしでは通常Aの行動比較。
- 独立した残時間費用の検証は tools/early_collision.py。PPOの4条件に含めない。
- tools/benchmark_prediction.py は64並列のCPU速度を測る。tools/cycling_probe.py は物理搬送の往復試行。
- 速度保持や衝突・到達・予測の評価は learning_curve.json、報酬の正負と確率方策の把持は transport_rollouts.jsonl、PPOの診断は stability_updates.jsonl。学習出力は結果ZIPへ保存。

展開ソースは src/runtime/。Notebook再生成は tools/build_notebook.py。既定検証を刷新する場合は tools/build_validation_receipt.py を先に実行。
