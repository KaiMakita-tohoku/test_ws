# CHANGELOG

## v2 — 2026-11-28

- 元Notebookを保存し、全埋め込みソースを独立したPythonパッケージへ展開。別名v2 Notebookを自動生成。
- 共通stepを行動・台車・アーム・指監査・把持・配置・終了・報酬・info・resetへ分割。
- 把持喪失を現在サブステップで判定。子クラスでのreset後の報酬/episode return修正を廃止し、reset前hookへ統合。
- 保持喪失の二重罰則とPBRS再補正を除去。終了優先順位、terminated/truncatedを明記。
- 絶対時刻・軌道を保存したB/C初期状態の必要時間チェックを追加。Phase1の残り時間特徴も15秒の実際の期限に一致させ、全Phase共通の分母config.durationで正規化。
- seed単位のRNG、独立した固定評価バンク、初期状態メタデータ/hashを追加。
- reset/captureのCPU・Tensor同期を専用メソッドへ集約。車輪位相もTensorで積分。
- 評価を必要環境数（最大64）にし、終了済み環境の更新と自動resetを停止。
- A/B/C別の実遷移数・開始/終了・生成失敗/fallbackをrollout/Phaseごとに記録。
- 固定バンク＋Reservoir履歴＋FIFO最近へ変更。設定可能な容量/選択確率、deep copyを維持。
- 学習時の初期状態生成は別テンプレートで再試行し、上限後Aへfallback。評価は禁止。異常継続時checkpoint保存停止を追加。
- 通常評価達成後のみ別100seedで確認評価。Wilson区間、移行理由、stepを保存。
- 設定バリデーションと学習予算の明示的な丸め記録を追加。
- 生成用環境を再利用し、終了infoのTensorスカラーごとの転送をまとめる。
- 単体実行・短時間学習・既存checkpoint/Optuna/動画/安定性比較の回帰テストとCPU前後計測を追加。

報酬係数・通常PPO設定・ネットワーク・97/5インターフェース・混合確率・C2/区間認証・厳密指判定は変更していません。

## GPU実験用の追加ログ

既存のreward/PPO constructor/Phase/network/safety実装を維持し、不足ログと回収のみ追加。ハードウェア、テスト個別結果/誤差、reset段階別理由、Phase境界のAdam/重みhash、同期/転送のhost/device区別、部分benchmark結果、セル失敗時のZIP回収を追加。既存PPO診断とrollout遷移集計は再利用。実行済みNotebookは `planar_grasp_colab_single_ppo_curriculum_v2_before_experiment_logs.ipynb` に保存。

## CUDA / A・B・C統合テスト

- RUN_V2_TESTSの既存CUDA比較を非ゼロ動作と正/負の認証・接触証拠例へ拡張。物理量別誤差・許容誤差/根拠・終了一致をcuda_test_results.jsonに保存。
- RUN_MIXED_CURRICULUM_SMOKE=Falseを追加。通常設定・64環境・64step、4Phase×2rollout＝32768遷移の専用経路。本学習の成功率移行条件は変更しない。
- 固定100seed/kindの初期状態検証、fallback禁止、全試行理由・保持/軌道/時間整合性・観測/hashをJSON/JSONLへ保存。
- 既存train()/UpdateDiagnosticsを再利用し、テスト専用factory/独立評価省略modeを追加。報酬・PPO constructor・ネットワーク・安全実装・DEFAULT_PHASESは変更しない。
- 通常環境を継承する監視クラスで報酬集計/有限値を検査。更新・Phase別のtask/reward/PPO/performance/bank/実遷移/継続性を保存。
- 実行済みNotebookをbefore_mixed_smoke.ipynbへ保存。既存結果は保持。


## 2026-11-28 PPO安定性比較の実行準備
- 指定3条件×2seedの既存比較を維持し、v2 CONFIG・固定バンク・初期重みhashを照合。
- 実epoch/Adam更新/KL停止、時間、メモリ、タスク/報酬成分ログを追加。PPO計算と環境は維持。
- 8図・未平滑化CSV・seed別/後半/最終/低下量の集計を追加。
- 完了case検証/再利用、学習完了後の評価再開、途中学習の保存/新規再実行を追加。
- 既存ZIP回収で過去OUTPUTの再開ディレクトリも回収。全実験フラグは既定False。
