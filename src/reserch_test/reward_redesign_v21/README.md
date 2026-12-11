# v21 ローカルJupyter実験

[実験Notebook](planar_grasp_single_ppo_reward_redesign_v21.ipynb) をVS CodeのJupyter機能、または既存のローカルJupyterLabで開き、Kernelはリポジトリの `.venv/bin/python` を選択します。最初のセルでPython、依存バージョン、CUDA・GPUを確認してください。Notebookは依存関係をインストールしません。この環境にはipykernelがあり、JupyterLabサーバーは入っていません。

リポジトリ外から開く場合は、第1節の `PROJECT_OVERRIDE` にリポジトリルートまたはv21ディレクトリの絶対パスを指定します。以降の入出力は `ROOT` を基準にします。v20のランタイムは同梱しています。

## 実行順とフラグ

| セル | フラグと処理 |
|---|---|
| 3、5〜7 | `RUN_DATA_AUDIT`、`RUN_TRAJECTORY_COLLECTION`、`RUN_STAGE2_45S_DIAGNOSTICS`、`RUN_REWARD_REPLAY_VALIDATION`、`RUN_CPU_VALIDATION` で監査、収集、報酬再計算、回帰試験を個別実行 |
| 8、9 | `RUN_OFFLINE_OPTUNA` でStage 1、`RUN_OFFLINE_ANALYSIS` で既存Studyの図と候補を表示 |
| 10 | `RUN_HARDWARE_BENCHMARK` でCPUと利用可能なGPUを測定 |
| 11 | `RUN_PPO_SMOKE_TEST` でCPU 2 Trial。Stage 2 GPU本探索は `RUN_PPO_OPTUNA` と `APPROVE_PPO_OPTUNA` の両方 |
| 12 | Stage 3比較は `RUN_FINALIST_COMPARISON` と `APPROVE_FINALIST_COMPARISON`。延長は `RUN_EXTENDED_TRAINING` と `APPROVE_EXTENDED_TRAINING` |
| 13、14 | `RUN_FINAL_EVALUATION` で独立seed評価、`RUN_ADVANTAGE_ANALYSIS` で保存済みAdvantage・成分報酬を表示 |
| 16、17 | `RUN_VIDEO_EXPORT` でMP4出力と再生、`RUN_RESULT_ARCHIVE` で結果ZIP作成 |

学習・評価の各RUNとAPPROVEは既定Falseです。Stage 1は9重みを探索し成功報酬60を固定します。探索範囲、Sampler、Pruner、Stage 2の物理スコアをセルで変更できます。データや比較設定を変えるときはStudy名を分けます。Stage 2の既定は64環境×64ステップ。 `STAGE2_PHASE="initial"` は固定のW0〜W7をPruningなしで各65,536遷移まで比較し、0／16,384／32,768／65,536遷移で共通20 seedを評価します。8条件終了後、修正版Stage 1の結果も確認して追加レビューを承認すると、`STAGE2_PHASE="additional"` で追加探索とPruningを有効にできます。追加数の既定は `PPO_ADDITIONAL_TRIALS=16` です。複数GPUではGPUごとに別プロセスを割り当てます。

既存のCPU測定は64環境28.3遷移/秒、通常PPO17.7遷移/秒。65,536遷移で評価を除いて約62分というCPU換算です。GPUではベンチマークセルで再測定してください。

## 保存と再開

既定は `runs/optuna.sqlite3`、`runs/datasets`、`runs/checkpoints`、`runs/figures`、`runs/videos`。既存Studyは `RESUME_OPTUNA_STUDY=True` のまま、同じ出力先・Study名で開きます。設定総数まで不足したTrialだけを実行します。中断した試行のPPOは `RESUME_INTERRUPTED_TRIAL=True`、`INTERRUPTED_DIRECTORY`、Stage 2の実行・承認を設定します。延長には `EXTENSION_DIRECTORY` を指定します。モデル、Optimizer、遷移数と乱数を復元し、物理環境はresetします。現行のPPO構成は学習型の観測正規化を使用していません。追加学習を同一の成功Trialとして二重登録しません。

評価と動画は `CHECKPOINTS` にモデルを指定します。空の動画セルは保存済みv20結果を再生します。 `VIDEO_DIAGNOSTIC_REPLAY=True` で診断軌跡を再レンダリングできます。保存・再生時は診断コントローラと学習方策を区別します。

`run_v21.py` は補助CLIです。実験にターミナルは不要です。

[CPU検証](reports/validation.md) · [Stage 1実測表](reports/stage1_results.md) · [Optunaの仕様](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html)

[Notebook動作確認](reports/notebook_validation.md)


## Stage 2の診断とログ

[固定8条件](configs/stage2_initial.json) は既定Study「v21_stage2_fixed8」に登録済みです。W3は同一状態の診断で把持後の衝突が停止を上回ったため、初期比較には残し、Stage 3の自動選定から外します。W7も比較条件として扱います。45秒の診断結果で他の固定条件を自動的に外す処理は行いません。

Stage 2では各Trialの `rollouts/rollout_*.npz` に全ステップを記録します。配列の先頭2軸はステップ・環境レーンです。 `minibatch_indices` はPPOのレーン優先フラット順で、 `minibatch_offsets` が実際のミニバッチ境界を示します。実Advantage、ミニバッチ正規化値、Critic値、観測、行動、旧log probability、終了情報、報酬成分と終端観測を保存します。ロールアウト別JSONには速度分布、停止、近接時の方向報酬と安全違反前のAdvantageを出力します。違反前の要約は同一ロールアウト内の直前最大10ステップです。開始時と各ロールアウト後のモデルを保存するため、後続の勾配分析で対応する方策を読み込めます。

[Stage 2準備と45秒診断](reports/stage2_readiness.md)

旧Stage 1の停止対照には、前進専用の台車に正規化値0を渡した収集が含まれていました。v21の収集は物理速度0を指令する値に修正し、45秒診断で実速度0を確認してから再採点します。Stage 1のSQLiteは履歴として保持し、W7には指定されたTrial 2876の全パラメータを使います。

## 停止対照の監査と修正版Stage 1

第3節の `RUN_HISTORICAL_STOP_AUDIT` はv1〜v21の保存資料とv1〜v20の代表CPU再生を監査します。元の実験ファイルは更新しません。第8節の `RUN_CORRECTED_STAGE1` は正しい停止対照と保存済み5秒・45秒探索を用い、 `runs/stage2_diagnostics/corrected_stage1.sqlite3` の独立Studyを継続します。旧Stage 1とは別集計です。

追加16 Trialは、固定8条件の完了、修正版Stage 1の結果、利用者による `APPROVE_STAGE2_ADDITIONAL_REVIEW=True` が揃った場合に実行できます。初期8条件にはこの追加承認を要求しません。初期8条件が終わったら更新Notebookを開き直してから、両方の結果を確認してください。

[停止対照の版別監査](reports/historical_stop_audit.md) · [修正版Stage 1と成分分析](reports/corrected_stage1.md)
