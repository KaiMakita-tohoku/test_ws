# v16 Colab手順

v16 Notebookを1ファイルでアップロードしてください。新規学習やCPU試験に外部アーカイブは不要です。全実行フラグは既定Falseです。

| 操作 | 設定 |
|---|---|
| 4条件のCPU短縮 | RUN_REWARD_SMOKE |
| FK・Jacobian・QPとC2チェック | RUN_KINEMATICS_VALIDATION |
| 速度追従と物理分布 | RUN_VELOCITY_CONTROL_VALIDATION または RUN_ACTION_SPACE_VALIDATION |
| 64並列のCPU計測 | RUN_SOLVER_BENCHMARK |
| 通常Aからの確率探索 | RUN_EXPLORATION_VALIDATION。CPU160試行 |
| 探索代表動画 | 上記と RENDER_REPRESENTATIVE |
| v15の評価と把持窓取得 | RUN_ARCHIVE_ANALYSIS または RUN_GRASP_EVENT_ANALYSIS、ARCHIVE_ZIPを指定 |
| GPU比較 | GPUを選択し RUN_GPU_COMPARISON と APPROVE_GPU_COMPARISON。GPU_CONDITIONSで選択 |
| 保存済み条件の評価 | RUN_FINAL_EVALUATION、CHECKPOINT、CHECKPOINT_CONDITION。確率的再生はEVALUATE_STOCHASTIC |

既定GPU候補はB/D。確認済みv15-B/Dを参考対照にできます。旧重みは新モデルの初期値に使いません。各条件の学習seedは42、各65,536遷移。32,768・65,536の共通20 seedで決定論的に評価し、新規結果ZIPへ保存します。GPUとCPUでの初期化数値差まで除く場合はGPU_CONDITIONSにA/Cも追加してください。

B/Dの新しいC2ランプ・ブレーキ認証はGPUランタイムでもCPUで処理します。GPUエンドツーエンド速度は未測定です。QPの目的は瞬時速度の変換です。認証不成立時のフォールバック、命令と実速度、停止・接近・基準違反を報告します。

開発用 build.py は保存されたv15 Notebookの埋め込みコードを読み、v16を再生成します。run_cpu.py、ppo_integration.py、calibration.py、branches.py、replay_v15.py、gpu_report.py、summarize.pyはそれぞれCPU検証、較正、分析・描画用。アーカイブ後の旧資料の元パスはマニフェストを参照してください。
