# v15 Colab実行手順

v15 NotebookをColabへ単体でアップロードする。通常の学習にローカルソース、保存モデル、結果ZIPは不要。すべての実行フラグは既定False。

| 目的 | 設定 |
|---|---|
| 短縮PPO | RUN_REWARD_SMOKE=True。4条件各128遷移 |
| 作業空間CPU検証 | RUN_ACTION_SPACE_VALIDATION=True |
| Constrained PPOの簡易環境 | RUN_CONSTRAINED_PPO_VALIDATION=True |
| 初期方策の確率探索 | RUN_EXPLORATION_VALIDATION=True。共通20 seed×2試行×4条件のCPU評価 |
| v13対照の確認 | RUN_ARCHIVE_ANALYSIS=True、ARCHIVE_ZIPにv13 GPU結果ZIP |
| GPU学習 | GPUランタイム、RUN_GPU_COMPARISON=True、APPROVE_GPU_COMPARISON=True、GPU_CONDITIONSを選択 |
| 保存モデルの評価 | RUN_FINAL_EVALUATION=True、信頼できるCHECKPOINTとCHECKPOINT_CONDITIONを指定 |

既定のGPU比較は B/C/D。Aの参照に使うv13-D0は、保存設定・センサー・観測・行動・予算・評価seedを照合した。新しいGPUランタイムで完全に揃った初期重みのAも比較したい場合は、GPU_CONDITIONSにV15-Aを追加する。旧重みは初期値に読み込まれない。

決定論的評価は共通20 seed。最終評価でEVALUATE_STOCHASTIC=TrueならgSDEを4 stepごとに再サンプリングする。報酬違いの比較は、速度、衝突、範囲外、停止、進入・把持・搬送率を併記する。COST_LIMIT既定0.30は学習実験用であり、実機の安全基準ではない。

結果ZIPには従来ログに加え、constraint_updates.jsonl、workspace_updates.jsonl、event_windows.jsonl.gzを保存する。イベント窓のGAEは実バッファ由来。PPO-LagrangianではCost（γ=1）および合成GAEも格納する。近接など繰り返しイベントの窓は同一遷移番号で照合できる。

開発環境での再生成は build.py。run_cpu.py は単体CPU試験・数値検証・探索を実行し、multi_update.py はロボット環境の複数回の制約更新、branches.py は診断専用の保存成功軌跡から初期状態を再現する。
