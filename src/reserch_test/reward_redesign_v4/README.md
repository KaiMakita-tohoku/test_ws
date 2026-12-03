# 報酬再設計 v4
上位のv4 NotebookをColabで開く。実験フラグはすべて既定False。既存Notebookや旧保存モデルは実行時に不要。

- RUN_EXPLORATION_VALIDATION=True は共通20通常A seedの比較。制動を確認するコントローラは診断でのみ使用。
- RUN_REWARD_SMOKE=True はR4a、64台×64 stepで1 rollout。CPU短縮の開発経路は tools/smoke.py。
- GPU比較は RUN_REWARD_SHORT_COMPARISON=True と APPROVE_GPU_COMPARISON=True。R3-stop／R4a／R4bの各65536遷移、32768と65536で通常Aの独立評価。新規同一重みを照合し、旧R3-stopのcheckpointや実績を学習対照の代用にしない。同梱検証を使用し、設定変更時はRUN_REWARD_VALIDATION=Trueで更新する。
- 速度・停止・到達・報酬の詳細はlearning_curve.json、把持報酬イベントはgrasp_events.jsonl。衝突と近接の両方を評価。
- tools/replay_checkpoints.py で旧保存モデル（親ディレクトリにprotocol.json、条件ディレクトリ横に対応task.json）を共通seedで再生。今回の時系列はreplay/の圧縮JSON。
- tools/validate_r4.py R4a main または risk_low/risk_high/base_half/base_zero/dynamic_off でCPU診断。tools/replay_motion.py は保存軌道から高速搬送と低速化の比較、tools/cycling_probe.py はR4bの反復。
- tools/build_notebook.py でNotebook再生成。全展開ソースはsrc/runtime。出力は結果ZIPに収録。
