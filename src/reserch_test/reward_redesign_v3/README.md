# 報酬再設計 v3

上位のv3 NotebookをColabで開く。全実験フラグは既定False。

- RUN_EXPLORATION_VALIDATION=True は通常Aの共通20 seed、8行動、0.5/1/2/5秒のCPUまたはCUDAの比較。R2、R3、R3-stop、台車係数0のR3-ee。
- RUN_REWARD_SMOKE=True はR3、64台×64 stepの単一rollout。CPU開発時は tools/smoke.py で64×2の短縮確認。
- 短縮比較は RUN_REWARD_SHORT_COMPARISON=True と APPROVE_GPU_COMPARISON=True。R3、R3-stop各65536遷移。8 rollout周期なので32768、65536で通常Aを評価する。同梱の既定報酬検証を利用する。設定変更時は同じ設定の RUN_REWARD_VALIDATION から開始する。
- 65536で停止へ戻った場合は評価時の停止時間・到達距離・方向と速度指令飽和、探索分散と報酬正負値を先に確認する。本比較を自動で延長する設定はない。
- RUN_REWARD_FINAL_EVALUATION は別固定seedの評価用。評価と実験ログはZIPに収録。

tools/build_notebook.py で再生成。展開済みソースは src/runtime/。tools/gradients.py で勾配図、tools/run_exploration.py で短時間行動評価を生成。初期分布ランダム化は今回のPPOには適用しない。机姿勢・物体・目標を移した検証ケースを単体テストに含む。
