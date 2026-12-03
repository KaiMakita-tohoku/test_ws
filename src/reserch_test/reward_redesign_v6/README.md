# 報酬再設計 v6

Colabで `../planar_grasp_colab_single_ppo_reward_redesign_v6.ipynb` を開き、依存関係とバンドル展開のセルを実行する。開発フォルダと旧モデルは新規学習に不要。実験フラグは既定で全てFalse。

| 目的 | 設定セルで有効にする値 |
|---|---|
| CPUで共通20 seedの事前検証 | `RUN_REWARD_VALIDATION = True` |
| CPUで128遷移、PPO更新1回の確認 | `RUN_REWARD_SMOKE = True` |
| CPU結果を確認した後のGPU比較 | CUDAランタイムで `RUN_REWARD_GPU_COMPARISON = True` と `APPROVE_GPU_COMPARISON = True` |
| 保存済みv6モデルの100 seed独立評価 | `RUN_REWARD_FINAL_EVALUATION = True` と `FINAL_CHECKPOINTS = {'R6b': '…/R6b/latest_single_ppo.zip'}`。同じ実験の `R6b_task.json` も元の位置関係で保存する |

GPU比較は初期seed42、各65,536遷移、32,768および65,536遷移で共通20 seedの評価を実施する。比較は毎回独立したモデルから開始し、初期重みハッシュを照合する。結果ZIPは各実行ディレクトリに対応して生成される。GPU比較の可否は [検証結果](validation_report.md) を確認する。

開発環境では以下をこのディレクトリから実行できる。

```shell
python tools/build_notebook.py
python tools/check_standalone.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests
OMP_NUM_THREADS=1 python tools/smoke.py
OMP_NUM_THREADS=1 python tools/validate_v6.py
python tools/plot_v6.py
```

保存モデルの再分析は `python tools/replay_v5.py EXPERIMENT_DIR R4a`。R5a/R5b/R5cも同様。診断用の制御指令や保存済み軌道はPPOに渡さない。
