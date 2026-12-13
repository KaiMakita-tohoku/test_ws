# 知識の入口

起動時はAGENTS、ここ、decisions/current.md、tasks/current.mdの4ファイル。
以降は該当ルートだけを参照する。実験ログは必要な列だけを抽出する。

| 作業 | 追加ファイル |
|---|---|
| 報酬関数 | `decisions/reward_policy.md` `evidence/reward_design.md` `implementation/reward.md` |
| PPO探索 | `evidence/exploration.md` `evidence/action_space.md` `implementation/action_adapter.md` `implementation/ppo.md` `decisions/experiment_protocol.md` |
| Critic修正 | `evidence/critic_learning.md` `implementation/ppo.md` |
| v21再現 | `evidence/experiments/index.md` `evidence/experiments/v21.md` |
| GPU評価 | `implementation/evaluation.md` `implementation/logging.md` `decisions/experiment_protocol.md` |
| ZIP生成 | `implementation/notebook_and_archive.md` |
| PPO・Mixing・射影 | `decisions/training_policy.md` `evidence/advantage_mixing.md` `evidence/gradient_conflict.md` |
| 観測・安全性 | `decisions/observation_policy.md` `implementation/observation.md` `implementation/environment.md` `evidence/safety.md` |
| 把持・既知の不具合 | `evidence/grasp_and_transport.md` `evidence/known_bugs.md` |

メタデータ台帳は [catalog.md](catalog.md)。全体を読む必要がある場合に限って開く。
