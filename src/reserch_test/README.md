# Mobile manipulator 2D

現在の開発対象は単一PPOによる車体・アームの全身協調と非停止の幾何学的把持です。

- **[実行モニタの使い方（ブラウザで学習の進み具合を見る・家から見る）](monitor/README.md)**
- [Pick and Transport 報酬再設計の実行手順](reward_redesign_v1/README.md)
- [v5 移動把持カリキュラムの実行手順](single_ppo_curriculum_v5/README.md)
- [B1/B2：全身PPOの仕様と実行方法](rl/whole_body/README.md)
- [保持しているT1/T2の仕様](rl/README.md)
- 旧仕様・診断・整理記録、過去実験（archive/）（削除済み：2026-12-19、commit 055ca907 のgit履歴にある）
- [既存デモ・CSV・規則軌道](TRAJECTORY_ENVIRONMENT.md)

2D運動学モデルで、物理的把持・転倒・接触力は再現しません。

## 実験と成果物の入口

- [現行 v31 のNotebook](reward_redesign_v31/planar_grasp_single_ppo_reward_redesign_v31.ipynb)
- 旧Notebook・共有ZIPの索引、実験フォルダと旧runの索引（archive/）（削除済み：2026-12-19、commit 055ca907 のgit履歴にある）
- [今回の移動と旧パスの対応表](manifests/artifact_organization.json)

## 旧世代の研究記録

- [研究記録Notebook](planar_grasp_research_history.ipynb)
- [v11 Colab Notebook](planar_grasp_colab_single_ppo_reward_redesign_v11.ipynb)
- [v11の実行・再現手順](reward_redesign_v11/README.md)
- [整理記録、旧パス、復元方法](manifests/cleanup_report.md)

過去の報酬再設計Notebookと日時付き実験を格納していた archive/ は削除した（削除済み：2026-12-19、commit 055ca907 のgit履歴にある）。旧ソース、現用・共有の環境／モデル、用途が確定しない資料は既存位置にある。

## v12〜v17のアーカイブ

v12〜v17のNotebook・実行手順・設計資料（archive/reward_redesign/）（削除済み：2026-12-19、commit 055ca907 のgit履歴にある）

## v18の記録

[単体Colab Notebook](planar_grasp_colab_single_ppo_reward_redesign_v18.ipynb) · [実行手順](reward_redesign_v18/README.md) · [CPU検証](reward_redesign_v18/validation_report.md)

## v19

[単体Colab Notebook](planar_grasp_colab_single_ppo_reward_redesign_v19.ipynb) · [実行手順](reward_redesign_v19/README.md) · [CPU検証](reward_redesign_v19/validation_report.md)

## v20

[単体Colab Notebook](planar_grasp_colab_single_ppo_reward_redesign_v20.ipynb) · [設計と実行手順](reward_redesign_v20/README.md) · [CPU検証](reward_redesign_v20/validation_report.md)

## v21

[実験Notebook](reward_redesign_v21/planar_grasp_single_ppo_reward_redesign_v21.ipynb) · [ローカル実行手順](reward_redesign_v21/README.md) · [CPU検証](reward_redesign_v21/reports/validation.md)
