# Mobile manipulator 2D

現在の開発対象は単一PPOによる車体・アームの全身協調と非停止の幾何学的把持です。

- **[実行モニタの使い方（ブラウザで学習の進み具合を見る・家から見る）](monitor/README.md)**
- [Pick and Transport 報酬再設計の実行手順](reward_redesign_v1/README.md)
- [v5 移動把持カリキュラムの実行手順](single_ppo_curriculum_v5/README.md)
- [B1/B2：全身PPOの仕様と実行方法](rl/whole_body/README.md)
- [保持しているT1/T2の仕様](rl/README.md)
- [旧仕様・診断・整理記録](archive/historical_notes/README.md)
- [既存デモ・CSV・規則軌道](TRAJECTORY_ENVIRONMENT.md)
- [過去実験](archive/task1_d/)

2D運動学モデルで、物理的把持・転倒・接触力は再現しません。

## 実験と成果物の入口

- [現行 v31 のNotebook](reward_redesign_v31/planar_grasp_single_ppo_reward_redesign_v31.ipynb)
- [旧Notebook・共有ZIPの索引](archive/ARTIFACTS.md)
- [実験フォルダと旧runの索引](archive/DIRECTORIES.md)
- [今回の移動と旧パスの対応表](manifests/artifact_organization.json)

## 旧世代の研究記録

- [研究記録Notebook](planar_grasp_research_history.ipynb)
- [v11 Colab Notebook](planar_grasp_colab_single_ppo_reward_redesign_v11.ipynb)
- [v11の実行・再現手順](reward_redesign_v11/README.md)
- [整理記録、旧パス、復元方法](manifests/cleanup_report.md)

過去の報酬再設計Notebookと日時付き実験は archive へ格納し、元のパスを互換リンクとして維持した。旧ソース、現用・共有の環境／モデル、用途が確定しない資料は既存位置にある。

## v12のアーカイブ

[v12単体Colab Notebook](archive/reward_redesign/v12/planar_grasp_colab_single_ppo_reward_redesign_v12.ipynb) · [v12実行手順](archive/reward_redesign/v12/reward_redesign_v12/README.md) · [研究記録（v12追記済み）](planar_grasp_research_history.ipynb)。報酬と学習時探索の2×2比較。v11配布版と検証資料は旧パスの互換リンクからも閲覧できる。

## v13のアーカイブ

[v13単体Notebook](archive/reward_redesign/v13/planar_grasp_colab_single_ppo_reward_redesign_v13.ipynb) · [Colab実行手順](archive/reward_redesign/v13/reward_redesign_v13/README.md) · [距離設計](archive/reward_redesign/v13/reward_redesign_v13/grasp_distance_design.md)

## v14のアーカイブ

[v14単体Notebook](archive/reward_redesign/v14/planar_grasp_colab_single_ppo_reward_redesign_v14.ipynb) · [Colab実行](archive/reward_redesign/v14/reward_redesign_v14/README.md) · [期待収益分析](archive/reward_redesign/v14/reward_redesign_v14/expected_return_analysis.md)

## v15のアーカイブ

[v15単体Notebook](archive/reward_redesign/v15/planar_grasp_colab_single_ppo_reward_redesign_v15.ipynb) · [Colab手順](archive/reward_redesign/v15/reward_redesign_v15/README.md) · [設計](archive/reward_redesign/v15/reward_redesign_v15/v15_design.md)

## v16のアーカイブ

[v16単体Notebook](archive/reward_redesign/v16/planar_grasp_colab_single_ppo_reward_redesign_v16.ipynb) · [Colab手順](archive/reward_redesign/v16/reward_redesign_v16/README.md) · [設計](archive/reward_redesign/v16/reward_redesign_v16/v16_design.md)

## v17のアーカイブ

[単体Colab Notebook](archive/reward_redesign/v17/planar_grasp_colab_single_ppo_reward_redesign_v17.ipynb) · [実行手順](archive/reward_redesign/v17/reward_redesign_v17/README.md) · [CPU検証](archive/reward_redesign/v17/reward_redesign_v17/validation_report.md)

## v18の記録

[単体Colab Notebook](planar_grasp_colab_single_ppo_reward_redesign_v18.ipynb) · [実行手順](reward_redesign_v18/README.md) · [CPU検証](reward_redesign_v18/validation_report.md)

## v19

[単体Colab Notebook](planar_grasp_colab_single_ppo_reward_redesign_v19.ipynb) · [実行手順](reward_redesign_v19/README.md) · [CPU検証](reward_redesign_v19/validation_report.md)

## v20

[単体Colab Notebook](planar_grasp_colab_single_ppo_reward_redesign_v20.ipynb) · [設計と実行手順](reward_redesign_v20/README.md) · [CPU検証](reward_redesign_v20/validation_report.md)

## v21

[実験Notebook](reward_redesign_v21/planar_grasp_single_ppo_reward_redesign_v21.ipynb) · [ローカル実行手順](reward_redesign_v21/README.md) · [CPU検証](reward_redesign_v21/reports/validation.md)
