# Mobile manipulator 2D

現在の開発対象は単一PPOによる車体・アームの全身協調と非停止の幾何学的把持です。

- [Pick and Transport 報酬再設計の実行手順](reward_redesign_v1/README.md)
- [v5 移動把持カリキュラムの実行手順](single_ppo_curriculum_v5/README.md)
- [B1/B2：全身PPOの仕様と実行方法](rl/whole_body/README.md)
- [保持しているT1/T2の仕様](rl/README.md)
- [旧仕様・診断・整理記録](archive/historical_notes/README.md)
- [既存デモ・CSV・規則軌道](TRAJECTORY_ENVIRONMENT.md)
- [過去実験](archive/task1_d/)

2D運動学モデルで、物理的把持・転倒・接触力は再現しません。

## 現行の研究記録と学習

- [研究記録Notebook](planar_grasp_research_history.ipynb)
- [v11 Colab Notebook](planar_grasp_colab_single_ppo_reward_redesign_v11.ipynb)
- [v11の実行・再現手順](reward_redesign_v11/README.md)
- [整理記録、旧パス、復元方法](manifests/cleanup_report.md)

過去の報酬再設計Notebookと日時付き実験は archive へ格納し、元のパスを互換リンクとして維持した。旧ソース、現用・共有の環境／モデル、用途が確定しない資料は既存位置にある。

## 現行 v12

[単体Colab Notebook](planar_grasp_colab_single_ppo_reward_redesign_v12.ipynb) · [実行手順](reward_redesign_v12/README.md) · [研究記録（v12追記済み）](planar_grasp_research_history.ipynb)。報酬と学習時探索の2×2比較。v11配布版と検証資料は旧パスの互換リンクからも閲覧できる。
