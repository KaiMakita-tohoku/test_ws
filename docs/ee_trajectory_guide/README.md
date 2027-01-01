# EE軌道生成器 V8　技術解説書

止まらずに物をつかむ手先の軌道生成器V8について、原理・数式・実装・設計の理由・結果の限界を説明する資料です。強化学習、PPO、スプラインなどの予備知識は前提にしていません。

- **PDF**：[詳しい解説書](pdf/ee_trajectory_guide.pdf)、[概要](pdf/ee_trajectory_overview.pdf)
- **Markdown**：下の目次、[概要](overview.md)
- **対象のコード**：コミット `efd3e81c142d16e19f82ccd16628b4d690f1a95b`。本文のリンクはこの版の行に固定
- **数値の出どころ**：保存済みの結果と、保存済みモデルの推論。資料のための新しい学習・物理試験はない

## 目次

| 章 | 内容 |
|---|---|
| [1](chapters/01_background.md) | 研究の背景と目的 |
| [2](chapters/02_overview.md) | V8の全体構成 |
| [3](chapters/03_frames.md) | 問題設定と座標系 |
| [4](chapters/04_physics.md) | 物理環境とグリッパ |
| [5](chapters/05_observation.md) | 観測ベクトル |
| [6](chapters/06_actor.md) | Actorと行動空間 |
| [7](chapters/07_grasp_field.md) | 把持可能領域 |
| [8](chapters/08_action_to_path.md) | 行動からEE軌道への変換 |
| [9](chapters/09_spline.md) | スプラインの数学 |
| [10](chapters/10_reward.md) | 報酬設計 |
| [11](chapters/11_ppo.md) | 軌道単位の強化学習とPPO |
| [12](chapters/12_eight.md) | 同じ開始条件から引く8本 |
| [13](chapters/13_training.md) | 学習の実行方法 |
| [14](chapters/14_trace.md) | 1本の軌道を最初から最後まで追跡する |
| [15](chapters/15_history.md) | 手法の変遷 |
| [16](chapters/16_evaluation.md) | 最終評価と課題 |
| [17](chapters/17_correction.md) | センサを使用した軌道補正 |
| [18](chapters/18_code_guide.md) | コードを読むためのガイド。資料とコードの食い違いは18.7節 |
| 付録 | [A 記号と単位](chapters/A_symbols.md)、[B 用語集](chapters/B_glossary.md)、[C 設定値](chapters/C_settings.md)、[D 実験条件](chapters/D_conditions.md)、[E 年表](chapters/E_chronology.md)、[F 文献](chapters/F_references.md)、[G 演習の解答](chapters/G_answers.md) |

## 図と PDF の作り直し

```
cd docs/ee_trajectory_guide/scripts
P=/home/makita/test_ws/env/isaaclab_venv/bin/python
$P trace.py && $P checks.py                       # 図の元データと照合（保存済みモデルの推論。GPUを短時間使う）
for c in a b c d e; do $P figs_$c.py; done        # 図
npm install katex                                 # 数式の描画（リポジトリの外に置いてもよい）
KATEX=<katexの場所>/dist python3 build.py         # PDF（Chrome、pdftotext、Noto CJKフォントが必要）
python3 verify.py                                 # リンク、行番号、PDFのページのはみ出し
```

`trace.py` などは、Git管理外のモデルと記録を読みます（一覧は `knowledge/data_inventory.md`）。図の元データは `figures/data/` に残してあるので、本文とPDFだけならなくても作り直せます。本文を書き足すときのコードへの参照は、`expand.py` の冒頭に書いた書式で書くと、固定リンクに変わります。
