# Git管理外のデータ一覧

Updated: 2027-01-02
Use: reproduction

モデル、試験データ、動画はGitに入れていない。すべて開発PCの `/home/makita/test_ws-ee-fast/src/`（ブランチ ee-grasp-field の作業フォルダ、以下 `src/`）にある。**このPCにしかない。** 控えは確認していない。別の場所で再現するときは、下の「必須」のファイルを同じ相対パスに置く。

## 1. 環境

| もの | 場所 | 版 |
|---|---|---|
| Python環境 | `/home/makita/test_ws/env/isaaclab_venv` | Python 3.12.3、torch 2.10.0+cu128、isaacsim 6.0.1.0、isaaclab 6.1.14 |
| Isaac Lab | `/home/makita/test_ws/env/IsaacLab` | 同上 |
| ロボットのURDFとメッシュ | `src/urdf_zentai`（Gitのサブモジュール、別リポジトリ） | コミット 6b8c54e。`git submodule update --init` で取得。一部のコードは `/home/makita/test_ws/src/urdf_zentai` を直接読む |

## 2. V8を使うのに必須

`src/` で実行する。`torch.load` は `weights_only=False` が必要。

| ファイル | 用途 | 読み込み方 |
|---|---|---|
| `ee_field_rl/cache/n3_V8_u25.pt`（1.3 MB） | **採用したV8の重み**。SHA-256 `fbd1cad3335263215fae01574180b42aff832bc025e27a30964381e6ddf8d462` | `from ee_field_rl import estimate as ES; actor, form = ES.load()` |
| `ee_field_rl/cache/final_starts.pt`（0.3 MB） | 最終評価の2,048条件（開封済み） | `ES.scene('E1')`（配置はE0、E1、E2、E3a、E3b） |

軌道を作る例は解説書の18.4節。把持可能領域の関数はGitにある（`src/ee_grasp_field/results/explore_main/function.json`）。

## 3. 学習と評価の再現

| ファイル（`src/` から） | 大きさ | 用途 | 読み込み方 |
|---|---|---|---|
| `ee_field_rl/cache/n3_V8_u{0,5,10,15,20}.pt`、`n3_V8_state.pt` | 8 MB | V8の途中のモデル、再開用の状態 | `ES.load(name='n3_V8_u0')`。再開は `train.py` |
| `ee_field_rl/cache/n3_rounds/{0..24}.pt` | 70 MB | V8の各ラウンドの行動・報酬・判定・乱数の状態 | `torch.load(...)['rounds']['V8']`（`estimate.py`、`n3.py`） |
| `ee_field_rl/cache/{f1_V0,f1_V1,n1_V3,n1_V4,n2_V6,n2_V7}_u*.pt`、`*_state.pt` | 各9 MB | 比較した方式のモデル | `policy.load(torch.load(...))` |
| `ee_field_rl/cache/{f1,n1,n2}_rounds/` | 各約130 MB | 同、ラウンドの記録 | 同上 |
| `ee_motion/cache/main_starts_{0..3}.pt` | 6.4 MB | **学習の開始条件（必須）** | `train.py` が読む。`torch.load(...)[番号]` |
| `ee_motion/cache/starts_T.pt`、`ee_field_rl/cache/starts_T_E*.pt` | 0.1 MB | 開発用の128条件 | `evaluate.py` |
| `ee_field_rl/cache/final_plans_{0..7}.pt`、`final_phys_{0..7}.pt` | 8.8 GB | 最終評価30,720本の計画と物理の記録 | `final.py`。`torch.load(...)['V8', 'E1']` |
| `ee_field_rl/cache/final_rows.pt` | 9 MB | 同、1本ごとの指標 | `final.py table` |
| `ee_field_rl/cache/loop_{plans,phys,rows}.pt` | 420 MB | 横の補正の物理試験1,024本 | `loop.py` |
| `ee_field_rl/cache/need_{plans,phys,rows}.pt` | 620 MB | 誤差を入れた物理試験 | `need.py` |
| `ee_field_rl/cache/{cand,phys}_*.pt` | 約1 GB | 開発用128条件の計画と物理 | `score.py`、`passage.py` |
| `ee_field_rl/cache/verify_*.pt`、`again.pt`、`bench_*.pt` | 2.3 GB | 学習前の物理確認と速度の測定 | `check_report.py`、`bench.py` |

最終評価の集計結果は、Gitにある `src/ee_field_rl/results/final_result.json`。

## 4. 把持可能領域

| ファイル | 大きさ | 用途 | 読み込み方 |
|---|---|---|---|
| `ee_grasp_field/cache/explore/main1/data/`、`shards/` | 1.4 GB（`main1` 全体） | 213万試行の条件と結果 | `ee_grasp_field/explore/` |
| `ee_grasp_field/cache/explore/main1/final_{aim,measured,points}.pt` | 同上 | 最終判定の141,120試行 | `torch.load`（`ee_field_rl/check.py`） |
| `ee_grasp_field/cache/*.pt` | 0.1 GB | 閉鎖速度の選定、格子試験 | `ee_grasp_field/` の各プログラム |

## 5. 以前の方式と全身の探索（V8には不要）

| フォルダ | 大きさ | 内容 |
|---|---|---|
| `ee_geometry_rl/cache` | 1.3 GB | g1・g2・g3のモデルと記録 |
| `ee_motion/cache`、`ee_motion/data` | 4.2 GB | 混合ガウス、Flow、報酬RB・RWのモデルと評価（学習の開始条件は3章） |
| `ee_whole_body/cache` | 1.2 GB | 全身の追従、前進だけの探索 |
| `ee_reachability/cache` | 20 GB | 到達可能性の地図、全身の評価器（`evaluator.pt`）、全身の動作 |
| `ee_trajectory_far/results/**/*.pt` | 4 GB | 逐次的な方策（第2〜19段階） |
| `/home/makita/test_ws/src/ee_trajectory_{generator,isaac,rl}` | 1.2 GB（Git管理分を含む） | 最初の3系列のモデル |
| `/home/makita/test_ws/src/reserch_test` | 1.7 GB（同） | 関節目標角方式とそれ以前の研究 |

## 6. 動画と静止画

| フォルダ | 内容 |
|---|---|
| `ee_field_rl/results/videos` | V0〜V8の把持の動画 |
| `ee_geometry_rl/results/videos`、`ee_motion/results/videos_isaac` | g1〜g3、混合ガウスなど。同じ名前のPNGは動画の1コマ |
| `ee_trajectory_far/results/videos`、`videos_isaac`、`ee_reachability/results/videos_isaac` | 以前の方式 |

動画は保存済みの計画と物理の記録から作り直せる。

## 7. 退避用のブランチ（ローカルだけ）

`backup/*` は2026-12-03〜14に、大きなファイルをGitから外す前の履歴。EE軌道生成より前の研究（`src/reserch_test`、`src/line_segment_geenerator`）のモデル・ログ・ZIPを含む。mainには入れていない。
