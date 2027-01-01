# ee_field_rl：把持可能領域を使うEE軌道生成（V0・V1・V2）

g2（`ee_geometry_rl`）の軌道・報酬・PPO・判定をそのまま使い、グリッパを `v040` に替え、把持の自由度を広げる。`ee_geometry_rl` のコードと g1〜g3 は変更していない。本学習 f1（V0・V1 各25更新）と n1（V3・V4 各25更新）は完了し、V4を採用した（結果は `knowledge/tasks/ee_field_general.md` 9章）。n2（V6・V7 各25更新）も完了し、V7は近道の基準を外れて採用はV4のまま（`knowledge/tasks/ee_field_n2.md`）。n3（V8：V7＋近道の費用0.2、25更新）も完了し、**現在の採用はV8**（`knowledge/tasks/ee_field_n3.md`）。規則（9章）と結果（10章）、把持後の減速と縁へ寄せた配置（11・12章）は `knowledge/tasks/ee_field_rl.md`。`src/` から実行する。

| ファイル | 内容 |
|---|---|
| `config.py` | V0・V1・V2の違い（`VARIANTS`）、採用した物理（400 Hz、間隔1 m）、判定、評価 |
| `trajectory.py` `policy.py` `reward.py` | 行動37個→軌道、マスク、g2の報酬（V2だけ場の費用） |
| `field.py` | 軌道の把持付近から場の入力を作る（診断とV2だけ） |
| `physics.py` | 高速化した物理、10 ms内の接触の割合、環境の間隔、GPU・CPUの記録 |
| `train.py` | 判定つきの物理 `World`、V0・V1の同時学習と再開（**本学習は要承認**） |
| `main.sh` | 学習→軌道→物理→B-F→全身の追従→集計→動画（**要承認**） |
| `evaluate.py` `whole.py` `film_after.py` | 学習後の128条件：手先、全身と集計、動画 |
| `result.py` | 最終の分析（V0とV1の対応比較、自由度、干渉、クリアランス、図）→ `results/result_f1.json` |
| `place.py` | 対象物を机の縁へ寄せた開始条件 E1（正接）・E2（5 mm）、その軌道と物理（512本） |
| `passage.py` `passage_report.py` | 取り去り完了までの速度、減速と机上横断の原因、E0〜E2の比較、図、動画 |
| `leave.py` `shortcut.py` | 出口までの速度と報酬（V4）、机上の近道で節約した距離（V5、設計のみ） |
| `outline.py` `sense.py` | 任意形状の机の共通幾何、LiDARの推定を前提にした観測（独立した設定） |
| `study.py` `score.py` `next.sh` | 保存済みデータによる検証とf1の再現、方式・配置ごとの成績表、V3・V4の学習と評価（**要承認**） |
| `next_report.py` | n1の図、経路の長さと減速箇所の分析、動画（保存済みの記録から） |
| `detour.py` `leaving_study.py` `after_n1.py` | 必要な回り込みを除いた遠回り、離脱の減速の原因と曲線の変更、n1後の分析（学習・シミュレータなし） |
| `n2.py` `n2_report.py` | V6・V7（離脱の簡単化）の学習前の検証と合否、n2の集計・原因・図・動画 |
| `n3.py` | V8（V7＋近道の費用）の学習前の検証、対象物への影響 |
| `n3_report.py` | n3の集計・採否・対象物の事象・図・動画（3つを並べ、上面図つき） |
| `near_edge.py` | 任意の輪郭での隙間の定義、縁付近の追加分析（保存済みデータだけ） |
| `final.py` | 未使用の2,048条件の評価（1回だけ。鍵付き。実行は `final.sh`） |
| `estimate.py` | 真値と推定値の分離（A〜D）、観測誤差への感度（学習・物理なし） |
| `lidar.py` | LiDARの取り付け（URDF）、対象物と縁の見え方、精度の下限 |
| `need.py` | 必要な認識精度：誤差の方向、分布、天板の余裕、誤差つきの物理1,536本 |
| `drive.py` | 差動二輪で走れる軌道でのLiDARの精度、取り付け・時刻などの許容値、天板の高さ |
| `wrist.py` | 手首カメラの見え方、位置の求め方、把持直前の軌道補正（学習・物理なし） |
| `loop.py` | 真値を分離した2回補正の計算と、物理確認1,024本（`wrist.chain()` の誤りを訂正） |
| `height.py` | 天板の高さの再推定と補正、把持中止の分析、計算時間、測定値での再評価（学習・物理なし） |
| `verify.py` `verify_report.py` `verify_figure.py` | 学習前の検証：判定、配置、1000 Hzと400 Hz |
| `bench.py` | 同時実行と単独実行の速度と一致、隣の環境との干渉 |
| `film3d.py` | 記録した状態をIsaac Simで描画 |
| `check.py` `check_report.py` `figures.py` `search_labels.py` | 最初の短時間確認（1000 Hz、間隔4 m） |
| `tests/test_all.py` `test_place.py` `test_outline.py` `test_next.py` `test_detour.py` `test_n2.py` `test_n3.py` `test_edge.py` `test_estimate.py` `test_lidar.py` `test_need.py` `test_drive.py` `test_wrist.py` `test_loop.py` `test_height.py` | 単体試験114項目（シミュレータなし） |

```bash
P=/home/makita/test_ws/env/isaaclab_venv/bin/python
$P -m ee_field_rl.tests.test_all
for c in A B C D; do $P -m ee_field_rl.verify run $c; done; $P -m ee_field_rl.verify report    # 検証の再現（約20分）
for w in both V0 V1; do $P -m ee_field_rl.bench $w; done; $P -m ee_field_rl.bench compare
$P -m ee_field_rl.film3d
bash ee_field_rl/main.sh f1 ログの場所        # 本学習と評価。承認後だけ。止まったら同じコマンドで続きから
$P -m ee_field_rl.result f1 25                # 最終の分析と図（シミュレータなし）
$P -m ee_field_rl.place starts; for c in cands phys; do $P -m ee_field_rl.place $c f1 25; done      # 縁へ寄せた配置（既存のファイルは上書きしない）
for c in plan report film; do $P -m ee_field_rl.passage $c f1 25; done         # 原因分析、比較、動画
for c in again leave shortcut sense board; do $P -m ee_field_rl.study $c; done      # 保存済みデータによる検証（シミュレータなし）
APPROVED=1 bash ee_field_rl/next.sh n1 ログの場所     # V3・V4の学習と評価。承認後だけ
for c in figures ways films; do $P -m ee_field_rl.next_report $c n1 25; done          # n1の図、分析、動画
for c in why forms; do $P -m ee_field_rl.leaving_study $c; done      # 離脱の減速（シミュレータなし）
for c in ways rewards starts lead memory views "reach policy" "reach even" "loop 12 0" "loop 12 1" figure; do $P -m ee_field_rl.after_n1 $c; done
for c in table why figures films; do $P -m ee_field_rl.n2_report $c; done      # n2の集計（filmsだけGPUを単独で使う。figuresの後）
for c in table events figures films together; do $P -m ee_field_rl.n3_report $c; done   # n3の集計（filmsだけGPUを単独で使う）
```

`cache/`（物理の記録、`verify_*.pt` は各0.5 GB前後）と動画はGit管理外（この端末の `/home/makita/test_ws-ee-fast/src/ee_field_rl`）。
