# Project cleanup and T1/T2 migration

実施日：2026-11-15。Gitを使わず、変更前バックアップを完了してから整理した。

## バックアップと保護

保存先（reserch_test外の独立ディレクトリ）：

`C:\Users\m-kai\OneDrive\Documents\python\project_backups\before_T1_T2_20261115_012904`

対象はreserch_test、runs、output、urdf_zentai、scripts全体。
2,242ファイル、234,750,937バイト。コピー前後の全ファイルSHA-256と元の再読込みを検査し一致。
BACKUP_MANIFEST.jsonに各相対パス・バイト数・hash、Python/依存パッケージ版を保存。
.venvとワークスペースの.pytest_cacheは除外。環境はrequirementsとパッケージ版から再構築する。
同じディスク/OneDrive配下のコピーであり、別媒体への災害対策バックアップではない。

整理後、元から存在するruns/output/urdf_zentai/scriptsの2,113ファイル・221,614,629バイトを
再検証し全hash一致。既存モデル、CSV、ログ、図、実験設定を削除・変更していない。
CLEANUP_VERIFICATION.jsonに検証結果を保存。新規baselineディレクトリは元資産に追加したもの。

## 調査

ファイル名だけでは分類せずPython ASTのimport、遅延import、設定Path、run側experiment.jsonを調査。
IMPORT_INDEX.jsonは整理後のimport一覧。
旧position_experimentはsuccess_selection/train_ppoから、terminal_comparisonは複数診断から参照されていた。
そのため単に移動せず、元モジュール名のimportlib互換入口を残した。
archive/task1_d/RUN_INDEX.jsonに既存20件のexperiment.jsonと対応するモデル・warm-start元を記録。
runs側のパスは移動しない。

## 構成の変化

整理前：

```text
python/
  reserch_test/
    mobile_manipulator_2d.py / manipulator_environment.py
    trajectory_tools.py / trajectory_view.py / trajectory_environment.py
    rl/
      configs.py / base_trajectory_env.py / train_ppo.py / evaluate_policy.py
      P1/P2・Y/R・U0-U3・各種診断の実装とドキュメントが混在
      experiments/ 旧設定16件
    test_*.py
  runs/ 全実験モデルと結果
```

整理後：

```text
python/
  project_backups/before_T1_T2_20261115_012904/
  reserch_test/
    README.md / PROJECT_CLEANUP.md
    mobile_manipulator_2d.py / manipulator_environment.py
    trajectory_tools.py / trajectory_view.py / trajectory_environment.py
    rl/
      passage_config.py / passage_core.py / passage_view.py / passage_tools.py
      configs.py / base_trajectory_env.py / train_ppo.py / evaluate_policy.py
      export_trajectory.py / policy_tools.py / lidar_observation.py
      experiments/t1.json / t2.json
      旧実験名.py（小さな互換ローダー）
      experiments/旧設定.json（load_config用のアーカイブ参照）
    archive/task1_d/
      rl/ 旧実験の本体9件
      experiments/ 旧設定の完全版16件
      docs/ 旧説明13件
      ARCHIVE_INDEX.json / RUN_INDEX.json
    test_*.py（互換回帰テストとT1/T2テスト）
  runs/ 既存資産を元の位置に保持 + t1_baseline/ t2_baseline/
```

## A：保持した共通・互換基盤

- ロボットの形状・FK/IK・差動二輪、机/物体/衝突判定、Trajectory/CSV、元デモと再生。
- LiDAR、状態/点群変換interface、headless処理、PPO学習、評価、描画、CSV出力。
- configs/load_config、Task1Core、LidarPathTaskCore、距離場、旧報酬・terminal trace、preflight。
  これらは既存モデル再現に必要なので残す。T1/T2計算は別のPassageCoreで、旧分岐を継承しない。
- success_selectionは旧実験用の任意機能として保持。T1/T2の標準学習経路からは呼ばない。
- 全既存テスト：アーカイブ後のimport・旧結果の再現性を検証する回帰資産なので保持。
- mobile_manipulator_2d.html、scripts、URDF等は用途を断定できず保持。

## B：アーカイブしたもの

計38件（実装9、設定16、説明13）。完全一覧はarchive/task1_d/ARCHIVE_INDEX.json。

実装：action_distribution_diagnostics、angular_sensitivity、checkpoint_regression、geometry_diagnostics、
oscillation_diagnostics、position_experiment、terminal_comparison、update_strength、yaw_experiment。
元名の.pyは小さなloaderで、archiveの本体を元のPythonモジュール名でロードする。
旧CLI `python -m reserch_test.rl.yaw_experiment ...` 等を維持し、テストのmock先も保持。
本体内の設定パスだけを互換位置へ調整。数値アルゴリズムは変更していない。

旧JSONの完全版をarchiveへ移動し、元パスにはarchived_configの相対参照を配置。
load_configは循環を検出して解決する。raw json.loadsで参照JSONを完全設定と解釈しないこと。
runs内のexperiment.jsonはもともとの完全設定のまま保持。
旧READMEとexperiments READMEも保存し、現行説明をT1/T2へ差し替えた。

## C：削除可能な再生成ファイル

reserch_test内の__pycache__を削除候補としたが、削除コマンドが自動承認レビューで拒否されたため残した。
実行環境が削除に承認を要求し、sandbox_approval=falseのため実行されていない。
削除ファイルは0件。結果はCACHE_CLEANUP.jsonへ記録。
モデル・評価CSV・ログ・図・設定は一時ファイルとして扱わない。
ワークスペース全体のキャッシュ・.venvは他の作業への影響が不明なので整理対象にしない。

## 追加・変更

T1/T2固有の4モジュール、新設定2件、新テストを追加。
既存configs/factory/Gym adapter/train/evaluate/exportへ限定的な分岐を追加。
train既定configはT1、旧Python設定の既定値は互換性のため保持。
新しいweights-only転移は観測名と行動スケーリングを検査しoptimizerをリセットする。
旧44Dと新44Dは同じ次元でも異なる観測意味なので拒否する。

## 検証

- 整理前108テスト成功。
- アーカイブ後、既存108テスト成功。
- T1/T2の境界・補間・衝突・報酬・Gym API・CSV・転移・共通CLIを検証。
- 各タスクにつき未学習決定的3、確率的3、規則制御3エピソードのみ実行（合計18）。
- 元資産のhashを整理後に再検査。
- PPO学習や大量評価は実行していない。
- 整理後最終チェックは既存108件＋新規16件＝124テスト成功、構文チェック成功。

T1/T2の数式・設定値・学習/評価/再生コマンドはrl/README.mdを参照。

## 全身PPO追加時の記録（2026-11-15）

追加変更前に `project_backups/before_whole_body_20261115_023521` へ再度バックアップ。
2,375ファイル・246,847,453バイト、全SHA-256一致を確認した。
P1/P2・Y/R・U系列は既にarchiveへ移動済みなので、重複移動・削除は行わない。
既存T1/T2も保持し、全身B1/B2はrl/whole_body配下に独立して追加。
アーカイブ参照・旧モデル・runsのパスは変更しない。
全身実装の仕様と制限はrl/whole_body/README.mdを参照。
