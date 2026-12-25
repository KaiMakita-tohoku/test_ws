# 現在のタスク

Status: v3.2 baseline reacquisition prepared, user execution pending
Use: startup

Version: v31
GPU approval: none

上の版番号は関節目標角方式の既存タスク仕様を指す。現在の研究段階は以下の通り。

C-IR-Auto-Forwardの保存済み方策をガイドなし比較対象として確定した。実機の短縮統計照合は完了。既存成果物を保持し、v3.2でガイドなし基準を新規方策から1回再取得する。通常サイズのCUDA照合を通過後に限りユーザーが300万遷移学習する。

次の研究段階は台車用局所線分ガイド。観測・報酬・生成方法の指示を待つ。v3.2をGPU基盤とし、次の本学習前に通常サイズの複数rolloutで統計を照合する。

[比較実験と統計検証](paper_reproduction_retreat.md) ／ [関節目標角方式の学習予算検証](v31.md)

実機モデルの2026-12-23 CAD第2出力の点検と肩旋回ゼロの前方補正はCPUで完了。検証範囲と未確認事項は[完了記録](../archive/completed_tasks/zentai3_cad_20261223_2.md)を参照。

新系列（2026-12-23 ユーザー仕様書）：EEのオンライン軌道生成（上位層のみ）を src/ee_trajectory_generator に実装し、Stage 1〜3の短時間学習とA/B/C・非学習ベースラインの比較まで完了。詳細と未実施事項は[EE軌道生成](ee_trajectory_generator.md)。

新系列（2026-12-24 ユーザー仕様書）：3次元TCP＋YawのEEオンライン軌道生成を src/ee_trajectory_rl に実装。第2版（修正指示）で報酬・環境分布・カリキュラムを改訂し、短時間学習（50M）まで完了。非学習N0が全条件で上回り、200M本学習は報告確認待ち。詳細は[EE軌道生成（3次元）](ee_trajectory_rl.md)。

新系列（2026-12-25 ユーザー仕様書）：EE単体・IR自動閉鎖グリッパのオンライン把持軌道生成を src/ee_trajectory_isaac（Isaac Lab）に実装。第3段階（D0.5・D0の累積20M、同じ初期条件での対応比較、D1の診断）まで完了。停止してから直進するベースラインが全条件で約98%以上成功するため、比較はJerk・過剰進入・時間の兼ね合いで行う。D0.5はT5で成功率94.9%、Jerk 25%減、過剰進入8.1%。複数seedの本学習は承認待ち。詳細は[EE単体の把持軌道生成](ee_trajectory_isaac.md)。
