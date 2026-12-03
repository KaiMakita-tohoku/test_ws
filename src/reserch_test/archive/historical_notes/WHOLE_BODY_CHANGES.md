# Whole-body B方式 実装記録

## 新規ソース・設定

|ファイル|役割|
|---|---|
|rl/whole_body/config.py|B1/B2、動作・IK・グリッパー・センサ・報酬設定|
|rl/whole_body/arm.py|実URDFの3D FK、bounded DLS IK、実グリッパーSTL境界|
|rl/whole_body/motion.py|EE速度/加速度制限、Yaw連続化、関節制動距離制限|
|rl/whole_body/grasp.py|物体OBBと指間領域、遅延付き自動閉鎖FSM|
|rl/whole_body/geometry.py|3D机・脚・障害物、LiDAR可視高さ、輪郭距離、衝突・安全監視|
|rl/whole_body/core.py|単一方策の6行動、114観測、同時積分、報酬・終了・メトリクス|
|rl/whole_body/tools.py|学習前baseline、評価・方策単体/監視比較、車体/アームCSV|
|rl/whole_body/view.py|2D/3D同期、EE実/指令比較、時系列、slider再生|
|rl/whole_body/audit.py|URDF・自由度・静的幾何把持姿勢の事前確認|
|rl/whole_body/__init__.py|package|
|rl/whole_body/README.md|数式・次元・制限・実行手順|
|rl/experiments/b1.json / b2.json|新しい独立実験設定|
|test_whole_body.py|全身制御の短時間テスト23件|

## 変更した共通ファイル

- rl/configs.py：B1/B2設定ロードを追加。
- rl/task_d_core.py：whole_body_v1のfactory/観測スキーマdispatchを追加。
- rl/base_trajectory_env.py：114観測・6行動のGym adapterと遅延render。
- rl/train_ppo.py：既定B1、安全監視切替、114×6転移検査、grasp/IK/entropyログ。
- rl/policy_tools.py：観測意味の互換性検査。
- rl/evaluate_policy.py：全身評価adapter。
- rl/export_trajectory.py：既存車体CSV＋任意アームCSV。
- trajectory_view.py：記録されたq/グリッパー再生、記録センサ取付けPose。
- README.md / rl/README.md / PROJECT_CLEANUP.md：現行B方式と保持する旧タスクを区別。

既存のロボット本体、URDF/MJCF、モデル、結果、archiveの本体は変更していない。
旧P1/P2・Y/R・U系列は整理済みのため、重複移動しない。

## バックアップ・検証

`project_backups/before_whole_body_20261115_023521`：2375ファイル、246847453バイト、全hash一致。
既存モデル・結果・アーカイブの保護対象2228ファイルを最終確認しhash一致。
詳細はWHOLE_BODY_VERIFICATION.jsonとバックアップのBACKUP_MANIFEST.json。

既存124テストと新規23テストが成功。PPO.learnは実行していない。
新規テストはURDF FK一致、速度/加速度、周期Yaw、特異時の安全なIK失敗、指間OBB、
閉鎖遅延/逸脱/大きすぎる物体、非停止成功/停止失敗/速度履歴、
机・実メッシュ境界・安全監視、B2再現性、Gym checker、単一6出力MLP、CSV、旧再生、renderを検証。
構文チェック成功。

短い未学習方策の出力確認はruns/b1_validation（各0.5秒）とruns/b2_validation（各0.2秒）。
いずれも決定的/確率的各1エピソード。把持するまでの評価ではなく、接続・出力確認。
初期/開発途中のsmoke出力も消さず保持している。

## 幾何と物理の区別

`runs/b1_model_audit.json`では静的姿勢でclearance約0.057 m、机接触なし、幾何HOLDを確認。
これは移動把持の成功率・学習済み方策性能・物理的保持を証明するものではない。
物理成功率はnull。実機の有限関節制限はURDFに記載されておらず、設定値は運用制限。
Roll指令0と実Roll残差を区別し、把持成功にも許容検査を入れる。
アーム衝突は近似形状、安全監視は真値を用いたシミュレーション検証用。
実機安全、接触力・摩擦、把持後搬送、自己衝突、実物体認識は未実装。

学習・評価・CSV・可視化のコマンドはrl/whole_body/README.md。
