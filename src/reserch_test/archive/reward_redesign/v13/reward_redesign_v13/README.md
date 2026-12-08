# v13 Colab手順

親ディレクトリの学習NotebookをColabへ1ファイルとしてアップロードする。全実験フラグの既定はFalse。

| 目的 | 設定 |
|---|---|
| 短縮PPO | RUN_REWARD_SMOKE をTrue |
| CPUの幾何と固定軌道報酬 | RUN_REWARD_VALIDATION をTrue |
| D0・D1・D2の比較 | ColabでGPUを選択し、RUN_GPU_COMPARISONをTrue |
| v12延長実験の詳細分析 | RUN_ARCHIVE_ANALYSISをTrue、RESULTS_ZIPに追加学習結果ZIPのパス |

GPU比較は3条件各65,536遷移、64環境×64 step、seed 42、gSDE 4 step。同じ初期重みから開始し、32,768・65,536遷移で通常Aの共通20 seedを決定論的に評価する。過去モデルは不要。実験フォルダと結果ZIPが実行ごとに作成される。

学習時の近接窓には、前後の観測・行動・距離・報酬と実rolloutのAdvantageが入る。距離の正進捗と乖離費用は別のログ欄として記録する。評価エピソードでも10 cm閾値の立ち上がり、方向、速度、進入と貫通、最近接後の離脱量を取得する。

ローカル再現は build.py で再生成し、cpu_test.py で独立したCPU起動を検証する。run_probes.py は同じ行動列の報酬を比較する。run_archive_analysis.py はアーカイブ移動後にも対応し、手元のv12再生ログも追加解析する。

v12の旧Notebook・ソースは archive/reward_redesign/v12 に、実験ZIPと展開済み結果は archive/experiment_results にある。旧解析ツールをアーカイブで使う場合は、manifests/archive_v12_plan.json の対応を参照し、旧ツールが相対パスで期待する入力ZIPを指定するか、作業コピーへ配置する。
