# v4 検証
- v2回帰79件のうち78件合格、CUDAなしで1件skip。v3回帰4件、v4回帰4件合格。生ログは validation/。
- CPU短縮は64環境・各2 stepの2 rolloutで256遷移。実PPO、独立評価、通常Aのcheckpointと確認出力を通し、モデル初期化1回とOptimizer置換0回を確認。これは配布Notebookの64 step設定とは異なる回帰テスト。
- 初回ZIPの後に追加した成果物が、再exportでZIPに入ることを確認。Notebookの追加セルでは finally でこのexportを呼ぶ。
- 外部作業ディレクトリでNotebookの全既定セルと埋め込みadaptive importを実行。互換依存を利用したため依存インストールのみ省略。22実験フラグ既定False。
- v3の保存済み2条件から計194 rolloutを照合。4 Phase終了モデルを共通2 seed、4難易度、計32 episodeでCPU再生。
- バンク拡張の予備実行は新規4 seed（300000～300003）とv2/v3の2モデルで計8試行、成功0。追加バンクの学習0／評価0で、目標30／10には未達。収集レポートは collection_probe/collection.json。v3元バンクは学習3／評価2軌道をそのまま同梱。
- 制約別診断は端点投影の棄却理由を記録し、再計画失敗数は別に記録する。CUDA全区間認証内の細かな棄却理由は取得していない。
- CUDAでのv4確認、全20 seedのPhase別再評価、397312遷移の適応型比較は未実行。READMEに実行設定を記載。
