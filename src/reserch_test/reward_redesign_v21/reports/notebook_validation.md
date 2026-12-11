# ローカルNotebook検証

- 19セクション、18コードセルの構文を確認。リポジトリ外のCWDから、プロジェクト位置を指定して全セルを実行した。既定のRUN・APPROVEは全てFalseで、学習や探索を開始しなかった。
- ipykernelのインプロセスKernelで、CPU軌跡収集、報酬再計算、SQLiteのオフライン4 Trial、CPU短縮PPO 2 Trialを実行した。
- Kernelを作り直し、SQLiteの完了Trial、512遷移のチェックポイント、PPO比較図と既存Studyの分析出力を読み込んだ。診断軌跡からMP4を生成し、インライン再生用HTMLと結果ZIPを確認した。
- 回帰は旧48件とv21 4件が通過した。
- この環境ではCUDAを検出できず、JupyterのTCPおよびIPCソケットが許可されていない。GUI経由の起動、実GPU・複数GPU、GPU本探索・候補比較・延長は未検証・未実行。
- 報酬成分別の割引和と実際のPPO Advantageを表示する。保存ログから成分別Advantage・勾配を再構成するための情報は揃っていない。
