# 既存Mobile PPO + 退避

Updated: 2026-12-15
Status: CPU reference and tensor task kernels validated, full GPU pending

既存Cの平面幾何モデルで、把持成立時の台車位置から0.75 m以上移動し、机から0.20 m以上離れて保持していることを退避成功とする。速度条件は設けない。既存Cと退避追加の比較は独立した論文再現系列として管理する。

CPU参照とTorch退避カーネルを src/reserch_test/paper_reproduction_retreat に保存。完全GPU環境、連続区間認証の等価性、CUDA性能は未確認。本学習は無効。

追加のCPU検証で、Tensor台車・アームをDLSからC2候補認証とサブステップまで接続した。10,000軌道で3ノード後に未解決5件、診断で127ノードまで再計算後に採否差0件。通常初期状態からの指令変更9試行は把持前衝突または指貫通で終了。入力の一般的な等価性、実機CUDA、グリッパを含む完全な環境stepは未検証。出典は実装フォルダの c2_comparison_cpu.json と witness_search.json。

## 離散不等式制約の実験系列

新規C-I/C-IRを src/reserch_test/paper_reproduction_inequality に実装。V20の固定高さ3自由度と同じ運動学を使用し、元CのDLS行動変換と報酬を維持。離散制約の候補と減速列を検査し、連続区間認証はC/C-Rの参照系列に保存。Tensorの環境stepをPPOへ接続し、CPUでCheckpointの再開を確認。CUDAは未実測。

C-I/C-IRの学習条件を維持し、標準CUDA rollout試験、rollout診断集計、再現用の異常保存を追加した。短縮CPU検証と人工異常の出力は実施済み。標準CUDAスモークと性能・Profilerは未計測。

提供CUDAログでSTANDARDの12,800遷移・640更新を確認。STANDARDを維持し、FAST128/256/512を同じ12,800遷移の別構成として追加。8ステップ予備速度から各FAST構成の学習速度は確定していない。

共通の不等式制約付きアームをA-I/B-Iの独立Notebookに接続した。Aは従来の10 Hz、Bは従来の15 Hzを維持し、Bの内部更新は減速列と整合する4等分の刻みに変更。既存A/B/CのNotebookは保持。短縮CPU検証のみ実施し、CUDAは各Notebookの起動時チェックで確認する。

A-Iの659,456遷移で近似KLのみ非有限となった。確率比のアンダーフローに備えて、A-I/B-Iの近似KLを元の対数確率差から計算するよう変更。短縮CPU試験と対数確率差−200の再現試験を両方で実施。停止時CheckpointのモデルとOptimizerは有限。CUDA継続は未実施。

C-IR-Autoを別系列として追加。既存の正常進入後に自動閉鎖し、幾何把持後はresetまで開放しない。行動4次元、観測16次元。自動閉鎖開始と正常把持を別集計する。参照は src/reserch_test/paper_reproduction_auto/README.md。

### 自動把持・前進限定の独立条件

- Notebook は `src/reserch_test/reproduction_C_inequality_retreat_auto_forward_gpu.ipynb`。既存 Auto の並進指令を全正規化範囲から [0, v_max] に写像する。左右輪の符号制限は追加しない。
- CPUの結果は `src/reserch_test/paper_reproduction_forward/test_cpu.py` と同ディレクトリの README を参照。同じ速度写像を適用した既存 Auto と256遷移で完全一致。後退禁止・その場旋回・部分reset、自動把持の人工状態、短縮PPOとCheckpoint再開を検証済み。
- CUDA Graph、Inductor、Triton GAEの実機動作、性能、学習結果は未検証。既存 STANDARD の収集区間はログ計時の約91.9%で、演算別のボトルネックは未計測。

### 前進限定の専用カーネル・ロールアウトグラフ

- 別Notebook `src/reserch_test/reproduction_C_inequality_retreat_auto_forward_fast_gpu.ipynb` を生成。COMPILE_GRAPH、FULL_GRAPH、FP64の台車SAT・指掃引SAT・制動系列検査を追加。
- SM 8.6向けのcubin生成、CPUでの前回版との256遷移一致、共有乱数によるロールアウト照合を確認。実機実行、判定一致、5,000 TPSの達成度は未検証。詳細は `src/reserch_test/paper_reproduction_forward_fast/README.md`。

### 前進限定の高速化 v2

- 旧実機run C_IR_AUTO_FORWARD_THROUGHPUT_20261216_201700_672773 はEAGERの1,024×50で1,360.29 TPS。収集が計時の約93%。旧高速候補はCUDA captureまたは連続値比較で不合格。例外に比較名とスタックがなかったため原因は確定していない。
- 別Notebook src/reserch_test/reproduction_C_inequality_retreat_auto_forward_fast_v2_gpu.ipynb にFP64の解析DLS、リセット候補コンパイル、既存SAT軸による早期終了、名前付き照合とエラーログ、通常ロールアウト上位比較を追加した。CPUで各256遷移を確認。CUDAでのcapture修正の成否と新しいTPSは未検証。

### 前進限定の高速化 v3

- v2実機run C_IR_AUTO_FORWARD_THROUGHPUT_20261216_205334_370366 ではCOMPILEが1,968.54 TPS。収集22.1094秒、PPO更新3.8997秒。Graph系のtracebackはアーム更新と観測のPythonタプルによる関節列参照を指していた。
- v3は静的スライス、GPU常駐インデックス、固定FK行列の再利用、段階的な大規模測定を追加。CPUの256遷移比較は完全一致。CUDA実機でのcapture・replay・性能は未検証。詳細は src/reserch_test/paper_reproduction_forward_fast_v3/README.md。

### 前進限定の高速化 v3.1

- InductorのTritonアクセス解析ではtorch.bool入力が8bitポインタになる。制動候補の論理否定をゼロ比較に置換し、指掃引・制動列・GAEの読込マスクも明示比較にした。PyTorch 2.15.0+cu132／Triton 3.9.0のオフライン解析で旧エラーを再現し、修正後の4カーネルで書込対象を出力だけに特定できた。
- 別Notebook src/reserch_test/reproduction_C_inequality_retreat_auto_forward_fast_v3_1_gpu.ipynb。単一ステップGraphの乱数生成を再生直前へ移した。CPUの256遷移とリセット乱数状態はv3と完全一致。CUDA実機実行は未検証。

### v3.1 本学習設定

- v3実機run C_IR_AUTO_FORWARD_THROUGHPUT_20261216_212531_635298 のFULL_GRAPHは1,024×50で5,145.51 TPS。収集9.63345秒、更新0.31697秒。
- v3.1の既定値をFULL_GRAPH・THROUGHPUT・seed42・累積300万に固定。1,024レーンの短縮試験を通過後に学習し、既定ではAUTO探索を実行しない。v3.1でのCUDA本学習と実測性能は未検証。

### 前進限定 v3.1 本学習と v3.2 統計修正

- 実測run C_IR_AUTO_FORWARD_THROUGHPUT_20261216_213922_596982 は3,020,800遷移・451.33秒・6,693.08 TPS。最終EAGER評価は正常把持28/100と12/100、退避は両方0/100。学習時の理由別・速度区分集計は不整合のため比較に使わない。
- 旧FULL_GRAPHが保持する集計用定数の寿命不足を弱参照で確認。CPUの意図的な表置換で誤った成功件数・空の速度ヒストグラムを再現し、報酬・終端・異常判定は完全一致。v3.2は固定アドレス更新とrollout境界照合を導入。CPUとCUDA実機の8環境×4ステップ×3 rolloutを通過。各rolloutで終了5、正常把持開始1、退避成功1、異常1。参照整合性、専用カーネル、PPO更新比較も通過。通常サイズの統計照合と修正後の長時間学習は未実施。詳細は src/reserch_test/paper_reproduction_forward_fast_v3_2/README.md。

### 比較実験の完了

- 保存済み方策をガイドなし基準として確定。最終正常把持28/100・12/100、退避0/100・0/100、平均把持速度0.599・0.667 m/s。旧学習時の不正統計を除外し、学習処理への影響は完全には否定できない。
- 実機検証ログは src/reserch_test/forward_v3_2_validation/20261216_223732_770298/execution.json。保存モデルと評価の固定参照は src/reserch_test/paper_reproduction_forward_fast_v3_2/baseline_reference.json。
- 既存5条件の追加学習は終了。共通GPU基盤はv3.2。次の本学習前に通常サイズの複数rolloutを照合する。

### 統計修正版でのガイドなし基準再取得（2026-12-17）

- 既存の追加学習終了方針を限定的に更新。v3.2でFULL_GRAPH・THROUGHPUT・seed 42・300万遷移の新規学習をユーザーが1回実行する。v3.1方策の継続学習は行わない。
- 1,024環境×50ステップ×3 rolloutのCUDA統計照合と短縮試験を必須化。学習時もPPO更新前に毎rollout検算する。通常サイズの実機照合と再取得の学習は実行待ち。

### v3.3 通常サイズのCUDA比較

- v3.2の通常サイズ検証で819,200要素中2,184要素が不一致と報告された。旧ログには比較名がなく根因は未確定。本学習は検証段階で停止。
- 別Notebook src/reserch_test/reproduction_C_inequality_retreat_auto_forward_fast_v3_3_gpu.ipynb は単一の初期状態と行動・乱数を共有し、連続rolloutで段階比較する。COMPILE_GRAPH照合時のreset入力と外部状態の引継ぎを修正。FULL_GRAPHの旧不一致との因果は未確認。CPU短縮照合は通過、CUDA実機の再照合は未実施。
