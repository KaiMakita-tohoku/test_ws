# 既存Mobile PPO + 退避

Updated: 2026-12-17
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

### A-I-Auto・B-I-Auto（2026-12-17）

- ユーザー指示「Cと同様に指の間のセンサに反応したら勝手に閉じる仕様」に基づく。A・Bとも C-IR-Auto と同一の規則：掃引判定の正常進入で自動閉鎖、捕捉前の離脱で再開放、把持行動削除（6→5成分）、resetまで保持（開放なし）。Aの開放なしはユーザーが選択した。この選択により、Aの配置・開放・退避と成功には到達できない。報酬の式・重み、物理、PPOは不変。観測はAが35次元（直前行動5成分）、Bは23次元。
- 動機：Optuna探索で、0.10 m以内に到達した話の大半が指を閉じかけたまま約0.06〜0.10 mで停滞した（上記）。自動閉鎖で把持へ移るかを見る別条件。重み探索の結果とは別系列で比較する。
- 新規Notebook：src/reserch_test/reproduction_A_jung_inequality_auto_fast_gpu.ipynb、reproduction_B_fastgrasp_inequality_auto_fast_gpu.ipynb。生成元は paper_reproduction_ab_auto/build.py。既存Notebookは変更していない。TASK_MODE が A_I_AUTO・B_I_AUTO のため、旧Checkpointは読み込まない。
- 検証：CPUとCUDA実機で自動閉鎖・保持・再開放の合成試験、短縮学習とCheckpoint再開、graphとeagerのビット一致（A 64環境・B 48環境 × 48ステップ＋1 rollout）を通過した。学習は未実施で、GPU承認は未取得。
- 学習結果（ユーザー実行、2026-12-17 20:34〜、STANDARD 64×64、seed 42、既定重み、約3M遷移、src/reserch_test/paper_reproduction_ab_runs/A_I_AUTO_STANDARD_graph_20261217_203401_273865・B_I_AUTO_STANDARD_graph_20261217_203349_206914）：A・Bとも、途中評価12回と最終評価（決定論・確率的、各20話）で成功・把持とも0件。
  - A：学習中の自動閉鎖開始は計850回（後半の更新100回で149回）だが、把持は計3件。最終の決定論評価は時間切れ18話、車体衝突2話。最小距離は中央値約0.095 mで、0.10 m付近で約14秒停止して時間切れまで留まる。評価中の自動閉鎖は0回。報酬は接近項（approach_near・far、1話平均199）がほぼ全て。接近項は把持前の毎ステップに入り、0.08 mでも約0.92/ステップになる。300ステップ留まると約200で、grasp_bonus 10を大きく上回る。
  - B：学習中の自動閉鎖開始は2回、把持0件。最小距離が学習とともに増えた（0.49→1.34 m）。決定論評価は20話とも時間切れで、最小距離0.75〜1.70 m。報酬は radius＋base_speed（1話平均74）と gripper_far（45）が主で、どちらも対象に近づかなくても毎ステップ得られる。把持行動を除いたため手は常に開いており、gripper_far は常に最大になる。
  - 解釈（推定、1 seed）：自動閉鎖でも把持に移らない主因は報酬構造と考える。A・Bとも、近づかない（Aは手前で留まる）方策が把持を試みるより高い報酬を得る。Optunaで重みだけを変えても全試行0だった結果と整合する。Aで自動閉鎖が開始されても把持に至らない理由（850回中3件）は未確認。
  - C-IR-Auto-Forward v3.4 は検証段階（forward_v3_4_validation/20261217_212401_370544、再コンパイル上限で停止）で止まっており、学習は未実施。
- 自動閉鎖が把持に至らない原因の調査（2026-12-17、ユーザー指示）。スクリプトは保存していない（スクラッチ）。
  - 方法1（CUDA）：A-I-Autoの保存Checkpointで方策を確率的に再生した。学習と同じ64環境、curriculum 0.1、3000ステップ。自動閉鎖ごとに、把持・終了・進入解除までを追跡した。
  - 3,002,368遷移のCheckpoint：閉鎖開始45回、把持0。進入解除（指が再び開く）34回、指の貫通で終了11回。開始時、物体中心は指先から約0.047〜0.062 m前方にあった（進入判定は物体前縁が指先 tip=0.035 m を越えた時点）。45回中43回で、物体はそれ以上奥へ入らなかった（到達した最小x≥0.040）。進入解除34回のうち24回は、開始直後のステップで車体の前進速度が負（後退）になった。貫通11回は、開始時に車体の旋回が大きく（|ω| 中央値0.14 rad/s）、閉じかけた指に物体が横から当たった。
  - 1,003,520遷移のCheckpoint：閉鎖開始17回中、貫通11、進入解除6。学習初期は貫通が多く、後期は閉じ始めると後退する。貫通は終了と unsafe_penalty 10 を伴い、以降の毎ステップの接近報酬も失う。そのため、閉鎖開始自体を避ける学習になったと推定する（推定）。
  - 方法2（CPU）：物体を指の正面0.075 mに置き、アームを固定して車体だけを一定指令で動かした。
    - 直進なら前進指令0.05〜1.0の全てで把持した（約0.04 m奥へ進む必要がある）。横ずれ0.015 mでも把持した。
    - 旋回指令0.2以上と横ずれ0.025 mでは貫通で終了した。
    - 進入後に停止すると、把持されず閉鎖のまま保留になった。後退すると進入解除で再び開いた。
  - 物理モデルの所見（既存挙動、未修正）：物体がまだ指先より外にはみ出しているあいだは閉鎖目標が0になる（validがfalse）。そのため指は物体を挟まずに開度0まで閉じる。直進時は貫通と判定されず、物体が奥へ進むと開度0のまま把持が成立する。手動閉鎖（A-I・B-I・C）でも同じ式を使う。指の閉じ動作と物体の干渉は、掃引判定の対象外とみられる。物理の変更に当たるため未修正で、影響範囲も未確認。

### A-I-Auto-v2・B-I-Auto-v2（2026-12-18）

- ユーザー指示「1~3」（2026-12-18）：上記の調査で示した改善案1〜3をすべて実装した。v1の調査結果に基づく改良系列で、論文の報酬から外れるため再現実験ではない。
  1. 自動閉鎖の開始を、前縁進入からIRブレークビームセンサの遮断に変更した（ユーザー指定、2026-12-18：実機は片方の指から発光し、反対側の指で遮断を検出する）。光線は指の間を横切り、位置は指先からの距離 IR_BEAM_FROM_TIP（既定0.045 m）。捕捉前に遮断が解けると開く。当初は完全進入の幾何判定で実装したが、実機センサで得られない情報のため置き換えた。
  2. 物体が指の範囲に掛かっている間は、指が物体の幅より狭く閉じない。v2では閉鎖が完全進入時だけなので、実質は保護条件。手動グリッパ・v1・Cの物理は変えていない。
  3. 進捗なしで毎ステップ得られた項をポテンシャル差 Φ(s')−Φ(s) にした（割引なし、終了時も最終状態のΦ）。対象は、Aの接近項・検出項と、Bの radius・グリッパ形状項。Bの base_speed（速さの大きさ）は、車体から把持前位置までの距離 ×(−base_speed/dt) のΦに置き換えた。重みの値、その他の項、観測、行動、PPOは不変。
- 実装：src/reserch_test/paper_reproduction_ab_auto_v2/（build.py、validate_auto_v2.py、test_cpu.py、README.md）。生成Notebookは reproduction_A_jung_inequality_auto_v2_fast_gpu.ipynb と reproduction_B_fastgrasp_inequality_auto_v2_fast_gpu.ipynb。TASK_MODE は A_I_AUTO_V2・B_I_AUTO_V2。既存Notebookは変更していない。
- 検証（CPUとCUDA実機）：
  - 直進で進入すると、光線の遮断までは開いたままだった。光線0.045 mでは物体中心 x=0.007 m（Bは0.005 m）で閉鎖が始まり、物体幅（0.0400 m）まで閉じて把持した。v1は開度0まで閉じていた。
  - 光線を0.01 mにすると、x=0.037 m（Bは0.045 m）で早く閉じ始めた。指は物体幅で止まり、物体が奥へ入ってから把持した（2.の確認）。
  - 光線より手前の部分進入で停止すると閉じない。完全進入の位置に置くと把持し、resetまで保持した。物体が離れると開いた。
  - シェーピング項の1話合計は Φ(現在)−Φ(リセット) に一致し（8レーン×20ステップ、乱択行動）、静止時は0だった。
  - 短縮学習とCheckpoint再開が一致した。graphとeagerはビット一致した（A 64環境、B 48環境 × 48ステップ）。
  - CPUで、v1モードの40ステップ×8レーンがv1 Notebookとビット一致した。
- 学習結果（ユーザー承認、2026-12-18 18:52〜、エージェント実行、STANDARD 64×64、seed 42、既定重み、光線0.045 m、約3M遷移、src/reserch_test/paper_reproduction_ab_runs/A_I_AUTO_V2_STANDARD_graph_20261218_185246_761329・B_I_AUTO_V2_STANDARD_graph_20261218_185237_390365）：A・Bとも、途中評価12回と最終評価（決定論・確率的、各20話）で把持・成功は0件。学習中の自動閉鎖は、Aが計12回で把持3件、Bが計20回で把持4件。
  - A：途中評価の最小距離の中央値は、1.18 m（25万遷移）から0.17 m（150万遷移）まで縮んだ。その後0.6〜1.1 mへ戻り、最終の決定論評価は車体衝突14話・時間切れ6話（中央値0.71 m）。v1の「0.1 m手前で留まる」は解消したが、方策が崩れた。PPOの指標は、エントロピーが0.03→−9.2（4分割の平均）、近似KLの平均は最後の4分の1で1,324（スパイク）、clip率0.45〜0.65。v1はエントロピー4.8→0.2、KL 0.07〜0.18。
  - B：最小距離の中央値は、v1の1.34 mから0.55〜0.6 mになった。最終評価は時間切れ18・衝突2。止まった位置の大半は机の際（すき間の中央値0.04 m）。エントロピーは2.7→−4.1、clip率は0.51。
  - 解釈（推定、1 seed）：シェーピングで毎ステップの報酬の大きさが小さくなり（価値損失はv1の約1/100）、PPOの更新（1 rolloutあたり640回、10 epoch）が方策を過剰に動かして、分散が潰れたと推定する。Bは、車体の把持前位置へのΦが直線距離のため、机の角で局所最適になった可能性がある（机形状との照合は未実施）。割引0.99に対して非割引のΦ差を使っているため、(1−γ)Φ(s') の小さな毎ステップ項が残る（影響は小さいと推定）。
- 未確認：Bの approach_velocity（ガイド0.25 m以内の手先速度）は、物体付近で腕を振ると得られる可能性がある。この項は変更していない。
- v1の調査で見つかった指の閉じ込み（物体を挟まず開度0まで閉じる）が、手動グリッパのA-I・B-IとCの過去結果に与えた影響は未確認。

### C-IR-Auto-Forward-v2（2026-12-18）

- ユーザー指示「Cについても同様に改善して」（2026-12-18）。A/B-I-Auto-v2 の変更点1・2を、v3.4を元にした別系列へ入れた。
  1. 自動閉鎖の開始は、IRブレークビームの遮断（IR_BEAM_FROM_TIP、既定0.045 m）。捕捉前に遮断が解けると開く。
  2. 物体が指の範囲に掛かっている間は、指が物体の幅より狭く閉じない。
  - 変更点3（ポテンシャル型報酬）は入れていない。Cの把持前の報酬は距離・行動の罰だけで負であり、毎ステップ正の報酬を稼げる項がない。退避の項はすでにポテンシャル差。報酬・観測16次元・行動4次元・成功条件・PPO・アームはv3.4と同じ。
- 実装：src/reserch_test/paper_reproduction_forward_auto_v2/（build.py、validate_auto_v2.py、test_cpu.py、README.md）。Notebookは reproduction_C_inequality_retreat_auto_forward_v2_gpu.ipynb、TASK_MODE は C_IR_AUTO_FORWARD_V2。v3.4 Notebookは変更していない。v3.4のアーム保存データ再生は、タスクモードが異なるため省略した（制動境界の試験は実行する）。
- 検証（CPUとCUDA実機で同じ結果）：
  - 直進では、光線0.045 mで物体中心 x=0.010 m で閉鎖が始まり、幅0.0400 mで止まって把持した。光線0.01 mでは x=0.045 m で始まった。
  - 光線の手前（x=0.050〜0.055 m）で停止すると閉じない。指の間に置くと把持し、resetまで保持する。物体が離れると開く。
  - v1の試験、短縮学習とCheckpoint再開、短縮統計照合は通過した。CPUでは、v1モードの40ステップ×8環境がv3.4とビット一致した。
  - CUDAの64環境×50ステップ×3 rolloutの一歩照合は、COMPILE・COMPILE_GRAPH・FULL_GRAPHとも通過した（A/B-v2学習と同時に実行）。256・1024環境は未実行で、Notebookの段階照合で実行される。
- 学習結果（ユーザー承認、2026-12-18 20:19〜、エージェント実行、paper_reproduction_inequality_runs/C_IR_AUTO_FORWARD_V2_THROUGHPUT_v2_20261218_201910_810086）。
  - 条件：FULL_GRAPH、1024環境×50ステップ、seed 42、3,020,800遷移、光線0.045 m。学習前の段階照合（64→256→1024環境 × 3方式）は通過した。速度は約2,260 TPSで、A/B-v2と同時実行のため遅い。
  - 最終評価（各100話）：
    - 正常把持は決定論5・確率的6（基準v3.1は28・12）。退避成功は0・0。
    - 終了理由は、決定論が車体衝突50・指貫通50、確率的が56・44で、時間切れは0。基準の決定論は、衝突72・貫通21・時間切れ7。
    - 1話の中央値は18ステップ（基準20）。把持時の速度の中央値は0.84 m/s（基準0.60）。把持した話は全て、その後に車体衝突で終わった。
  - 学習中（最後のrollout）：完了2,796話のうち、衝突1,457・貫通1,339。自動閉鎖の開始は626回、正常把持は95回。
  - 解釈（推定、1 seed）：基準もv2も、ほぼ全話が約20ステップで衝突か貫通で終わる。把持前の報酬は毎ステップ −距離（1話平均 −13）で、衝突の罰は −10。このため、早く終了するほど報酬が高くなる構造で、全速で前進して衝突する方策になったと推定する。把持はその途中で偶然に起きている。v2で把持が減り貫通が増えた原因（光線位置・指の停止・seedのばらつき）は未確認。
- 未確認：v3.4 Notebook自体での再コンパイル修正のCUDA確認（同じ修正を含むv2では、64〜1024環境のFULL_GRAPHが通過）。

### A/B-I-Auto-v3・C-IR-Auto-Forward-v3（2026-12-18）

- ユーザー指示「すすめて」（2026-12-18）：v2の学習結果から提案した改善案1〜3を、それぞれ別系列として実装した。v2のNotebookは変更していない。
  1. A・B：PPOに target_kl を加えた。各epochの後、epoch平均の近似KLが PPO_TARGET_KL（既定0.02）を超えたら、そのrolloutの残りのepochを省く。同期はepochごとに1回。ログの ppo_epochs に実施epoch数を出す。PPOの変更はこの1点だけ。
  2. Bのみ：シェーピングのΦで、車体から把持前位置までの直線距離を、手先からガイド点までの距離に替えた（係数 base_speed/dt は同じ）。Bはv2から2点（1と2）を変えたため、効果を個別には分離できない。
  3. Cのみ：把持前の −距離 を、ポテンシャル差（Φ=−距離、割引なし、終了時も最終状態のΦ）にした。PPOは変えていない。
- 実装：src/reserch_test/paper_reproduction_ab_auto_v3/ と paper_reproduction_forward_auto_v3/（それぞれ build.py、validate_auto_v3.py、test_cpu.py、README.md）。
  - Notebook：reproduction_A_jung_inequality_auto_v3_fast_gpu.ipynb、reproduction_B_fastgrasp_inequality_auto_v3_fast_gpu.ipynb、reproduction_C_inequality_retreat_auto_forward_v3_gpu.ipynb。
  - TASK_MODE：A_I_AUTO_V3、B_I_AUTO_V3、C_IR_AUTO_FORWARD_V3。
- 検証（CPUとCUDA実機）：
  - target_kl：極小の閾値で1 epoch、0で全epoch。Bのポテンシャルの式が一致した。
  - Cの距離項は、各ステップのΦの差に一致した（159レーン・ステップ）。停止中は0で、v2モードでは罰が残る。
  - v2の試験、短縮学習とCheckpoint再開が通過した。CPUで、v2モードの40ステップ×8環境がv2 Notebookとビット一致した。
  - A/BのgraphとeagerはCUDAでビット一致（A 64環境、B 48環境 × 48ステップ＋1 rollout）。Cの64環境×50ステップ×3 rolloutの一歩照合は、3方式とも通過した。
- A/B-v3の学習結果（ユーザー承認「学習はじめて」2026-12-18、各seed 42の1本。STANDARD 64環境×64ステップ、graph、300万遷移、PPO_TARGET_KL 0.02、IR_BEAM_FROM_TIP 0.045。学習前のCUDA照合はgraph＝eagerのビット一致とCheckpoint再開が通過。出典 src/reserch_test/paper_reproduction_ab_runs/A_I_AUTO_V3_STANDARD_graph_20261218_222058_933240/、B_I_AUTO_V3_STANDARD_graph_20261218_222046_572386/）：
  - 評価は各20話（決定的・確率的）で、A・Bとも把持0、成功0。評価中の自動閉鎖も0。
  - A：決定的はタイムアウト20（v2は衝突14・タイムアウト6）、最小距離の中央値0.47 m（v2 0.71 m）。崩壊は止まった。最後の1/4のKL平均は0.11（v2は1,331）、最終エントロピーは−1.1（v2は−10.8）。ただしppo_epochsは692/733回で1になり、1 epoch目でKLが0.02を超えていた。学習中の自動閉鎖は0回。
  - A：距離の報酬項の1話合計は+0.31。Φ（0.5·exp(−25d²)+0.5·exp(−d²)）は[0, 1]の範囲なので、近づいて得られる合計は最大でも約1。v1の毎ステップ報酬（1話300ステップ）より桁違いに弱い（推測：接近が進まない主因）。
  - B：最小距離の中央値0.14 m（v2 0.59 m）、机との間隙0.11 m（v2 0.04 m）で、机の縁での停止は解消した。最終エントロピーは2.8（v2は−4.1）、KL平均は0.018〜0.025。ppo_epochsは平均3.6回から1.2回へ減った。
  - B：手先は0.12〜0.14 mでとどまる（20話中12話）。approach_velocity項（gd≤0.25で 0.1·exp(min(速度,3))）は停止中でも毎ステップ+0.1あり、1話平均+20.7を得ていた。gd≤0.1では毎ステップ −(角度誤差＋10·gd) の罰が始まり、0.1 mで約−1の段差がある。このため0.1〜0.25 mの輪の中で待つのが局所最適になった（推測。報酬の内訳から）。学習中の自動閉鎖は合計13回、把持3回で、いずれも最初の1/4。
  - 限界：1 seed、評価は各20話。
- C-v3の学習結果（ユーザー承認「学習はじめて」2026-12-18、seed 42の1本。THROUGHPUT 1024環境×50ステップ、FULL_GRAPH、300万遷移、IR_BEAM_FROM_TIP 0.045。出典 src/reserch_test/paper_reproduction_inequality_runs/C_IR_AUTO_FORWARD_V3_THROUGHPUT_v3_20261218_225702_427210/）：
  - 学習前のCUDA照合は、合否判定のものがすべて通過した。自由走行の軌道ずれは記録のみ。
  - 評価100話（決定的・確率的とも）：把持0、タイムアウト99、衝突1。中間評価（20話×12回）は2回目以降すべてタイムアウト。
  - 決定的評価の最終状態（中央値）：手先と物体の距離0.62 m、机との間隙0.30 m。距離項の合計は+0.73。
  - 学習中の自動閉鎖は6回、把持は1回（v2は19,884回と2,402回で、後半ほど増加）。KLは0.007〜0.015、clip率は0.02〜0.08で崩壊はない。エントロピーは5.66から3.31。
  - 解釈（推測）：時間の圧力がなく、タイムアウトに罰がない。残りの接近で得られるのは+0.6程度で、衝突の−10に見合わないため、手前で待つのが局所最適になった。v2の毎ステップ罰（重み1、1話最大約−90）は早期衝突を招いたが、物体の近くを探索させていた。
  - 限界：1 seed。

### C-IR-Auto-Forward-v4（2026-12-19）

- ユーザー指示「Cの実装はじめて」（2026-12-19）：C-v3の結果から提案した改善を実装した。v3のNotebookは変更していない。
- 変更点は1つ：把持前の距離項を「v3のポテンシャル差 −STEP_DISTANCE_WEIGHT×距離」にした。既定は0.03、範囲は[0, 1]で、0ならv3と同じ。
- 重みの根拠：1話は150ステップ、リセット時の手先と物体の距離は最大約2.03 m（1024環境で計測）なので、1話の罰の上限は9.15で衝突の10を下回る。
- 実装：src/reserch_test/paper_reproduction_forward_auto_v4/（build.py、validate_auto_v4.py、test_cpu.py、README.md）→ reproduction_C_inequality_retreat_auto_forward_v4_gpu.ipynb（TASK_MODE C_IR_AUTO_FORWARD_V4）。
- 検証：
  - CPUとCUDA実機：距離項の差分がΦの差＋重み×Φと一致（159レーン・ステップ）。重み0のv4がv3モードとビット一致。範囲外の重み（−1e-6、1+1e-6）を拒否。止まり続けた1話の距離項は−10より大きい（CPU −8.99、CUDA −6.72。リセット位置が異なる）。v3の試験も通過。
  - CPUのみ：v2・v1の試験、短縮学習とCheckpoint再開、短縮統計照合が通過。v3モードの40ステップ×8環境がv3 Notebookとビット一致。
- 注意：遠いリセット位置で止まり続けると約−9になり、物体の近くで衝突した場合（約−10＋接近分のΦ）とほぼ同じ。最も得なのは物体の近くで安全にとどまることになるよう設計した（推測。学習では未確認）。
- 未確認：学習前のCUDA照合（統計照合、COMPILE、COMPILE_GRAPH、FULL_GRAPH）と学習の効果。いずれもGPU承認待ち。
- 学習：ユーザー承認「123を始めて」（2026-12-19）でC-v4の学習を開始した。条件はC-v3と同じ（THROUGHPUT 1024環境×50ステップ、FULL_GRAPH、seed 42、300万遷移、学習前のCUDA照合と評価込み）。
- C-v4の学習結果（出典 src/reserch_test/paper_reproduction_inequality_runs/C_IR_AUTO_FORWARD_V4_THROUGHPUT_v4_20261219_012225_853970/。学習前のCUDA照合は合否判定のものがすべて通過）：
  - 評価100話：決定的はタイムアウト99・衝突1、確率的はタイムアウト98・衝突2。把持0、自動閉鎖0。
  - 最終の手先と物体の距離（中央値）：決定的0.34 m（v3 0.62 m）、確率的0.25 m（v3 0.65 m）。
  - 決定的20話のうち多くで、車体は停止し（停止時間約14.5 s）、手先は物体を中心とする半径0.30〜0.35 mの円上にあった。机との間隙は0〜0.62 mと広く散らばる。
  - 学習中の自動閉鎖は10回、把持は1回（v3は6回と1回）。KLは0.007〜0.017、エントロピーは5.66から3.77で、崩壊はない。
  - 解釈（推測）：重み0.03では、残り0.34 mを詰める得は約+1.8（Φ+0.34と罰の節約約1.5）にとどまる。物体の近くの衝突の−10に見合わず、待つ位置が手前に寄っただけになった。最後の0.3 mで光線を遮る経験がほとんどない（探索の不足）。
  - 限界：1 seed。

### A-I-Auto-v4・B-I-Auto-v4（2026-12-19）

- ユーザー指示「123を始めて」（2026-12-19）：A/B-v3の結果から提案した改善を実装した（学習は別承認）。v3のNotebookは変更していない。各タスクの変更は1点。
  - A：接近のポテンシャル Φ=0.5·exp(−25d²)+0.5·exp(−d²) を APPROACH_POTENTIAL_SCALE 倍にした（既定10。1ならv3と同じ）。
  - B：approach_velocity項（0.25 m以内で毎ステップ 0.1·exp(min(速さ,3))）を、−APPROACH_RING_POTENTIAL·min(手先とガイド点の距離, 0.25) のポテンシャル差に替えた（既定20。0.25 mから物体まで+5）。
- 実装：src/reserch_test/paper_reproduction_ab_auto_v4/（build.py、validate_auto_v4.py、test_cpu.py、README.md）→ reproduction_A_jung_inequality_auto_v4_fast_gpu.ipynb（A_I_AUTO_V4）、reproduction_B_fastgrasp_inequality_auto_v4_fast_gpu.ipynb（B_I_AUTO_V4）。
- 検証（CPUとCUDA実機）：
  - v4とv3を同じ行動で並べて動かし、観測と終了判定が一致した。報酬の成分の差は変更した式だけから生じていた（A 240、B 239レーン・ステップ。Bのうち0.25 m以内はCPU 76、CUDA 42）。
  - 重みの下限の上下で、受理と拒否が正しかった。Aの倍率1はv3モードとビット一致した。
  - v3・v2の試験、短縮学習とCheckpoint再開が通過した。graphとeagerはCUDAでビット一致した（A 64環境、B 48環境 × 48ステップ）。
  - CPUのみ：v3モードの40ステップ×8環境がv3 Notebookとビット一致した。
- 注意：Aは、物体の近くで衝突すると接近の+10と衝突の−10が打ち消し合う。確率的評価で衝突が増えないかを確認する必要がある。
- 学習結果（ユーザー承認「コミットして学習始めて」2026-12-19、各seed 42の1本。条件はv3と同じ：STANDARD 64×64、graph、300万遷移、target_kl 0.02。学習前のCUDA照合はgraph＝eagerのビット一致とCheckpoint再開が通過。出典 src/reserch_test/paper_reproduction_ab_runs/A_I_AUTO_V4_STANDARD_graph_20261219_012311_236657/、B_I_AUTO_V4_STANDARD_graph_20261219_012250_558317/）：
  - A：この系列で初めて評価で把持した。決定的は把持3（20話中）、タイムアウト17・衝突3。確率的は把持4、タイムアウト13・衝突4・指の貫通3。
    - 把持した話はすべて段階2（保持）まで進み、約15〜23 s保持したままタイムアウトした。搬送（段階3）には進まない。成功は0。
    - 学習中の自動閉鎖・把持は、最初の1/4に23回・3回、中盤は0回、最後の1/4に253回・61回で、終盤に増えている。
    - 学習中の主な失敗は指の貫通（最後の1/4で730回、衝突179回）。ppo_epochsはほぼ1のまま（677/733回）。
  - B：把持0。決定的はタイムアウト20。approach_velocity項の1話合計は0になった（v3は+20.7）。それでも手先は20話すべてで0.13〜0.17 mにとどまった。
    - 0.1 m以内で毎ステップ −(角度誤差＋10·gd) を払う把持前の罰の、すぐ外で待っている（推測）。
    - 学習の最初の1/4は物体に突っ込み（衝突6,114回）、自動閉鎖920回・把持119回が起きた。衝突を避けるようになってからは0回。
  - 限界：1 seed、評価は各20話。

### C-v4の重み比較とOptuna探索（2026-12-19）

- ユーザー指示「Cはその重みで学習しつつoptunaで最適化もして」（2026-12-19）。
- 重み0.1・0.3の学習：v4 Notebookをそのまま使い、STEP_DISTANCE_WEIGHTだけを学習セルの直前で上書きする。各run_dirの runner_overrides.json に記録する。条件はC-v4と同じ（THROUGHPUT 1024×50、FULL_GRAPH、seed 42、300万遷移）。
  - 最初の起動は、学習前のv4試験で止まった（重み0.1で、1話止まり続けた罰が−22.4、条件は−10より大きいこと）。この条件は既定0.03の設計値を確かめるもので、0.1・0.3では意図どおり満たさない。
  - 対応：Notebookは変更せず、照合は既定0.03で行い、重みは学習直前に変える。重みは報酬に線形に入るだけで、物理と学習経路は同じ。
- 重み比較の結果（各seed 42の1本、評価は決定的・確率的とも100話。出典 paper_reproduction_inequality_runs/C_IR_AUTO_FORWARD_V4_THROUGHPUT_v4_20261219_072127_367283（0.1）、…_072142_719075（0.3））：

  | 重み | 学習中の自動閉鎖（4区間） | 学習中の把持（4区間） | 決定的評価 | 確率的評価 |
  |---|---|---|---|---|
  | 0（v3） | 6/0/0/0 | 1/0/0/0 | 把持0、時間切れ99、距離0.62 m | 把持0、距離0.65 m |
  | 0.03（v4） | 6/4/0/0 | 1/0/0/0 | 把持0、時間切れ99、距離0.34 m | 把持0、距離0.25 m |
  | 0.1 | 127/32/1/3 | 30/12/0/1 | 把持0、時間切れ99、距離0.20 m | 把持0、時間切れ92、距離0.13 m |
  | 0.3 | 683/3166/2973/2999 | 83/627/825/1121 | 把持0、時間切れ95・衝突5、距離0.15 m | 把持10、指の貫通69・衝突25、距離0.07 m |
  | 1（v2、ポテンシャルなし） | 409/3327/6279/7963 | 32/319/674/1084 | 把持5、衝突50・貫通50、18ステップ | 把持6、衝突56・貫通44 |

  - 距離は最終の手先と物体の距離の中央値。重みを上げるほど近づき、学習中の閉鎖と把持が増えた。0.3では学習中の把持が最後まで増え続けた。
  - 0.3の確率的評価の指の貫通69話は、すべて指が全開（0.09 m）のまま、自動閉鎖なし（2話を除く）、手先と物体の距離約0.07 mで起きた。物体が指の間に入る前に指が物体に当たっている（横ずれか向きのずれと推測。未確認）。
  - 把持した話（0.3の確率的評価で10話）はどれも退避に進まなかった（時間切れ6、把持後の衝突4）。
  - 限界：各1 seed。
- Optuna：src/reserch_test/paper_reproduction_forward_auto_v4_optuna/（optuna_c.py、README.md）。
  - 探索対象は STEP_DISTANCE_WEIGHT のみ（0.01〜1、対数）。最初の試行はv4既定の0.03。
  - 目的関数は 成功率＋0.1×把持率＋0.01×閉鎖率＋0.01×近さ（決定的評価100話）。危険終了率を記録する。
  - CUDAでの配線確認（--smoke、照合省略、1 rollout×試行、評価4話）で、試行・再開・設定不一致の拒否が動いた。再開時にTPEが同じ提案を繰り返した（0.0561が2回）ため、sampler seedを「seed＋既存の試行数」にした。修正後の再開では別の値（0.4674）が提案された。smokeの出力は削除した。
  - 本実行：ユーザー承認「1,2,3を始めて」（2026-12-19）。12試行×100万遷移、seed 42、THROUGHPUT 1024×50、FULL_GRAPH。2026-12-19に12試行とも完了した（1試行約10分）。出典 paper_reproduction_inequality_runs/optuna/C_IR_AUTO_FORWARD_V4_step_distance_weight_v1/（trials.csv、summary.json）。
  - 結果（決定的評価100話、各試行100万遷移・1 seed）：重み0.013〜0.159の7試行は、把持0、危険終了1〜8%、距離中央値0.24〜0.46 m（重みが大きいほど近い）。0.291〜0.870の5試行は、危険終了96〜100%、距離0.056〜0.068 m、把持3〜13%。成功は全試行0。
  - 最良は0.778（把持13%、危険終了100%）、次いで0.870（11%）。0.16と0.29の間で、手前で待つ方策から近づいて危険終了する方策へ切り替わる。0.29以上の把持率は重みに対して単調でなく、ばらつきの範囲と考える（1 seed）。
  - 300万遷移の重み0.3（上記）は決定的評価で時間切れ95%だったが、100万遷移の0.291は危険終了96%だった。学習量で挙動が変わるため、100万遷移の順位は300万遷移の順位を保証しない。

### A-I-Auto-v5・B-I-Auto-v5（2026-12-19）

- ユーザー指示「AとBはその方向で実装して」（2026-12-19）：v4の結果から提案した改善を実装した（学習は別承認）。v4のNotebookは変更していない。各タスクの変更は1点。
  - A：搬送中の連続項（置き場所への向き、物体と置き場所の近さ、置き場所の近さ）を、Φ=[段階2・3]×（同じ和）のポテンシャル差にした。2つ目のシェーピング項（成分1）に入る。支持・解放・成功の事象報酬はそのまま。
  - B：0.1 m以内の把持前の罰を、Φ=[距離≤0.1]×（同じ値）のポテンシャル差にした。1つ目のシェーピング項（成分0）に入る。
- 実装：src/reserch_test/paper_reproduction_ab_auto_v5/（build.py、validate_auto_v5.py、test_cpu.py、README.md）→ reproduction_A_jung_inequality_auto_v5_fast_gpu.ipynb（A_I_AUTO_V5）、reproduction_B_fastgrasp_inequality_auto_v5_fast_gpu.ipynb（B_I_AUTO_V5）。
- 検証（CPUとCUDA実機）：
  - v5とv4を同じ行動で並べて動かし、観測・終了判定・段階が一致した。報酬の成分の差は変更した式だけから生じていた。
    - A：240レーン・ステップ、うち段階2・3が120。
    - B：239レーン・ステップ、うち0.1 m以内がCPU 23・CUDA 11、境界の出入りがCPU 8・CUDA 3。
  - v4・v3・v2の試験、短縮学習とCheckpoint再開が通過した。graphとeagerはCUDAでビット一致した（A 64環境、B 48環境 × 48ステップ）。
  - CPUのみ：v4モードの40ステップ×8環境がv4 Notebookとビット一致した。
- 学習：ユーザー承認「1,2,3を始めて」（2026-12-19）でA-v5・B-v5の学習を行った（v4と同じ条件、seed 42、300万遷移、2026-12-19完了）。
- 結果B-v5（出典 paper_reproduction_ab_runs/B_I_AUTO_V5_STANDARD_graph_20261219_072745_202831、評価各20話）：
  - 把持は決定的18・確率的14（v4は後半0）。学習中の把持は各区間3,018〜3,442で最後まで続いた。
  - 成功は50万遷移の評価で13/20まで出たが、75万遷移以降はほぼ0。最終の決定的評価は時間切れ17・衝突2・貫通1、成功0。
  - 原因（成分値からの推定）：B の成功は「保持2秒以上かつ物体が初期位置から0.15 m超」で、成功で終了する。保持中の報酬 hold×保持秒数＋held は毎ステップ入り、保持が長いほど大きい。成功ボーナスは無い。そのため成功しない方が得になる。最終方策は約12秒保持し、物体の移動0.08 mで時間切れ。保持項の1話平均は1,921（50万遷移時は267）。
- 結果A-v5（出典 paper_reproduction_ab_runs/A_I_AUTO_V5_STANDARD_graph_20261219_072803_415643）：把持は評価で決定的0・確率的0、学習中は計6件（Q0に5）。最小距離約0.07〜0.09 mで停滞、ppo_epochs はほぼ1。
  - A-v4と第3区間までの指標はほぼ同じで、違いはv4の最終区間に把持が急増した（61件）点だけ。v5の変更は把持後の段階だけに効くので、把持前の報酬はv4と同一。差は1 seedのばらつきの範囲と考え、v5が悪化したとは判断しない（未確認）。

- A-v5 seed 1：ユーザー指示「Aの学習」（2026-12-19）。A-v5 Notebookのまま SEED=1 だけを設定セルで変えて学習した（照合・学習・評価すべてseed 1、STANDARD、300万遷移、2026-12-19完了）。評価の初期状態seedは31000〜で共通。目的はseed 42で把持の出方がv4とv5で違った点が、ばらつきかを確かめること。
  - 結果（出典 paper_reproduction_ab_runs/A_I_AUTO_V5_STANDARD_graph_20261219_153218_519117、評価各20話）：把持は決定的0・確率的0（時間切れ17・衝突3）。学習中の把持は4区間で8/1/2/0、最小距離は約0.07〜0.10 mで停滞、ppo_epochs はほぼ1（679/733回）。
  - seed 42のA-v5（把持0、学習中6件）と同じ傾向。A-v4 seed 42の最終区間の把持急増（61件）は再現しておらず、例外的だった可能性が高い（v4の追加seedは未実施）。Aの主な問題は把持前（0.07〜0.10 mで止まる、または衝突・貫通）と、target_klで更新がほぼ1エポックで打ち切られる点と考える。

- C貫通の位置ずれ調査（ユーザー指示「Cの調査」、2026-12-19）：重み0.3の final.pt を確率的に100話再生した（CUDA、評価seed 31000〜、行動の乱数は評価と別なので話ごとの一致はしない）。各話の終了直前ステップで、グリッパ座標の物体位置（rel、x前方・y横）と、物体とグリッパの向きの差（90°周期で折り返し、±45°）を記録した。スクリプトは scratchpad（pen.py）で、成果物には残していない。
  - 終わり方：指の貫通66、衝突28、時間切れ6（評価の69・25・6とほぼ同じ）。
  - 貫通66話：横ずれ|y|の中央値0.057 m（最大0.109）。|y|<0.025 mは8話、0.025〜0.045 mは17話、0.045 m以上は41話。左右は29対37で偏りなし。向きの差の中央値0.48 rad（27°）、0.3 rad超は46話。指は全開（0.09 m）、前方x中央値0.055 m。3ステップ前も横ずれ0.048 m。
  - 解釈：全開の指の間に物体が入れる横ずれは、向きが合っていても±0.025 m（27°回っていれば約±0.018 m）。貫通の大半はこれを大きく超え、物体は指の外側、指先付近に当たっている（指先の位置x≈0.03 mは v2 試験の閉鎖開始位置からの推定）。光線を指先側に移しても、指の間に入らない物体には効かないので、主因の対策にはならないと考える。
  - 限界：1 seed、1方策。rel の基準点と指先の位置関係は推定。

### B-I-Auto-v6（2026-12-19）

- ユーザー指示「Bの実装」（2026-12-19）。B-v5の結果から提案した1点を実装した（学習は別承認）。v5 Notebookは変更していない。
  - 保持中の毎ステップ項 hold×保持秒数＋held×[保持中] を、Φ=hold×min(保持秒数, 2 s)＋held×[保持中] のポテンシャル差にした。グリッパのシェーピング（成分3）に入り、成分4の保持項は0。上限2 sは成功の保持時間。1回の保持で得られる量は最大 hold×2＋held＝4.2 で、物体を離すと戻る。
- 実装：src/reserch_test/paper_reproduction_b_auto_v6/（build.py、validate_auto_v6.py、test_cpu.py、README.md）→ reproduction_B_fastgrasp_inequality_auto_v6_fast_gpu.ipynb（B_I_AUTO_V6）。
- 検証（CPUとCUDA実機）：
  - v5と同じ行動で並べて動かし、観測・終了判定・保持時間が一致した。報酬の差は成分3がΔΦ、成分4がv5保持項の符号反転、他は0（8環境×45ステップ、保持172レーン・ステップ、2 sを超えた保持48レーン・ステップ）。
  - v5・v4・v3・v2の試験、短縮学習とCheckpoint再開が通過した。graphとeagerはCUDAでビット一致（48環境×48ステップ）。CPUのみ：v5モードの40ステップ×8環境がv5 Notebookとビット一致。
  - 所見：v5の held 項は Python float×boolテンソルのため float32 に丸められていた（0.2との差約3e-9）。v6のポテンシャルは float64。

- B-v6学習：ユーザー指示「Bの学習とCの実装始めて」（2026-12-19）。STANDARD、seed 42、300万遷移。2026-12-19完了。
  - 結果（出典 paper_reproduction_ab_runs/B_I_AUTO_V6_STANDARD_graph_20261219_161641_003971、評価各20話）：学習中の成功率は4区間で0/13.6/57.5/57.2%（話数7,380/3,844/5,791/5,164）。B-v5の学習後半は保持したまま時間切れだった。
  - 評価は揺れた：250万遷移で決定的に成功8/20（把持10）、最終は決定的に把持4・成功0、確率的に把持11・成功0。最終方策で把持した話は、7〜11秒保持し、物体はガイド位置から0.01〜0.10 mしか動かず時間切れ（成功には0.15 m超が必要）。
  - 解釈（推定）：保持項の上限で「持ち続ける得」は消えたが、成功（物体を0.15 m動かす）へ進める報酬もない（成功ボーナスなし、残るのは向き罰・行動罰）。そのため成功と時間切れの間で方策が揺れる。最良の途中Checkpointは250万遷移。


### C-IR-Auto-Forward-v5（2026-12-19）

- ユーザー指示「Cの実装始めて」（2026-12-19）。貫通の位置ずれ調査（上記）から提案した1点を実装した（学習は別承認）。v4 Notebookは変更していない。
  - 接近のポテンシャルを Φ=−d−ALIGN_WEIGHT×clamp(1−d/ALIGN_RADIUS,0,1)×m にした。m=|横ずれ y|＋(sx/2|sin t|＋sy/2|cos t|)−min(sx,sy)/2 で、物体の外形が中央・向き一致の場合より横にはみ出す量。全開の指に入るのは m<0.025 m。既定 ALIGN_WEIGHT 1.0、ALIGN_RADIUS 0.3 m。
  - STEP_DISTANCE_WEIGHT の既定は0.3（比較対象のv4重み0.3にそろえた）。毎ステップ罰は距離だけ。
- 実装：src/reserch_test/paper_reproduction_forward_auto_v5/（build.py、validate_auto_v5.py、test_cpu.py、README.md）→ reproduction_C_inequality_retreat_auto_forward_v5_gpu.ipynb。照合記録は forward_auto_v5_validation/、run名は _v5_。
- 検証（CPU）：幾何（中央0、整列時|y|、45°で h(√2−1)=0.0083、半径外で項なし）、報酬式（成分0＝ΔΦ−w·d、16環境×20ステップのうち半径内149レーン・ステップ）、ALIGN_WEIGHT=0 でv4モードとビット一致、境界の上下、v4・v3・v2試験、タスク試験が通過した。v4モードの40ステップ×8環境がv4 Notebookとビット一致。v4試験はv4既定の0.03で実行する。
- 検証（CUDA実機）：v5・v4・v3・v2試験とタスク試験、64環境×50ステップ×3 rolloutの COMPILE・COMPILE_GRAPH・FULL_GRAPH が通過した。
  - 初回はFULL_GRAPHのキャプチャ中に失敗した。物体サイズを毎ステップ self.tensor() でCPUからGPUへ転送していたため。Pythonのfloatで計算するよう直した（値は同じ。CPU試験も再通過）。

### 指と物体の押し（A・C、2026-12-19）

- ユーザー指示「対象物と指の物理的挙動をより現実に近づける（指にぶつかったらその分対象物がズレるなど）とどうなるか見たい」（2026-12-19）。質問への回答：対象はAとC、並進＋回転、失敗は「台から落ちた」と「閉じたのに掴めない」（−10、終了）。
- 実装：src/reserch_test/paper_reproduction_push/（build.py、push_method.py、validate_push.py、test_cpu.py、README.md）→ reproduction_A_jung_inequality_auto_v5_push_fast_gpu.ipynb（A_I_AUTO_V5_PUSH、元はA-v5）、reproduction_C_inequality_retreat_auto_forward_v4_push_gpu.ipynb（C_IR_AUTO_FORWARD_V4_PUSH、元はC-v4、STEP_DISTANCE_WEIGHT 0.3）。元のNotebookは変更なし。
  - 物理：把持前に指（左右と付け根の箱）が物体に重なると押す。準静的平面押し、指との接触は摩擦なし、台との摩擦は一様圧力の楕円limit surface。並進 f·n、回転 f(p×n)/c²、f=depth/(1+(p×n)²/c²)、c=物体底面の中心からの平均距離（0.0153 m）。アームの1サブステップの相対運動を PUSH_SUBSTEPS=32点で評価（1点2 mm以下、指の厚さ5 mm）。
  - 失敗：物体中心が台の外（落下）、または自動閉鎖で開き0まで閉じて何も掴まない（掴み損ね）。終了理由の番号2を push_failure と改名して流用（罰と統計配列は元と同じ）。info に object_dropped、grasp_missed、push_depth、object_shift。
  - 把持条件から前方進入の判定を外した（押しでは貫通が起きない）。物体が指の間に完全に入っていることは引き続き必要。
  - 元の規則を確かめる試験（指の貫通、v2〜v5）は BASE_MODE で、バックエンド・graph・統計照合と短縮学習は押しモードで実行する。
- 検証：
  - CPU（A・C）：validate_push（面押しで回転0・接触で停止、指先の角で押すと時計回り、30 mm押し込んでも指を越えない、非接触で姿勢がビット一致、横から近づくと押されて終わらない／元モードは指の貫通、台から落ちると push_failure、正面からは把持、掴み損ねの判定式）、元規則の試験、BASE_MODEが元Notebookとビット一致。すべて通過。
  - CUDA実機：Aは validate_push、v5〜v2、短縮学習、graph＝eagerのビット一致（64環境）が通過。Cは validate_push、v4・v3・v2、タスク試験、COMPILEバックエンド照合が通過。
  - 所見（既存の問題）：C の verify_backend('COMPILE_GRAPH') は Checkpoint再開後の観測が一致しない（関節位置・速度、最大0.4）。元の C-v4 Notebookでも同じく失敗した。通常の流れは学習に使うバックエンド（FULL_GRAPH）だけを照合するため表に出ていなかった。COMPILE_GRAPHでの学習再開は使わないこと。
  - 所見：試験用スクリプト（harness）から verify_backend('FULL_GRAPH') を呼ぶと、アーム制動のTritonカーネルのコンパイルで失敗した（変更していない部分）。Notebookの検証の流れ（run_validate.py、学習・評価オフでセル0〜8）では同じ照合が通ったので、harness側の問題と判断した。
  - 修正：初回のNotebook検証で、統計照合の固定状態（物体を台の外の手先位置に置く）が「落下」と判定され止まった。落下は「押されて動いた物体」が台の外に出たときだけにし、1e-12 m以下のめり込みは接触とみなさないようにした（CPU試験は再通過）。
  - C押し版のNotebook検証（CUDA）：バックエンド選択と照合（FULL_GRAPH）、短縮統計照合、64・256・1024環境×COMPILE・COMPILE_GRAPH・FULL_GRAPHの統計照合が通過（STANDARD_STATISTICS_PASSED=True）。
- 既知の性質：IRセンサは物体が指の間にあるときだけ反応し、指は物体の幅で止まるので、掴み損ねはほぼ起きない見込み（学習で回数を記録）。物体の初期位置は台の端から0.025 m（中心y=−0.275、台の端−0.3）で、−y方向へ押すと落ちやすい。
- 別件の所見（コードで確認、2026-12-19）：Aの自動閉鎖モード（A_I_AUTO系列すべて）では released が常にFalseで、掴んだ物体を離さない。段階4は released からしか設定されず、Aの成功は「段階4で退避」なので、A_I_AUTO系列は構造上成功できない。A-v2〜v5の成功0はこれと整合する。搬送・支持までは到達しうる。

### A：掴んだまま走り去る（2026-12-19）

- 経緯：「AはB等と同じように掴んで移動するところまでをタスクとしたい」の指示で、成功を「2 s保持かつ0.15 m移動」にした版（A_I_AUTO_V5_MOVE）を作り、CPU・CUDA試験まで通した。その後「とったまま走り去って欲しい」「Cと同じだけどもっと走り去るスケールは大きくして欲しい。他も今後は同様にして」「（報酬は）離れた距離の前後の差」の指示を受け、置き換えた。MOVE版は学習・コミット前だったため、Notebookと生成元を削除し、生成元を paper_reproduction_a_runaway/ に改めた。決定は decisions/current.md に記録。
- 実装：src/reserch_test/paper_reproduction_a_runaway/（build.py、validate_runaway.py、test_cpu.py、README.md）→ reproduction_A_jung_inequality_auto_v5_runaway_fast_gpu.ipynb（A_I_AUTO_V5_RUNAWAY、A-v5から）、reproduction_A_jung_inequality_auto_v5_runaway_push_fast_gpu.ipynb（A_I_AUTO_V5_RUNAWAY_PUSH、A-v5押し版から）。
  - 成功：保持中、車体が掴んだ地点（grasp_base）からRUNAWAY_DISTANCE＝1.5 m以上、車体と把持台の間隔がRUNAWAY_CLEARANCE＝0.2 m以上（Cの退避と同じ形、距離はCの2倍）。success_bonus 20、成功で終了。
  - 外した項：搬送（向き・物体と置き場所・置き場所、v5の搬送ポテンシャル）、支持ボーナス、解放ボーナス、退避。
  - 加えた項：Φ＝RUNAWAY_PROGRESS×[保持中]×min(離れた距離,1.5)/1.5（既定10）を2つ目のシェーピング成分へ。
  - 作業空間はx −3〜5 m、y −4〜3 m、制限時間30 s、最高速度0.6 m/s。初期の車体は(−0.7, −0.8)付近、把持台の中心は(0.15, 0)。1.5 mの後退は作業空間に収まる。置き場所の台（3, −2）は障害物として残る。
  - v2〜v5の試験と validate_ab の解放・退避の固定条件は LEGACY_MODE で、短縮学習・Checkpoint・graphは新モードで実行する。
- 検証（CPU、押しなし）：validate_runaway が通過。直進で掴んだ（8ステップ目）後に後退し、31ステップ目に成功。成功の前の離れた距離は1.494 m。話の途中は元モードと物理・観測が一致し、外した項は0、接近・把持・罰の成分は元と一致、第2成分＝検出ΔΦ＋距離ΔΦ。成功条件の境界：距離1.5 m±1e-9 m、間隔0.2 m±1e-6 m（二分法で配置）の両側、保持なしは不成功。設定値の範囲外は拒否、境界値は受け入れ。
- 検証（CPU、押しなし・押しあり）：validate_runaway、v2〜v5、validate_ab（Checkpoint再開を含む）、押し版は validate_push が通過し、元モードは元Notebookとビット一致。CUDA実機（押しなし・押しあり）：validate_runaway、validate_push、v5・v2、validate_ab が通過し、graph＝eagerがビット一致（64環境×48ステップ）。graphの速度は押しなし1015、押しあり586遷移/秒（単独実行、64環境）。
- 学習（2026-12-19開始、ユーザー承認「1,2は実行して」）：A_I_AUTO_V5_RUNAWAY と A_I_AUTO_V5_RUNAWAY_PUSH、seed 42、300万遷移、STANDARD、graph、並行実行。
  - 19:38頃にディスク満杯（OSError 28）で両方停止。押しなしは1,003,520遷移、押しありは602,112遷移のCheckpointが残った（paper_reproduction_ab_runs/A_I_AUTO_V5_RUNAWAY_STANDARD_graph_20261219_184318_183654、…_RUNAWAY_PUSH_…_20261219_184522_256828）。
  - ユーザー指示「checkpointから再開」で、RESUME_TRAINING・CHECKPOINT_PATH を指定して再開（新しい実行フォルダに続きを記録）。学習曲線は2つのフォルダを合わせて見る。結果は未取得。

### B・C：掴んだまま走り去る（2026-12-19）

- ユーザー指示「1,2は実行して。B,Cの走り去る版を作って。」（2026-12-19）。1・2はAの走り去る版（押しなし・押しあり）の学習（seed 42、300万遷移）。
- 実装：src/reserch_test/paper_reproduction_runaway_bc/（build.py、validate_runaway_b.py、validate_runaway_c.py、test_cpu.py、README.md）→ reproduction_B_fastgrasp_inequality_auto_v6_runaway_fast_gpu.ipynb（B_I_AUTO_V6_RUNAWAY、B-v6から）、reproduction_C_inequality_retreat_auto_forward_v4_runaway_gpu.ipynb（C_IR_AUTO_FORWARD_V4_RUNAWAY、C-v4重み0.3から）。
  - 成功（A・B・C共通）：保持中、車体が grasp_base から1.5 m以上、把持台との間隔0.2 m以上。B・Cは制限時間15 s、最高速度1 m/s（Bは前進のみ）、作業空間と把持台はAと同じ。
  - B：元の成功（2 s保持かつガイドから0.15 m）を置き換え。Φ＝RUNAWAY_PROGRESS（10）×[保持中]×min(d,1.5)/1.5 を2つ目のシェーピング成分へ。成功ボーナス RUNAWAY_SUCCESS_BONUS＝20（Aのsuccess_bonusと同値、元のBにはない）を5つ目の成分（v6では0）へ。v6の保持ポテンシャルは残す。
  - C：RetreatConfig の距離を0.75→1.5 m。退避のポテンシャル（重み5、γ0.99、Φ＝min(d/D, 間隔/0.2)）と成功ボーナス10は元のまま。統計照合の固定状態（レーン3）は grasp_base を「成功距離＋0.25 m」先に置く（元モードでは1.0 mで同じ）。
- 検証（CPU）：B は validate_runaway（距離1.5 m±1e-9、間隔0.2 m±1e-6の両側、保持なし不成功、成功時だけボーナス20、元の成功条件で終わらない／元モードでは終わる、ポテンシャル差＝P×[保持]×min(d,D)/D、設定値の境界）、v6〜v2、validate_ab が通過し、元モードは元Notebookとビット一致。C は validate_runaway（D−0.1／D+0.1／0.85／0.65 mのレーンで新モード[0,5,0,0]、元モード[5,5,5,0]、続くレーンのシェーピング＝5×0.99×Φ'、設定値0は拒否）、validate、validate_forward、v2〜v4 が通過し、元モード（重み0.3）は元Notebookとビット一致。
- 検証（CUDA）：B は validate_runaway、v6・v2、validate_ab が通過し、graph＝eagerがビット一致（48環境×48ステップ、graph 381遷移/秒、A学習2本と同時実行）。C はNotebookの検証の流れ（run_validate.py、セル0〜8、EXPORT_RESULTS=False）で、validate_runaway を含むCUDA検証、バックエンド選択と照合（FULL_GRAPH）、短縮統計照合（成功レーンの固定状態を含む）、64・256・1024環境×COMPILE・COMPILE_GRAPH・FULL_GRAPHの統計照合が通過（STANDARD_STATISTICS_PASSED=True）。初回の実行はディスク満杯で結果書き出し中に停止し、再実行した。
- 学習（2026-12-19開始、ユーザー承認「BCの学習を始めて」）：B_I_AUTO_V6_RUNAWAY（STANDARD、graph）と C_IR_AUTO_FORWARD_V4_RUNAWAY（THROUGHPUT、FULL_GRAPH、学習前に統計照合を実行）、seed 42、300万遷移。A走り去る版2本と同時実行。
- 結果（4本とも300万遷移で完了、seed 42、各評価20エピソード。出典：paper_reproduction_ab_runs/A_I_AUTO_V5_RUNAWAY_STANDARD_graph_20261219_184318_183654 と _194534_781164（再開分）、A_I_AUTO_V5_RUNAWAY_PUSH_STANDARD_graph_20261219_184522_256828 と _194748_952443、B_I_AUTO_V6_RUNAWAY_STANDARD_graph_20261219_205505_700095、paper_reproduction_inequality_runs/C_IR_AUTO_FORWARD_V4_RUNAWAY_THROUGHPUT_runaway_20261219_214156_796976。中断時に書きかけだった evaluation_1003520.json（A押しなし旧フォルダ）は壊れており除外）：
  - A押しなし：把持0（決定論評価・確率評価とも）。学習中の把持は最初の1/4で5回のみ。終了理由は時間切れが大半で、残りは指の貫通と車体衝突。A-v5と同じく把持に到達しない。
  - A押しあり：決定論評価 成功8/20（失敗：車体衝突5、押し失敗5、時間切れ2）、確率評価 成功11/20。途中評価の最高は250万遷移の17/20。学習中の成功率は後半3/4で約91%。成功時の掴んだ位置からの距離1.50〜1.60 m、テーブルからの距離1.1〜1.7 m、所要43〜66ステップ（1件197）。終盤に押し失敗（物体を台から落とす）が増えた（275万遷移で10/20）。
  - 押しの有無の差：同じ報酬・設定で、押しなしは把持0、押しありは学習中91%。押しなしでは指が物体に触れると指の貫通で終了するが、押しありでは物体がずれて把持に至れることが差の候補（未検証）。
  - B：成功0。150万遷移では18/20を把持し0.4 m前後まで動いたが全件車体衝突。200万遷移以降は時間切れが大半になり、確率評価では把持11件すべてが掴んだ位置から動かず（0.00〜0.01 m）時間切れ。掴んだ後の保持時間は8〜12 s、車体の向きは−10〜−42°、テーブルからの距離0.02〜0.32 m。当初は保持で報酬を稼ぐ挙動と推定したが、報酬コードを読むと保持中に正の毎ステップ報酬はない（保持のポテンシャルは2 sで上限、残る毎ステップ項は向き罰と行動罰で負）。代わりに、把持後も接近用の項が残っていた：(1) 把持前の地点（ガイドの手前）へ車体を向かせる毎ステップの向き罰（0.2×角度差）、(2) 手先とガイドの距離のポテンシャル（0.2×距離/dt＝離れると−3/m）、(3) ガイドから0.2 m離れるとグリッパのポテンシャルが近い形（最大1）から遠い形（0.2/(1+2×閉じ具合)）へ下がる。150万遷移の衝突18件は、掴んだ後に左へ最大角速度で回り（向き−30°→+30〜70°）、台に当たっていた（終了時の台との間0、掴んだ地点から0.4 m前後）。(1)が車体を台の方へ回し、(2)(3)が走り去るほど報酬を減らしたと考える（コードと評価記録からの推定。項ごとの寄与は未測定）。
  - C：成功0。学習中の把持率は最後の1/4で6.1%、走り去り成功0。決定論評価（100件）は把持0で時間切れ92、確率評価は把持7（静止把持5）・成功0。停止時間の割合が学習後半で59%に増え、動かない方策に収束した。
  - 限界：各評価20件（Cの最終評価は100件）、seed 1本。
  - A押しなし・押しありの最終評価の補足（evaluation_det/sample.json、各20話）：押しありの成功19話はすべて物体が押されて動いており、最接近距離0.005〜0.025 m。押しなしの指の貫通7話は最接近0.049〜0.081 m（指が物体に入る前に当たる）、時間切れ23話は最接近の中央値0.11〜0.20 m（手前で待つ）。押しで位置・向きのずれが吸収されて把持に至っていると考える（推定）。車体衝突は両方とも各4〜5話・13ステップ前後で、開始直後に起きる。
- Checkpoint整理（ユーザー指示「チェックポイントはbest.ptとfinal.ptだけ残して削除していいよ」、2026-12-19）：上記4本の学習フォルダで、途中評価と同じ遷移数のcheckpointのうち成功数（同数なら把持数）が最大のものを best.pt に改名し、他の checkpoint_*.pt を削除した。A押しあり：250万遷移（2,502,656、成功17/20）。B：150万遷移（1,502,208、把持18/20、成功0）。C：100万遷移（1,024,000、把持2/20、成功0）。A押しなしは全評価で把持0のため best.pt なし（final.ptのみ）。再開前の旧フォルダ2つはcheckpointなし（評価・学習記録は残る）。
- Checkpoint整理（続き、ユーザー指示「4本以前のも同様に削除していい」、2026-12-19）：paper_reproduction_ab_runs と paper_reproduction_inequality_runs の以前の学習・Optuna試行（58フォルダ）に同じ規則を適用し、約3.4 GBを空けた。把持・成功が一度もない学習は best.pt なし（final.ptのみ）。final.pt がない6フォルダ（A_I_STANDARD_20261215_220008_910828、A Optuna試行8〜11、B Optuna試行6〜9）は、モデルが残らなくなるため最新のcheckpointを1つ残した。削除したうち238ファイルはgit管理下だった（履歴から復元できる。削除は未コミット）。archive/ のcheckpointは対象外。その後、ユーザー指示「じゃあ消しちゃって」（2026-12-19）で src/reserch_test/archive/ をフォルダごと削除した（約3.9 GB。旧平面把持の報酬再設計v2〜v17・単一PPOカリキュラムの結果・コード・Notebook・メモ）。git管理下の約3.6 GBは commit 055ca907 の履歴から復元できる。git対象外の377ファイル（約0.5 GB、旧runのcheckpoint zipと共有zip）は復元できない。現行コードからの参照はなかった。evidence等の出典欄に削除の旨を追記した。best.pt の出典遷移数は scratchpad の記録（ckclean.txt）にあり、主なもの：B-v5 500,736（成功13/20）、B-v6 2,500,608（8/20）、C_IR_AUTO_STANDARD 2,009,600（5/20）、C-v4重み0.3 1,024,000（把持6/20）。

### 走り去る版の2つ目（B・C、2026-12-19）

- ユーザー指示「実装始めて」（2026-12-19）。上記の結果分析から実装した（学習は別承認）。元のNotebookは変更していない。
- 実装：src/reserch_test/paper_reproduction_runaway_v2/（build.py、validate_runaway2_b.py、test_cpu.py、README.md）。
  - B：reproduction_B_fastgrasp_inequality_auto_v6_runaway2_fast_gpu.ipynb（B_I_AUTO_V6_RUNAWAY2、B走り去る版から）。保持中は、向き罰を0、1つ目のシェーピング成分（接近のポテンシャル）は把持したステップより後は0、グリッパのポテンシャルはガイド近くの形（保持中は一定）。把持したステップの接近の分は元どおり払う。成功・ボーナス20・距離のポテンシャル10・罰・観測・行動・PPOは走り去る版と同じ。当初の改善案（保持中の時間切れに罰）は、保持で稼ぐ挙動がなかったため入れていない。
  - C：reproduction_C_inequality_retreat_auto_forward_v5_runaway_gpu.ipynb（C_IR_AUTO_FORWARD_V5_RUNAWAY、C-v5から）。C-v5の接近（横ずれのポテンシャル）に走り去る成功（1.5 m、0.2 m）を組み合わせた。Cは把持後に接近の項がないため、Bの変更は当てはまらない。照合記録は forward_v5_runaway_validation/、run名は _v5_runaway_。
- 検証（CPU）：B は validate_runaway2（保持中の移動で成分0・1が0、2つ目の成分＝P×(min(d',D)−min(d,D))/D、他の成分は走り去る版と一致、走り去る版では成分0・1が0でないこと、把持したステップの成分0は走り去る版と一致、保持なしは全成分一致、ポテンシャル一致）、走り去る版の試験（走り去る版モード）、v6〜v2、validate_ab が通過。B_I_AUTO_V6_RUNAWAY と B_I_AUTO_V6 の40ステップ×8環境が元Notebookとビット一致。C は validate_runaway、validate、validate_forward、v2〜v5 が通過し、C_IR_AUTO_FORWARD_V5 が元Notebookとビット一致。

### ディスク満杯と整理（2026-12-19）

- ルート（468 GB）の空きが0になり、A走り去る版の学習2本とC走り去る版のNotebook検証（結果書き出し中）が停止。主な使用量は ros2_ws 263 GB、test_ws 46 GB、isaacsim 25 GB（読み取りのみで確認）。
- ユーザー承認のもとで削除：C押し版・C走り去る版の検証の書き出し（paper_reproduction_inequality_runs の *_PUSH_*、*_RUNAWAY_*、forward_runaway_validation）、コンパイルキャッシュ .forward_v2_cache（一部がgit管理だったため、git status に削除として出る。未コミット）。
- ユーザー指示「現時点でコミットしてからresearch_testフォルダ内のABCに関わらないファイルや結果フォルダ」→ コミット 055ca907 の後、本研究（reward_redesign_v18以降、archive）を除く初期実験を削除：reward_redesign_v1〜v11 と日付付き v2〜v10、single_ppo_curriculum*、single_ppo_videos_*、transport_reuse、projection_diagnosis_*、planar_grasp_colab_*.ipynb（89項目、すべてgit管理でgitから復元可、__pycache__ と archive へのリンクを除く）。git管理外のモデル・結果を含む transport_output_20261120_131037_23fe57cc、multi_gpu_output_20261119_191732_d070c6c5、pickup_stability_analysis は残した。削除はgit上未コミット。
- 再実行するNotebook検証は EXPORT_RESULTS=False（大きなzipを書かない）にする。

### v3.4 アーム制動長の整数境界（2026-12-17）

- v3.3のCUDA照合（forward_v3_3_validation/20261217_142700_527314）で、COMPILEのrollout 0がadvantage step 0、レーン43・53・60で不一致となった。保存PTの解析（CPU）では、レーン43のstep 4〜5にULP差（7e-17）がある。step 6で制動長が分岐した。EAGERは joint1 rate −1.080000000000001 から ratio 27.000000000000025、ceilで28になった。COMPILEは −1.0799999999999994 から 26.999999999999986、ceilで27になった。速度比 1−1/28 と 1−1/27 が保存値と一致する。
- 原因の仮説：ratio=2|rate|/(accel·h)は最大加速度で加速した時点で実数として整数になる。CPU EAGERの64環境×50ステップでは、採用判断のうち整数ちょうど160件、上側の丸め誤差611件（最大+2.9e-13）、下側563件。ceilの不連続が最頻値の上にある。CPUのInductor C++では再現しなかった（max|Δq| 1.6e-10、分岐差0）。CUDAでの再現と解消は未確認。
- 修正：length=ceil(ratio−1e-8)。前任のguard案（外側に加算）は整数ちょうどの全件を+1 tickにし、EAGERの挙動も大きく変えるため置換した。制動減速度は accel/2·(1+1e-8) 以下で、上限accelは緩めない。尾部の検証は従来どおり。CPU試験では境界の上下35例と保存値2件（共に27）、制動の数値積分（最大減速度2.00000001 ≤ 4）を確認した。採用ratioと新境界の距離は最小9.999e-9。整数ちょうどと下側の丸めは旧版と同じ長さで、上側の丸め（n+1→n）だけが変わる。旧版の学習結果とは制動長が一部異なる。
- Notebook：src/reserch_test/reproduction_C_inequality_retreat_auto_forward_fast_v3_4_gpu.ipynb（生成元 paper_reproduction_forward_fast_v3_4/build.py）。順序は保存PTのstep 0〜6再生（legacy・fixed × EAGER・COMPILE）、境界試験、GAE、FULL_GRAPH検証、短縮統計、64→256→1024環境 × 50ステップ × 3 rollout × COMPILE・COMPILE_GRAPH・FULL_GRAPH。結果は forward_v3_4_validation/。CPU試験 test_cpu.py は通過した。CUDA実行は未実施。A-I・B-IのOptunaでGPU使用中のため。
- 未確認：drive.substep の ceil(speed·duration/0.01) も同種の格子上の不連続を持つ可能性がある（今回の不一致には未関与）。
- CUDA実機結果（ユーザー実行、forward_v3_4_validation/20261217_200811_412984）：保存PTの step 0〜6 再生で、legacyは COMPILE が step 1 substep 2 に制動長 4→5 の分岐を再現した。fixedは離散差なし、1e-8超の差なしで、原因の解消をCUDAで確認した。境界試験（compile一致を含む）、GAE、FULL_GRAPH検証、短縮統計（8×4×3）は通過した。
- 次の失敗：64環境×50ステップの COMPILE rollout 0 で、arm内部状態だけが状態許容誤差（atol 1e-8、加速度 1e-7、rtol 0）を超えた。最初はレーン5 step 20 の velocity（差1.2e-7、最大は加速度1.0e-5、q 3.4e-8）。obs・reward・value・advantage・returns と、reason・fault・grasp・reset の離散事象は全一致した。
- レーン5をsubstep単位で再生（CUDA、COMPILEは保存値と一致）：初期差は step 2 の q 2.8e-17。指令の数値ヤコビアン（差分幅1e-5）がqの差を約100倍に増幅し（target差 5e-12）、requested=(target−q)/h でさらに50倍になる。step 13 substep 2 で requested が速度・加速度の制限に掛からなくなり、2.5e-10 の差が状態へ入った。離散分岐（chosen、accepted、length、valid）は全substepで一致した。原因は、参照（EAGER）アルゴリズム自体の連続的な感度と推定される。浮動小数の演算順序が変われば、COMPILE以外でも発生しうる（CPU EAGER と CUDA EAGER も step 3 で 2e-12 ずれる）。
- ユーザー決定（2026-12-17）：合否は、PPO入出力（従来の2e-6/1e-6）と離散事象（reason、fault、grasp、reset、brake_ready・age・length、entry・departing・grasped）の完全一致で判定する。連続状態は記録のみとする。さらに各rolloutの開始時に、最適化側の状態を参照状態へ同期する。v3.4 build.py に実装し、CPU試験（離散差は不合格、連続差は記録のみ）を通過した。
- CUDA 64環境×50ステップ×3 rollout（同期あり）：COMPILEは通過した（rollout内の最大差は velocity 1.1e-6、q 4.1e-8）。COMPILE_GRAPH は rollout 1 で不合格になった。レーン34の観測 joint_0_rad_s が差3.7e-6で、許容は約2.2e-6。同レーンの速度差は step 30〜49 で 1.4e-9 から 3.7e-6 に増え、step 39・47・49 で段階的に跳ねた。離散事象は一致した。DLS指令（λ=0.045）と÷hによる感度が原因と推定され、同期しても50ステップ以内に観測の許容を超えるレーンがある。1024環境では不合格がほぼ確実と見込む（未実行）。
- ユーザー決定（2026-12-17）：合否判定を「毎ステップ同期の一歩照合」に変える。各ステップは、最適化側を参照（EAGER）の同ステップの状態から1ステップ進めて比べる。FULL_GRAPHは捕捉済みの1tickグラフを毎ステップ同期して再生する。基準は、PPO入出力の2e-6/1e-6と離散事象の完全一致。自由走行の50ステップ軌道比較は記録だけにした（rows[].trajectory、失敗時は <backend>_trajectory_*.json・pt）。v3.4 build.py に実装し、CPU試験は通過した。
- CUDA 64環境×50ステップ×3 rollout：COMPILE・COMPILE_GRAPH・FULL_GRAPH とも一歩照合を通過した。連続状態の差も、旧状態許容誤差（1e-8、加速度1e-7）を超えなかった。自由走行軌道は、COMPILEが3 rollout一致し、COMPILE_GRAPH・FULL_GRAPHは rollout 1 のレーン34で観測差が許容を超えた（記録のみ）。256・1024環境は未実行で、Notebookの段階照合でユーザーが実行する。
- ユーザー実行（forward_v3_4_validation/20261217_212401_370544）：COMPILE・COMPILE_GRAPH の64環境は通過した。FULL_GRAPH 64環境の自由走行collectの捕捉中に、torch.compile の再コンパイル上限（8）に達して停止した。原因は、同じカーネル内で検証ごとに新しい環境を作るため。validate_statistics の冒頭で torch._dynamo.reset() を呼ぶ修正を v3.4 build.py に入れた。CPU試験は通過し、CUDA確認は次回のNotebook実行で行う。

### A-I・B-Iの報酬重みOptuna探索（2026-12-17）

- ユーザー指示で reproduction_A_jung_inequality_gpu.ipynb と reproduction_B_fastgrasp_inequality_gpu.ipynb を直接更新した。旧版はgit履歴（4b749933）に残る。報酬係数を名前付き表 REWARD_WEIGHT_DEFAULTS（A 14項目、B 11項目）へ置換し、末尾にOptunaセルを追加した。既定は RUN_OPTUNA=False。
- 既定重みでの報酬は改修前とビット一致した。条件はCPU、8環境×150ステップ、乱択行動、半数レーンの段階・把持状態を強制。Aの段階3（配置支持）は未到達のため support_bonus 項は照合範囲外。
- 試行は同じseed・プリセット・遷移予算・評価seed（31000+i）で重みだけを変える。目的関数は決定論評価の段階的スコア：成功率+0.1×正常把持率+0.01×接近率（最小距離<0.10 m）+0.01×近さ（1−最小距離/1 m）。各試行は危険終了率も記録する。報酬の総和はスケールが試行ごとに変わるため使わない。250k遷移ごとの途中評価にMedianPrunerを掛ける。初回試行は既定重み。SQLiteで再開可能。Checkpointは報酬重みを保存し、不一致の再開を拒否する。
- 検証はCPUのスモークのみ。CUDAチェックを外し、4環境×16、128遷移、評価2話でA・B各3試行と再開を通過した。予算が小さいため全試行0点で、探索の有効性は未検証。CUDA実行は未実施。
- 限界：各試行は1 seed。重みを最適化した方策は論文再現条件から外れる。A-I・B-Iの継続学習を行わない決定（decisions/current.md）との関係と、GPU予算の承認は未確定。
- 目的関数を段階化した根拠：既存run A_I_STANDARD_20261216_133607_479186（3,002,368遷移、約210 TPS）では、学習中の把持0件、決定論評価12回×20話も成功・把持とも0件。成功率と把持率だけの目的関数では全試行0点になる。同runの評価に新しいスコアを当てると0.0052〜0.0114で、同じ重みでも評価時点の差が約2倍あった。1 seed・20話の評価雑音は大きい。
- 2026-12-17 GPU承認（ユーザー明示）：A-Iのみ。条件はSTANDARD（64×64）、seed 42、探索重み approach_near・detection・grasp_bonus・unsafe_penalty（既定値の1/10〜10倍、対数）、12試行×50万遷移＝合計600万遷移（約9時間の見積り）。study名 A_I_reward_weights_v1。Aの設定セルをOptuna専用（本学習・評価・出力オフ）に変更済み。旧設定はgit履歴にある。B-Iは未承認。実行は未開始。
- 2026-12-17、ユーザー指示でA-I・B-IをCUDA Graph化した（implementation/performance.md）。承認済みのA-I Optuna探索は reproduction_A_jung_inequality_fast_gpu.ipynb で同じ条件のまま実行できる（学習・評価はeagerとビット一致）。見積りは1試行あたり学習約6.6分＋評価3回約6.6分、12試行で約2.6時間。A-Iの探索はユーザーがJupyterで実行中（2026-12-17）。
- 2026-12-17 結果（A-I 16:15〜20:02、B-I 16:35〜19:58、各12試行×50万遷移、seed 42、決定論評価20話、src/reserch_test/paper_reproduction_ab_runs/optuna/<study>/summary.json・trials.csv）：A・Bとも全試行で成功0・把持0。スコアは接近率と近さだけで決まった。
  - A-I：完了7、枝刈り4、失敗1。試行0（既定重み）は開始2分で中断されてFAILになった。再開時に enqueue_trial(skip_if_exists=True) がFAIL試行も既存とみなしたため、既定重みは未評価のまま。最良は試行4（approach_near 2.31、detection 0.053、grasp_bonus 2.31、unsafe_penalty 2.33）で、スコア0.0128、接近0.55、危険終了0.40。上位（試行4・6・7・1）は接近0.30〜0.55で、detection低めの傾向がある。同条件の既定重み基準がないため、改善とは断定できない。旧既定run（3M）の最初の評価（753,664遷移）は接近0.00、1.5M遷移で0.15。
  - B-I：完了8、枝刈り4。試行0（既定重み）はスコア0.0048で、旧既定run B_I_STANDARD_20261215_220013_087132 の evaluation_500736 と指標・結果内訳が一致した（GRAPH実行と旧eager学習の再現性の傍証）。最良は試行2（radius 0.041、base_speed 0.041、pregrasp_penalty 0.131、approach_velocity 0.54）で、スコア0.0125、接近0.40（既定0.00）、最小距離中央値0.122 m（既定0.446 m）。radius≥0.11かつ base_speed≥0.5、または radius 0.93 の試行は近さ0.09〜0.25に悪化した。radius・base_speed が接近と競合するという仮説と整合する（n=12、1 seed）。
  - 0.10 m以内に入った話の大半は時間切れまで約0.06〜0.10 mで停滞した（B試行2で8話中7、A試行4で11話中10）。グリッパ開度は0.0〜0.077 mで、最大0.09 mより閉じていた。把持へ移らない原因は未確認。
  - TPEのseedと探索次元数がA・Bで同じため、提案点の正規化座標はA・Bで同一系列になる（例：試行2）。
  - 修正：既定重みの enqueue は COMPLETE・PRUNED・RUNNING・WAITING の試行だけを既存とみなすようにした。CPUで、中断後の再投入と二重投入の防止を確認。A・Bの元Notebookと _fast Notebookの4つで、Optunaセルだけを置換した（出力は保持）。A-Iの既定重み試行は未実行。OPTUNA_TRIALS=13 で再開すると1試行だけ追加される。GPU承認は未取得。
- B-Iの既存run B_I_STANDARD_20261215_220013_087132（3,001,344遷移）では、学習中の把持0件、決定論評価14回×20話も成功・把持とも0件で、ほぼ全話が時間切れ。最小距離は250k遷移で0.148 m、その後は0.19〜0.44 mで、0.10 m以内に入った話は0件。目的関数のうち信号が出るのは近さ項だけになる。報酬面の仮説として、pregrasp_penalty はガイドから0.10 m以内でのみ負の値を与えるため接近を妨げる不連続になり、radius・base_speed は接近しなくても得られる。仮説は未検証。
- 2026-12-17 GPU承認（ユーザー明示）：B-I。STANDARD（48×64）、seed 42。探索重みは radius・base_speed・pregrasp_penalty・approach_velocity（既定値の1/10〜10倍、対数）。12試行×50万遷移＝合計600万遷移（約2時間の見積り）。study名 B_I_reward_weights_v1。reproduction_B_fastgrasp_inequality_fast_gpu.ipynb をOptuna専用設定で再生成した（build.py B）。A-Iの終了後にユーザーが手動で開始する。実行は未開始。

