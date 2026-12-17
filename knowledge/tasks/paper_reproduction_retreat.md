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

### v3.4 アーム制動長の整数境界（2026-12-17）

- v3.3のCUDA照合（forward_v3_3_validation/20261217_142700_527314）で、COMPILEのrollout 0がadvantage step 0、レーン43・53・60で不一致となった。保存PTの解析（CPU）では、レーン43のstep 4〜5にULP差（7e-17）がある。step 6で制動長が分岐した。EAGERは joint1 rate −1.080000000000001 から ratio 27.000000000000025、ceilで28になった。COMPILEは −1.0799999999999994 から 26.999999999999986、ceilで27になった。速度比 1−1/28 と 1−1/27 が保存値と一致する。
- 原因の仮説：ratio=2|rate|/(accel·h)は最大加速度で加速した時点で実数として整数になる。CPU EAGERの64環境×50ステップでは、採用判断のうち整数ちょうど160件、上側の丸め誤差611件（最大+2.9e-13）、下側563件。ceilの不連続が最頻値の上にある。CPUのInductor C++では再現しなかった（max|Δq| 1.6e-10、分岐差0）。CUDAでの再現と解消は未確認。
- 修正：length=ceil(ratio−1e-8)。前任のguard案（外側に加算）は整数ちょうどの全件を+1 tickにし、EAGERの挙動も大きく変えるため置換した。制動減速度は accel/2·(1+1e-8) 以下で、上限accelは緩めない。尾部の検証は従来どおり。CPU試験では境界の上下35例と保存値2件（共に27）、制動の数値積分（最大減速度2.00000001 ≤ 4）を確認した。採用ratioと新境界の距離は最小9.999e-9。整数ちょうどと下側の丸めは旧版と同じ長さで、上側の丸め（n+1→n）だけが変わる。旧版の学習結果とは制動長が一部異なる。
- Notebook：src/reserch_test/reproduction_C_inequality_retreat_auto_forward_fast_v3_4_gpu.ipynb（生成元 paper_reproduction_forward_fast_v3_4/build.py）。順序は保存PTのstep 0〜6再生（legacy・fixed × EAGER・COMPILE）、境界試験、GAE、FULL_GRAPH検証、短縮統計、64→256→1024環境 × 50ステップ × 3 rollout × COMPILE・COMPILE_GRAPH・FULL_GRAPH。結果は forward_v3_4_validation/。CPU試験 test_cpu.py は通過した。CUDA実行は未実施。A-I・B-IのOptunaでGPU使用中のため。
- 未確認：drive.substep の ceil(speed·duration/0.01) も同種の格子上の不連続を持つ可能性がある（今回の不一致には未関与）。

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

