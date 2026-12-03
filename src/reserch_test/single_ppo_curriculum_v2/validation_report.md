# v2 validation report

検証日: 2026-11-28。CPUのみ。最終回帰テスト58件: **57合格、CUDA実機1件未実行、失敗/エラー0**（112.704秒）。Notebookに埋め込んだ重点テストも分離環境で20件: **19合格、CUDA実機1件未実行**。詳細は `test_results.json` に保存しました。長時間PPO学習・Optuna探索・安定性比較は未実行です。短いテスト結果から成功率改善を主張しません。

## 1. 保存・展開と保護

最初に対象Notebookを `baseline/planar_grasp_colab_single_ppo_curriculum.ipynb` へバイト単位で保存し、ARCHIVEを `baseline/archive.json` に保存しました。全ランタイム44モジュールを `src/single_pickplace/` に展開しています。修正前は64環境・実PPO128遷移のsmoke兼ベンチマークを実行し、元コードを固定したまま前後計測へ使用しました。元の成功済み把持/搬送Notebookと成功モデルのSHA256は一致しています。`protected_inputs_verified.json` を参照してください。

対象v1 Notebookは作業中に既存実行出力（cell index 16）だけが更新されました。v2のツールは元Notebookへの書込先を持たず、ソース・その他のセル情報は開始時コピーと一致しています。この出力変更を巻き戻して上書きせず、開始時コピーと現在との差分フィールドを記録しました。全バイト不変とは報告しません。既存実験ディレクトリに書き込む処理は実行していません。

## 2. 指摘ごとの調査と対応

|指摘|実際の実装と発生条件|v2の対応箇所|
|---|---|---|
|3.1 終了/報酬|実在。MixedTaskEnvが親step前の保持フラグでlostを判定し、親の終了・reset後にreturned reward/infoだけを修正。親のreturns Tensorとは不一致になり得る。lossのPBRS再補正も重複し得た。|`rl/multi_gpu.py` の `_check_termination`, `_compute_rewards`, `_build_infos`, `_reset_finished`。`env.py` の `_augment_rewards`, `_augment_info`。同じサブステップで失敗を判定し、罰則・PBRS・残余費用を確定してから累積・terminal observation・reset。|
|3.2 時間|時刻は既に保存元を保持していた。0にしていたという実装ではない。ただし検査はtime>=deadline程度で、搬送/配置に必要な時間の下界を検証していなかった。|`state.transport_time_bound`, `validate_remaining_time`, `relocate`。時計を変えず、速度/加速の上界から求めた楽観的移動時間、台車の制動時間、配置静止時間の必要条件を検査。|
|3.3 seed|Aの基本姿勢は親のseed指定で再現できたが、A/B/C選択、B/Cのテンプレート/距離/移動は共通mix_rngに依存。seed順・index・他のresetで変化した。|`MixedTaskEnv._reset_indices`。各episode seedの専用default_rngを全選択/再試行へ渡す。評価は不変の別バンク、初期姿勢/速度/関節/物体/目的地/時間/距離/template/hashを記録。|
|3.4 状態所有|GPUが台車/物体を進め、CPU refはarm/finger内部状態のみを更新していた。capture時のCPU同期は限定的で、picked_up/保持関連フィールド等のずれが生じ得た。|`sync_from_reference`, `sync_to_reference`、GPU側の車輪位相積分。capture時の同期を集約。CPU refの幾何cacheは必要時に同期する設計と明記。|
|4.1 評価64固定|実在。20seedでも64環境へseedを複製し、終了したlaneも自動resetしていた。|`training.evaluate_component`。必要数だけ生成、最大64のバッチ、auto_reset=False。終了済みlaneはarm/drive/時間/報酬/stepを進めず再resetしない。|
|4.2 データ割合|完了episodeの統計はあったが、rollout遷移数の割合は未記録。|`MixedTaskEnv.accounting`, `UpdateDiagnostics` callback。reset前のkindで遷移を分類し、rollout/Phaseごとに開始/終了、遷移数と割合、平均長/報酬、成功率、理由、生成失敗/fallbackを保存。|
|4.3 バンク|実在。容量到達後は全体をランダム置換し、元の正常保持も消え得た。|`bank.StateBank`。固定・一様Reservoir履歴・FIFO最近を分離。総容量128、容量/選択確率を設定可能。入出力deep copy。評価は固定データの独立コピー。|
|4.4 生成失敗|relocate内部では候補再試行していたが、上限時のValueErrorで学習全体が停止。別templateへの外側の再試行/fallbackがなかった。|`ResetGenerationError` を定義。既知の候補不適合だけを再試行し、別template、上限後は学習のみAへ。要求/採用kindを記録。生成失敗/fallbackの窓別率で警告し、異常継続時はcheckpoint保存停止。評価にfallbackなし。RuntimeError/AssertionErrorなどを一律に握り潰さない。|
|4.5 移行|通常の20件評価のみで移行していた。|`training.train`。閾値は維持し、達成時だけ別固定100seedで確認。成功数・試行数・Wilson区間・理由・累積stepを記録。上限到達と条件達成を区別。既存の明示的stepsモードは比較/smoke用に維持。|
|4.6 検証|混合確率・基本budget・一部距離は既に検証済み。一方thresholdのNaN/範囲、空候補、距離0、bank容量、更新間隔、buffer/batch関係等は不足。budgetは暗黙floor。|`Phase.__post_init__`, `validation.py`, `StateBank`。学習前に拒否。要求min/max、実効min/max、rollout単位と丸め方式をprotocolに保存し表示。Noneは「元把持位置」の明示的候補として維持。|
|5.1 環境再利用|実在。relocate候補ごとにPlanarGraspEnvを生成/close。|validator引数で再利用。MixedTaskEnvは既存referenceを使う。restoreはreset後にdrive/arm/plan/gripper/RNG/時間/統計を復元。異なる候補を挟む復元テスト追加。|
|5.2 同期/転送|arm/finger処理にCPU依存があるhybrid実装。修正前CPU計測ではcpu_arm_sがstep_wall_sの約92%。CPU計測からCUDA同期がボトルネックとは判定できない。|既存のpacked arm転送を維持、終了infoのper-scalar item転送をバッチ化、保持infoも同じpacked転送から取得。不要な評価reset/生成Env構築を除去。GPUの追加移行は行わず、Colab CUDA Profilerセルを用意。|
|5.3 責務|step_waitに全処理が集中。|`_decode_actions`, `_update_drive`, `_update_arm`, `_audit_grasp`, `_update_grasp_state`, `_update_placement`, `_check_termination`, `_compute_rewards`, `_build_infos`, `_reset_finished`へ分割。元の認証/監査ブロックを保持。|
|5.4 開発/配布|開発用追加モジュールは既にあったが、基盤環境は元Notebookからパッチ生成していた。|全ソースを展開し、専用builderでv2のみを生成。元の開発ディレクトリや実験ファイルは実行時不要。内容変更時にmoduleをevictして既知の旧CONFIG/モデル/バンク変数を無効化。同一内容は再利用。|

## 3. 終了・報酬の定義

終了優先順位: body_collision > finger_penetration > holding_failure > stopped_grasp > out_of_bounds > success > pickup_complete > timeout。

共通処理は action取得/変換 → arm/drive更新 → 厳密指監査/保持更新 → object速度/搬送/配置更新 → 終了判定 → 報酬/終端PBRS/失敗残余費用 → returns/統計 → terminal observation/info → 学習laneのreset → 返却です。

holding_failureの基本罰則はreason==7の共通failure成分に1回だけ入り、transport PBRSは他のterminalと同じく終端potential=0で1回閉じます。子クラスのreset後補正はありません。failure_tailには割引残余flow費用とtimeout以上の罰則床との差額を含めます。reward_componentsの和、返却float32 reward、episode returnを数値許容誤差内で一致させます。

timeoutは観測された有限時間課題の終了なのでterminated=True、truncated=False、TimeLimit.truncated=Falseです。「timeoutは常にtruncatedに変える」という機械的な修正はしていません。外部の動画録画上限はrecording_limitとして別管理し、成功率に混ぜません。

## 4. B/C時間下界の保証範囲

保存時の物理時刻を保持します。さらに旧実装ではPhase1のepisode期限15秒に対し残り時間観測は45秒基準の満了時刻を使っていました。v2は `(episode_limit-time)/config.duration` に修正し、実際の残り時間を全Phase共通の秒スケールで正規化します。97次元は維持しますが、旧Phase1モデルと観測値の意味が異なるため、旧モデルの同条件再現とは主張しません。関節数は実際のFK chainから数え、物体位置の速度/加速上界に全関節・台車旋回・tool/attachment/axle半径を含めます。必要な並進距離は物体yawを自由にした支持領域への楽観的下界です。現在yawのgapをそのまま並進の必要量とみなして誤って拒否しないようにしています。

台車/アーム/旋回は並行可能なので、各時間を単純加算しません。移動と台車制動の下界の最大値に、安定した配置保持時間を加えます。必須旋回の普遍的下界は0と明示します。初期速度/姿勢、速度/加減速制約は計算に入りますが、障害物回避・操舵・関節到達可能性・安全な全搬送経路の存在を保証するものではありません。下界を満たすことを「搬送可能」とは呼びません。

## 5. テスト

最終件数は `test_results.json`、詳細実行ログは `test_run.log`。追加の重点テストと旧機能の回帰を同じsuiteで実行します。

|ID|検証内容/結果の範囲|
|---|---|
|T01|更新hook内で保持を喪失させ、同じarm_dt内にholding_failure。保持済み開始でも確認。|
|T02|衝突、指貫通、保持喪失、成功、timeoutのreasonと優先順位を検証。|
|T03/T04|running/timeout/lossの成分総和・返却値・step累積・episode.rを比較。|
|T05|heading PBRSのdiscounted telescoping、gamma別終端補正、保持喪失時のtransport potentialが1回だけ閉じること。|
|T06|terminal_observationとreset後obsを区別。評価終了laneの時間/姿勢/行動履歴/step/returnsが凍結。|
|T07|CPU scalarとCPU Tensorの共通drive/arm/time遷移を同じ初期seed・行動で比較。CUDA版はハードウェア不在で未実行。|
|T08|別templateを挟んでrestoreしsnapshot一致、その後2制御stepの遷移一致。|
|T09|.3/.7/1.5m/元位置、厳密指・関節速度/加速度・sweep衝突・残り時間必要条件。時間不足は拒否。|
|T10|A/B/Cのseed順、lane数/index、他laneのresetを変えて初期メタデータ/hash一致。|
|T11|20/64 laneで同じ固定行動・seedの初期状態/観測/reward/reason一致。モデルによる小バッチ評価もseed順序不変。|
|T12/T13|2Phaseの実PPO更新でモデル1回初期化・Optimizer置換0・最適化step継続・全params学習可能。確認評価達成経路でも保持。|
|T14/T15|期待された候補拒否時は再試行→学習A fallback。評価は例外終了。実装バグRuntimeErrorは伝播。異常時checkpoint保存も検証。|
|T16|NaN/負確率/空候補/距離0/threshold NaN/不正budget/bank/rollout/update/seedなどを拒否。|
|T17|容量、固定保持、Reservoir/FIFO、選択結果の参照独立性。|
|T18|rolloutのA/B/C遷移和=128、2Phase累計256。Phase集計も出力。|
|T19|新しいcwdから開発パスを除去しNotebookセル実行、外部ローカルmoduleなしで256遷移。loader再実行時のreuse/evictionも確認。pip bootstrapは検証venvの依存が既に揃うためskip。|
|T20|最良checkpoint/seed分離/weight不変、PPO更新安定性比較の配線、Optunaのprotocol/resume/確認/128遷移baseline試行、動画replay/MP4 decode、アームC2/区間認証の旧コードとのAST比較を回帰実行。|

許容誤差: 台車float64位置/角度は1e-9 m/rad、関節は1e-8 rad、速度/時計は1e-12程度。JSON復元の腕・plan整合性は既存1e-7を維持。float32観測/報酬のbatch比較は絶対2e-6、episode報酬はfloat32 ULP/加算誤差を考慮して1e-5程度。テスト失敗を隠すために元の安全判定のtoleranceを広げていません。reason・hash・flag・件数は厳密比較です。

## 6. ベンチマーク

CPU、PyTorch threads=1、seed81、学習環境64、rollout_steps=2、128遷移、test用duration=.2秒/n_epochs=1/batch64。元/新ランタイムをNotebookの埋め込みソースだけから別名前空間で読んだ共通benchmarkを実行しました。数値は `bundled_benchmark_validation.json`、その他計測も `benchmark_results.json` に保存しています。

|測定|修正前|修正後|
|---|---:|---:|
|実PPO rollout収集時間|9.242秒|8.663秒|
|収集transitions/sec|13.85|14.78|
|PPO更新時間|0.00986秒|0.00700秒|
|独立評価2seed|1.963秒（64 lane）|0.119秒（2 lane）|
|B/C生成3候補合計|0.1030秒|0.0965秒|

別プロセスで対称にtracemallocを有効にした計測ではPython peak allocation 96,122,782→87,156,739 bytes、process peak RSS 941,264→917,780 KiBでした。Profiler自体の高waterメモリや同プロセス累積RSSとは分けて記録します。CUDAメモリ/CPU-GPU同期時間は未測定（null）です。

CPU profilerには転送/変換演算の件数とhost時間を記録し、Chrome traceを `cpu_profile/trace.json.gz` に保存しました。CPUでは実CUDAコピー/同期時間を測れません。ColabのRUN_BENCHMARKは修正前後の実rollout/更新/評価/B/C生成を測り、CUDA利用時は同期を入れたwall時間、GPU peak memory、およびProfilerの同期/転送eventを記録します。

Aの同じ20seed・同じ2制御stepの前後比較は、初期観測/終端観測の最大差0、reward累計最大差4.77e-7、reason完全一致でした。B/Cの同じtemplate/移動seed3件は台車位置・物体位置・時刻が一致しました。一方、旧B/C評価は共通RNGに依存していたため、旧ログの「evaluation_seedだけ」から同じ初期状態を保証することはできません。v2はその対応を修正しています。

これらは短い1回の計測です。tracemalloc/Profilerのオーバーヘッド、共有ホストの揺れがあり、学習reset RNGも是正したためreset後の全軌跡まで同一ではありません。学習全体の速度向上や統計的な改善、成功率向上は主張しません。評価の短縮は主に不要なlane数/自動resetの除去です。

## 7. 維持した機能と未実行項目

単一方策、全params、Optimizer継続、A/B/C確率、97/5、学習64、報酬/PPO既定値、C2/認証/指auditを維持。最良/最新/Phase最終checkpoint、PPO安定性比較、Optuna、独立評価、動画は回帰テストと配線確認を実施しました。固定するのは状態データだけで方策の重みではありません。

seed集合は複数学習seed・最終評価・確認評価・Optuna/安定性比較の組合せも学習前に検査します。最良モデル評価でも保存モデルの学習seedとの重複を拒否します。Optuna予算が各Phaseのrollout単位で割り切れない場合は暗黙に切り捨てず拒否します。短時間学習の成果物にはtest_onlyマーカーを付け、自動の本学習モデル選択から除外します。

未実行: CUDAハードウェア上の数値比較/区間認証kernel/速度・メモリ・同期計測、Colabクラウドそのものの新規環境でのpip install、長時間学習/探索/安定性比較、複数学習seedの実成功率評価、障害物を含めた全B/C状態の到達可能性証明。これらを成功扱いにしていません。参照の正常把持ログには元のquintic係数がないため、参照状態は記録q/v/aから新たに認証した制動軌道を使う従来方式です。

未解決の性能上の制約: C2計画候補の構築と厳密指auditはCPUに残ります。全てGPU化したとの主張はしません。GPU実測なしで追加のGPU化や精度低下による高速化は行っていません。

## 8. Colab手順

`README.md` の「Colabでの個別実行」に7用途と追加のベンチマークを一覧化しました。新Notebook単体を開き、依存関係・設定・内蔵ソース/CONFIG・バンクを順に実行してから対象セルを実行してください。すべての長時間実行フラグは既定Falseです。正常評価を再現する場合はseedだけでなく評価用固定バンクと実行ソースも揃えてください。

## 9. GPU実験向けログ追加と実行済み結果の確認

報酬/PPO/network/Phase/終了/安全判定は変更せず、experiment_logs.pyと既存の診断フックに記録だけを追加しました。`logging_invariants.json` は既存設定・PPO constructor/network・Phase class・reward/termination・C2/区間認証/指auditの不変性を確認したものです。

追加した記録: runtime.json、settings.json、テスト個別結果JSON、CPU/GPU最大誤差JSON、初期状態CSVと試行段階/失敗理由イベント、Phase移行時の重み/Adam状態hash、メモリsnapshot、deviceコピー活動時間、部分benchmark結果。既存のPPO診断値とrollout混合集計は再利用します。セル終了/例外時に結果ZIPを更新し、末尾の回収セルから取得できます。JSONL逐次flushと故意の例外による部分ログ回収もテストしました。ランタイム削除・ストレージ消失を保証するものではありません。

実行済み `single_ppo_curriculum_v2_20261128_192115_ea7c6002` はログ拡張前のGPU実行です。traceからRTX A5000、CUDA driver/runtime raw version 13020を確認しました。短時間学習は256遷移、モデル初期化1回、Optimizer置換0回、A=256/B=0/C=0です。2つのsteps-based smoke Phase完了を、カリキュラムの成功条件達成とは扱いません。

GPU benchmarkのafterはrollout 1.424秒・89.86 transitions/sec、PPO更新0.01162秒、2seed評価0.256秒です。beforeの20.673秒との差は初回準備/キャッシュ条件が統一されていないため、14.5倍の定常改善とは評価しません。4制御stepのhost同期待ち22.44ms、host memcpy API時間13.86ms、deviceのHtoD+DtoH活動時間合計0.34022msを読み出せました。活動時間は重なり得るためcritical pathとは異なります。

今回の設定ではRUN_V2_TESTSを実行しておらず、CUDA個別テスト結果・CPU/GPU誤差・B/Cの学習分布/残り時間統計は未取得です。PyTorch/SB3版もこの実行の成果物には記録されていません。未取得値を推定値で埋めません。元データは変更せず、execution_assessment.jsonとreview ZIPを追加しました。今後はREADME末尾のログ取得手順に従って新ログを取得できます。

## 10. CUDA・A/B/C混合学習 統合テストの追加

先行するユーザーGPU実行（194003_123f0630）を確認し、既存RUN_V2_TESTSの20件がすべてpassed、CUDA比較の記録誤差が0であることを確認しました。この記録は追加前の短い比較ケースであり、新しい非ゼロ動作/正負の証拠例、100seed/kind、8rolloutを実行済みとは扱いません。`previous_cuda_validation_20261128.json` に元データの場所と範囲を保存しています。

追加ファイルはmixed_integration.py、cuda_validation.py、test_mixed_integration.pyです。通常train()のPPO生成・更新・保存・継続性検証と既存UpdateDiagnosticsを再利用し、テスト専用environment/diagnostics factoryとintegration_smoke modeを追加しました。既定modeは変更せず、通常の評価/確認評価・移行閾値を保持します。`mixed_integration_invariants.json` にPPO/network、Phase、物理更新、報酬、終了、安全判定の不変性を記録しています。

公開CUDA経路は通常CONFIGをそのまま使用し、64環境・rollout_steps=64・seed42・各2rollout×4Phase＝32768遷移です。Phaseのコピーだけ名前・予算・steps進行を設定します。モデル/Optimizerは新規1回で以後ロードしません。各更新でネットワーク全体の学習可能性、有限値、報酬成分/episode return、buffer整合、各kindの実遷移数とPhase境界hashを検証します。実初期状態選択数・失敗/代替・taskイベント・reward統計・PPO診断・bank容量/更新・収集/更新/生成時間/メモリを記録します。

固定初期状態検証は通常のCONFIG・元Phaseの距離/時間設定、固定評価バンクで各kind100seedです。評価のA fallbackは禁止。既存のイベントをcaptureして試行・理由・template分布を保存します。B/Cは保持幾何・C2状態・軌道全区間認証・時間必要条件を検証し、CPU referenceとTensorの初期観測も比較します。AはOPEN/未保持を確認します。Aのアプローチ時間下界は楽観的0と明示し、到達可能性証明とは扱いません。生成成功率が低くても制約を自動で緩めません。

既存CUDAテストだけを拡張し、非ゼロのdrive/arm入力で各物理量・観測・報酬・終了/接触の一致を確認します。安全/不正quintic、検出/非検出、body collision有/無を既存の両実装へ入力します。状態float64の1e-9（関節1e-8、時計1e-12）、観測/報酬float32の2e-6という既存精度に沿った許容値をJSONに記録し、離散判定は厳密一致です。検証を通すための安全閾値緩和はありません。

### ローカル実行結果と範囲

- 回帰suite70件: 69合格、CUDA実機1件skip、失敗/エラー0（177.425秒）。
- 新規CPUテスト7件: 合格。各kind2seed、通常物理45秒のままepoch=1/rollout_steps=2/640遷移へ縮小した4Phase fixtureでA/B/C実使用、同一Phase連続更新、モデル1回/Optimizer置換0、有限値、報酬・遷移整合、保存を確認。公開CUDA経路にはこの短縮を適用しない。
- 追加のskip判定テスト1件: 合格。CUDA個別検証skip時はvalidation_bundle_passed=False。
- CUDA証拠例のCPU配線検査: 安全/不正認証、正負sensor/body collisionが期待どおり。
- 生成拒否時に評価fallbackしないこと、学習側例外時にpartial reportを残すことを確認。
- 開発パスを除去したNotebook単体起動と既存256遷移smokeを確認。すべてのフラグは配布時False。

未実行: 新しいCUDA証拠例、各100seedの本番生成検証、通常CONFIGの32768遷移、CUDA上の混合学習性能。ローカルCPUテストをCUDA合格とは扱わない。これらはユーザーがColab GPUで実行する。

### 実行手順

READMEの「CUDA検証とA/B/C混合学習」に従い、RUN_V2_TESTS=True、RUN_MIXED_CURRICULUM_SMOKE=True、他の実験フラグFalseとして、新Notebookを依存→設定→ソース/CONFIG→バンク→機能テスト→統合テスト→回収の順に実行します。元の実行済みNotebookはbefore_mixed_smoke.ipynbへ保存しています。

cuda_test_results.json、initial_state_validation.json、initial_state_samples.jsonl、mixed_curriculum_smoke_report.json、rollout_mixture.jsonl、ppo_updates.jsonl、performance.jsonはZIPへまとめます。mixed reportのpassed/integration_passedは統合単独の判定、validation_bundle_passedはCUDA個別passedも要求します。skip/not_runを全体合格にしません。成功率の高さは統合の合格条件ではありません。


## 2026-11-28 PPO更新安定性比較・実行準備

調査の結果、既存run_update_stabilityには指定3条件、seed分離、新規モデル学習、PPO基本ログとbest評価がありました。一方、比較のrollout_stepsが呼出元の既存値に依存し、実epoch/KL停止/Adam更新数、同期済み更新時間、指定8図、検証付き完了case再利用が不足していました。旧auto設定読込はv1実験の報酬設定を拾う可能性があるため、比較の既定を現在のv2 CONFIGに固定しました。

変更箇所はtraining.py（統計と評価時間のみ）、update_stability.py（既存APIを維持した実行委譲/集計）、experiment_logs.py（既存ZIPへ外部study追加）、新規stability_diagnostics.py/stability_study.py/stability_analysis.py、Notebook生成器、tests/test_stability.pyです。比較のrollout_stepsは64へ明示し397312遷移=97rolloutと確認しました。環境、安全検証、軌道認証、報酬、カリキュラム定義のソースはバックアップと同一です。make_modelのASTも同一で、指定比較以外のPPO/network設定は変更していません。

SB3 PPO.trainを置換実装せず、buffer iteratorとOptimizer post-step hookで実epoch/部分epoch/更新数を観測します。正常なKL停止は未実行minibatchが1つ存在する制御経路で検証し、未対応の挙動は証拠を保存して例外にします。CPU128遷移の小規模実行で通常10epoch/20stepとKL早期停止を検証しました。観測hookあり/なしの最終重みhashも一致しました。

完了manifestとprotocol hashを照合して完了caseをスキップします。学習完了が検証できるcaseだけ、保存v2モデルを評価に使用します。未完了学習の完全な環境/rollout/RNG復元は保証しないため、そのcaseを保存して新規学習へ戻します。v1モデルは使用しません。模擬runnerによる完了スキップ、途中case保存、評価のみ再開、改変checkpoint拒否、bank再生成hash、共通seed/budget維持、8 PNG/8 SVG・生CSV生成をテストしています。

分離した一時ディレクトリでNotebook展開/実行、ローカルモジュールなしのCPU256遷移を確認しました。モデル初期化1回、Optimizer置換0回、全パラメータ学習可能、全14実験フラグ既定False、古いmoduleの排除も確認済みです。依存packageはローカルの互換版を使用しました。

CUDA上の6実験・397312遷移の比較は実行していません。成功率・所要時間・GPUメモリはColab実験後に分析します。2 seedを統計的に十分な再現性とは扱わず、KL/clipの小ささだけで勝者を自動決定しません。READMEの手順でRUN_PPO_STABILITYのみTrueにし、終了後に結果ZIPを取得してください。中断時もJSONLを取得でき、強制runtime破棄前にはDrive等への保存が必要です。

回帰結果: 79件中78件合格、CUDA実機がないため1件skip、失敗0件（219.420秒）。skipは合格扱いしていません。validation/stability_preparation/に回帰・単体Notebook検証の生ログ、stability_preparation_validation.jsonに機械可読の結果を保存しました。短時間fixtureの期限/mini-batch縮小による警告は意図した境界テストであり、本比較の設定には適用しません。
