# 単一PPOカリキュラム v2

配布物は隣の `planar_grasp_colab_single_ppo_curriculum_v2.ipynb` です。Colabではその1ファイルだけで動きます。このディレクトリは開発・テスト・再ビルド用です。元Notebook・成功済みモデル・既存実験ディレクトリには書き込みません。

## 保持する仕様

1学習seedにつきActor-Critic/PPO/Adamを新規に1回生成し、Phase移行後も同じオブジェクトと最適化状態を使います。全パラメータは学習可能です。既存方策の転移・凍結・タスク別方策はありません。観測97、行動5、学習64並列、A/B/C混合確率、報酬係数、通常PPOのハイパーパラメータ、minimum_grasp_speed=0.2 m/sを維持します。既存のアームC2軌道・全区間認証・厳密な指監査を保持します。

物体の保持は従来の剛体拘束・記号モデルです。慣性力による滑りや脱落、把持力の妥当性は評価できません。holding_failureは保持状態の不整合/喪失の検出であり、滑りの動力学シミュレーションではありません。

## 構成

- `src/single_pickplace/`: 展開済みの全ランタイム。認証・幾何コードも含みます。
- `tests/`: T01～T20の重点テストと既存機能の回帰テスト。
- `configs/`: 数値設定・正常把持の参照サンプル。学習済み重みは含みません。
- `tools/build_notebook.py`: ランタイム・数値アセット・移植可能な重点テストを埋め込みます。
- `baseline/`: 元Notebook、元埋め込みソース、修正前計測。変更前の証拠です。
- `benchmark_results.json`, `cpu_profile/`: 計測結果と圧縮Profiler trace。

## Colabでの個別実行

新Notebookを開き、依存関係→設定→内蔵ソース/CONFIG→バンク生成の順に実行してください。対象フラグ以外はFalseにします。すべて既定Falseです。

|用途|設定と実行セル|
|---|---|
|smoke test|`RUN_FUNCTIONAL_SMOKE=True` で7節。重点テスト全体は `RUN_V2_TESTS=True` で末尾のv2テストセル。CUDAが使える場合はCUDA比較も実行します。|
|短時間学習確認|`RUN_SHORT_TRAINING=True`、末尾セル。64台・256遷移・0.2秒のテスト環境で2Phase継続を確認します。テスト用にepoch=1、batch=64に限定し、本学習設定は変更しません。|
|通常のカリキュラム学習|`RUN_TRAINING=True`、6節。元の4Phase・通常PPO設定で実行します。|
|PPO更新安定性比較|`RUN_PPO_STABILITY=True`、6.5節。既定2seed×3条件の長時間実験なので他の学習フラグはFalse。これは既存の明示的比較機能であり通常PPOの既定値は変えません。|
|Optuna報酬探索|`RUN_OPTUNA=True`、4.5節。候補確認は別実行で `RUN_OPTUNA_CONFIRMATION=True`。旧studyはソース不一致として再利用を拒否します。|
|保存済みモデルの独立評価|`RUN_BEST_CHECKPOINT_EVALUATION=True`、8.5節。`BEST_CHECKPOINT_DIRECTORY=None`なら作業フォルダから自動選択。`BEST_CHECKPOINT_KIND='pickup_probe'` は把持のみ、`'original_start'` は通し、`'B'/'C'` は保持初期状態です。B/C評価には固定評価バンクを生成してください。|
|動画|`RUN_VIDEO=True`、9節。`VIDEO_MODEL_PATH`に自分の単一PPOのzipを指定し、把持のみのcheckpointは`VIDEO_PICKUP_ONLY=True`にします。MODELがある場合は従来通りMODELを使用できます。|
|短時間プロファイル|`RUN_BENCHMARK=True`、末尾セル。前後それぞれ128遷移・2seed評価・B/C生成を計測し、続いて4制御stepをProfiler計測します。CUDAがあれば転送/同期とGPUメモリも記録します。|

通常評価20seedで条件を満たした場合のみ、固定の別100seed（既定100000～100099）で確認してからPhase移行します。確認はcheckpoint選択には使いません。明示的 `advance_rule='steps'` は既存の比較/短時間テスト用機能として残しており、成功条件達成とは別の理由を記録します。

`ENVIRONMENT_OPTIONS`でバンク総容量、固定/履歴/最近の選択確率、生成再試行上限、警告/停止基準を設定できます。履歴/最近の容量は `bank_config` に `history_capacity` / `recent_capacity` を指定できます。既定は固定データを残し、残り容量を半分ずつ配分して総容量128です。設定はprotocol.jsonに保存します。学習だけ再試行後Aへフォールバックし、独立評価の置換は禁止です。

## 時間・状態・終了の定義

B/Cは保存時の絶対シミュレーション時刻、台車・関節速度、C2軌道のelapsedを保持します。観測の残り時間、期限、時間報酬はA/B/Cとも同じタスク時計です。残り時間特徴は `(episode_limit-time)/config.duration` です。Phase1の15秒把持タスクも実際の残り時間を表し、終了時に0になります（分母は全Phase共通45秒）。この特徴のPhase1値はv1から意味を是正したため、旧モデルの同一観測での再評価ではありません。B/Cの時計を0にはしません。物体移動速度の上界、加速上界、台車の制動時間、配置静止時間から楽観的な最短時間下界を計算し、残り時間を超える候補を拒否します。必要な旋回の下界は、アームの再配置と自由な物体yawを許すと普遍的に正の値を保証できないため0です。旋回速度/加速度・初期姿勢は物体速度上界と台車制動の計算に含まれます。これは障害物回避・操舵・認証軌道の存在を保証する十分条件ではありません。

終了優先順位は **body_collision > finger_penetration > holding_failure > stopped_grasp > out_of_bounds > success > pickup_complete > timeout** です。状態更新後に判定し、報酬/PBRSを終端値0に閉じてから累積値・terminal_observationを保存し、学習時だけ自動リセットします。残り時間を観測する有限時間課題なのでtimeoutはterminated=True、truncated=Falseです。動画の録画上限は環境の失敗に含めません。

GPU Tensorが台車、時刻、物体、保持/配置フラグの正本です。CPUはC2軌道/区間認証の制御内部状態と厳密指監査の履歴を所有します。`sync_from_reference()`はreset時の転送、`sync_to_reference()`はcapture/明示的監査時の同期を集約します。車輪位相もTensorで積分します。scalar CPU環境の旧報酬・観測次元はv2 PPO環境の比較対象ではありません。共通物理遷移を別にテストします。

## ログ

- `learning_curve.json`: 通常/確認評価、成功数/試行数とWilson 95%区間、更新診断、最良checkpoint更新。
- `rollout_mixture.jsonl`: PPO rolloutごとのA/B/C開始・終了数、実際の遷移数/割合、終了理由、平均長/報酬、把持/搬送/配置、生成失敗とfallback。
- `phase_results.json`: Phase集計、移行理由、移行時の累積step。
- `ppo_updates.jsonl`: approx_kl、clip_fraction、value_loss、entropy_loss等。
- `training_held_bank.json`: 固定・Reservoir履歴・FIFO最近を分離したバンク。
- `protocol.json`: 要求/実効学習予算、確認seed、バンク設定。
- `best_checkpoints.json`: 最良モデルのscore、seed、step、hash。latest/Phase最終モデルも保持。
- 評価episodeの `initial_state`: seed、template、要求/採用A/B/C、初期姿勢/速度/関節/物体/目的地/時間/距離/状態hash。

## ローカルでの再ビルド・検証

必要なPython依存関係をインストールした環境で実行します。

```bash
python tools/build_notebook.py
python -m unittest discover -s tests -p 'test_*.py' -v
python tools/test_standalone.py
python tools/benchmark.py --baseline --output baseline/benchmark.json
python tools/benchmark.py --output benchmark_after.json
python tools/rollout_benchmark.py --baseline --output baseline/rollout_benchmark.json
python tools/rollout_benchmark.py --output rollout_benchmark_after.json
```

Notebook生成は元Notebookを変更しません。ソースセル再実行で内容が変わっていれば名前空間を再ロードし、既知の旧CONFIG/モデル/バンク変数を無効化します。CONFIG生成セルとバンク生成セルを再実行してください。同一ソースではモジュールを再利用します。

検証結果と制限は `validation_report.md` を参照してください。今回、長時間PPO学習・Optuna探索・安定性比較は実行していません。回帰テストのOptuna実配線確認では、短縮したbaseline trialを128遷移だけ実行しました。短時間学習の保存物はtest_onlyマーカーにより本学習モデルの自動選択から除外します。

## GPU実験ログの回収（追記）

内蔵ソースセルを実行すると `OUTPUT/experiment_logs/` にハードウェア/バージョンとイベントJSONLを記録します。設定値はsettings.jsonへ保存します。IPythonでは各セル終了・例外時に `OUTPUT` 全体の結果ZIPを更新します。最後の「実験ログの一括取得」セルだけを実行しても回収でき、Colabではダウンロードします。失敗した学習/ベンチマークを再実行する必要はありません。

|要求データ|保存先|
|---|---|
|GPU種類、CUDA/Torch/SB3|experiment_logs/runtime.json、benchmark_profile/profile.jsonのtrace_cuda_versions|
|CUDAテスト個別結果|experiment_logs/test_results.json（RUN_V2_TESTS=Trueで実行）。未実行/skipを明記|
|CPU/GPU最大誤差|experiment_logs/cpu_gpu_errors.json。未実行はnull|
|steps/sec、rollout/更新時間|benchmark_after/benchmark.json、途中経過benchmark_progress.json|
|転送/同期|benchmark_profile/profile.jsonとtrace.json。host待ち/host API時間/deviceコピー活動時間を区別|
|CPU/GPUメモリ|runtime、stageイベント、benchmark/profileのmemory。PyTorch allocated/reservedとpeakを区別|
|A/B/C生成試行/理由|events.jsonlのreset_attempt/reset_failure/relocate_candidate/base_reset_candidate。内部candidateとtemplateの試行段階を区別|
|fallback率、B/C残り時間|reset_summary.json、initial_states.csv、events.jsonlのinitial_state|
|A/B/C実学習遷移数|既存rollout_mixture.jsonl（重複計算しない）|
|PPO診断5項目|既存ppo_updates.jsonl。benchmarkにもSB3 loggerの既存値を転記|
|Phase継続性|phase_continuity.jsonlにmodel/policy/Optimizer ID、重み/Adam状態hash、最適化step、全params学習可能を移行前後で記録|

初期状態統計には機能テストの意図的な失敗注入も入り得ます。CSV/eventsのstage/test_id/sourceを使い、学習結果と分けてください。元の短時間テスト仕様（0.2秒・1epoch等）は変更せず、通常設定も変更しません。

イベントJSONLは逐次flush、JSONサマリーとZIPは一時ファイルから置換します。異常終了時も過去ログを残すテストを追加しています。ただしランタイムの強制削除やColabローカル領域消失を防ぐ機能ではありません。必要なら設定セルのOUTPUTを既にマウントしたDrive配下に変更するか、ZIPを適宜ダウンロードしてください。自動Drive認証/アップロードは行いません。

## CUDA検証とA/B/C混合学習の統合テスト

本学習前のテスト専用フラグを追加しました。

```python
RUN_V2_TESTS = True
RUN_MIXED_CURRICULUM_SMOKE = True

RUN_FUNCTIONAL_SMOKE = False
RUN_SHORT_TRAINING = False
RUN_BENCHMARK = False
RUN_TRAINING = False
RUN_MULTI_SEED = False
RUN_PPO_STABILITY = False
RUN_OPTUNA = False
RUN_OPTUNA_CONFIRMATION = False
RUN_BEST_CHECKPOINT_EVALUATION = False
RUN_VIDEO = False
```

依存関係→設定→内蔵ソース/CONFIG→固定バンク生成→既存v2機能テストセル→新しい混合統合テストセル→ログ回収セルの順に実行します。全実行フラグは配布時Falseです。GPU runtimeを選び、CPU自動代替は行いません。

既存RUN_V2_TESTSのCUDA比較を拡張し、非ゼロの台車/アーム指令で状態・観測・報酬・終了理由・接触フラグを比較します。同じテストから既存のCPU/GPU認証器へ同一の安全/不正軌道を渡し、センサ・body collisionも正/負の証拠例で比較します。テストの二重実装はありません。許容誤差・根拠・物理量ごとの最大絶対誤差をcuda_test_results.jsonに記録し、skipはpassed扱いしません。

新フラグは次の順で実行します。

1. 固定評価バンク・seed110000～110099を使い、A/B/C各100回の初期状態生成。通常のCONFIG、元Phaseの距離/時間設定を使い、評価fallbackは禁止します。Aは元Phase1に合わせた把持のみ設定（既定15秒）、B/Cは元の全タスク期限（既定45秒）です。
2. CONFIGの物理・報酬・PPO・networkを変更せず、学習seed42、64環境、rollout_steps=64。Test 1～4の比率は100/0/0、40/60/0、30/40/30、70/10/20です。各2rollout更新、合計8rollout/32768遷移で停止します。n_epochsは通常CONFIGのままです。
3. モデル/Optimizerは1回だけ新規生成。Phase間でロード/置換せず、全paramsを学習可能に維持します。通常train()を呼び、独立評価・成功率による移行だけを専用modeで省略します。本学習の移行処理は変更していません。

|成果物|場所|
|---|---|
|cuda_test_results.json|OUTPUT直下。個別合否、最大誤差、終了/接触一致、認証証拠例、許容誤差と根拠。|
|initial_state_validation.json|OUTPUT/initial_state_validation/。kind別成功率、失敗理由、試行段階別件数、template分布、時間分布。|
|initial_state_samples.jsonl|同上。各seedの台車/関節/物体/保持/軌道/観測/hash、時間下界/余裕、全試行イベント。|
|mixed_curriculum_smoke_report.json|OUTPUT/mixed_curriculum_smoke/。全体/Phase/各更新のチェック、model/Adam hash、有限値、実遷移、失敗率。|
|rollout_mixture.jsonl / ppo_updates.jsonl|同上。既存train/UpdateDiagnosticsの出力を再利用し、training/から公開名へコピー。重複集計しません。|
|performance.json|同上。各rolloutの収集/PPO更新/生成時間、transitions/sec、CPU/GPUメモリ。|
|実験結果ZIP|既存の回収セル・セル終了/例外hookで取得。初期検証・rollout・更新で途中保存します。|

試行段階はbase reset、template再試行、relocate内candidateを区別します。generation_failuresは既存カウンタの「外側template再試行の失敗数」、fallbackは最終的にAへ代替された要求数です。固定100seedの成功率と、学習時の試行失敗率/fallback率を混同しないでください。B/Cの時間下界は既存validate_remaining_time()を変更せず使用します。Aのアプローチ/把持時間下界は楽観的に0（全タスクAなら配置保持時間だけを加える）として明記し、到達可能性を保証しません。

reset選択数は生成されたresetを数え、episode_startsは初めて学習遷移が発生したepisodeを数えます。rollout末尾に生成され未消費のresetがあり得るので、これらと遷移割合は一致を要求しません。実遷移は元episodeのkindで分類します。

成功率の高さは合格条件ではありません。全A/B/Cの実使用、遷移数整合、model/Adam継続、有限値、報酬整合、既存の幾何・軌道・時間検証通過を確認します。CUDA機能テストの合否と混合テストの合否は別記録です。以前のCUDAテスト合格だけで追加した証拠例や混合テストを実行済みとは扱いません。

CPUの開発用fixtureは各kind2seed、epoch=1、rollout_steps=2、640遷移に短縮して配線を確認しています。公開のCUDA経路にはこの短縮を適用しません。Codex側では300初期化や32768遷移のCUDA統合を実行していません。


## PPO更新安定性比較の実行準備（2026-11-28）

環境・報酬係数・本学習PHASES・ネットワーク構造は変更しません。既存比較のPhase 1（Aからの把持のみ）を使用します。v1のモデルや設定を自動流用しません。

ColabでGPU runtimeを選択し、設定セルを次のようにして上から実行してください。

```python
RUN_PPO_STABILITY = True
PPO_STABILITY_TRAIN_SEEDS = [42, 142]
PPO_STABILITY_STEPS = 397312
PPO_STABILITY_CONFIG_PATH = None
PPO_STABILITY_DIRECTORY = None
RUN_PPO_STABILITY_ANALYSIS = False
```

他の実験フラグはすべてFalseにします（RUN_V2_TESTS、RUN_MIXED_CURRICULUM_SMOKE、RUN_SHORT_TRAINING、RUN_BENCHMARK、RUN_TRAINING、RUN_MULTI_SEED、RUN_OPTUNA、RUN_OPTUNA_CONFIRMATION、RUN_FUNCTIONAL_SMOKE、RUN_FINAL_EVALUATION、RUN_BEST_CHECKPOINT_EVALUATION、RUN_VIDEO）。配布Notebookの既定値はすべてFalseです。

|variant|learning rate|epochs|target KL|
|---|---:|---:|---:|
|baseline|0.0003|10|None|
|gentle|0.0001|3|None|
|gentle_kl|0.0001|3|0.01|

各seed・条件で独立した新規モデルを生成し、64環境×64 steps×97 rollout＝397312遷移を学習します。同じseedで初期重みhashを照合し、固定バンク、生成設定、selection seed 80000～80019、holdout seed 90000～90019を共通化します。行動の違いによる後続のreset順序まで同一にするものではありません。その他のPPO設定はCONFIGのままです。評価間隔は既存設定（既定8更新）です。

既存JSONLを利用し、stability_updates.jsonlに実際に開始/完了したepoch数、Optimizer stepがあったepoch数、epoch別step数、KL早期終了、累積Optimizer更新数、PPO損失、同期済み収集/更新時間、CPU/GPUメモリ、報酬成分の遷移平均を追加します。部分epochを完了epochと混同しません。タスク評価には正常把持数/率、車体衝突、範囲外、指貫通、時間切れ、把持時刻、累積報酬、エピソード報酬成分平均を保存します。SB3のPPO計算は変更せず、観測用hookの有無でCPUの最終重み一致をテストしています。

出力先はOUTPUT/ppo_update_stabilityです。各variant/seedにlearning_curve.json、ppo_updates.jsonl、rollout_mixture.jsonl、stability_updates.jsonl、latest/best checkpoint、別seed評価、完了証跡を保存します。analysis/には未平滑化のselection_curve_raw.csvとppo_updates_raw.csv、指定された8種類のPNG/SVG、analysis_summary.jsonを作成します。条件・seedを重ねた共通軸で比較し、終了理由は0～1の共通軸です。最大/最終成功率、後半平均（最終遷移数の50%以上の評価点を等加重）、最大値からの低下、best/finalの独立評価差、時間、seed別値/平均/標準偏差/範囲を記録します。KLの小ささだけで最良設定を選びません。2 seedから統計的に十分な再現性を主張しません。

### 中断と回収

同じNotebook/設定/依存版/固定バンクで再実行すると、互換性のある過去のv2比較ディレクトリを自動選択します。手動指定はPPO_STABILITY_DIRECTORYにそのパスを設定します。ソースや設定が異なる既存比較は黙って混ぜず拒否します。

- 完了済みcaseは主要ファイルのhashを検査して学習・評価をスキップします。
- 学習完了証跡があるcaseは重み、累積step、Optimizer stepを検査して評価だけを再開します。このモデルで学習は再開しません。
- 学習途中のcaseは環境/rollout/RNGの完全復元を保証しないため、incomplete_preserved/に保存し、同じseedの新規モデルで最初から再実行します。完了済みの他caseには影響しません。

各case完了時と例外時に既存の結果ZIP回収を呼びます。途中のJSONLも残り、回収セルでまとめて取得できます。過去OUTPUT内の比較を再利用した場合も同じZIPに含めます。強制的なruntime破棄ではfinallyやZIP更新が動かないことがあるため、Colabローカル領域が消える前に比較ディレクトリ/ZIPをDrive等へ保存してください。回収済みZIPを展開してPPO_STABILITY_DIRECTORYを指定することもできます。

学習せずグラフだけ再生成する場合はRUN_PPO_STABILITY=False、RUN_PPO_STABILITY_ANALYSIS=Trueとし、比較セルと回収セルを実行します。
