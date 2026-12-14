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
