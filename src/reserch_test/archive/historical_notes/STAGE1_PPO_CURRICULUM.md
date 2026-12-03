# Stage 1：包含余裕報酬＋PPOカリキュラム

## 方針・互換性

BC、教師行動、模倣学習、成功軌道による方策初期化は実装・実行していない。各実験の最初はランダム初期化PPOで開始し、カリキュラム段階間だけ前段PPOの追加学習を使用する。

関節絶対位置指令5次元と56次元観測を維持。IK・Pose投影を呼ばない。車体固定、既存のグリッパー自動閉鎖・把持姿勢条件・閉鎖遅延・机／アーム／グリッパー衝突判定は維持した。LiDAR・車体形状・Stage 2も保持。

既存JSON・モデル・結果は変更していない。新項目の既定値は包含余裕報酬OFF、初期状態C、従来のGaussian平均で、旧設定の制御・報酬を維持する。

**長時間学習は未実行。新しい学習後成功率はまだない。** 旧方策の短い再生、FK初期状態生成、報酬の事前診断、単体テストのみ実行した。

## 1. 閉鎖中の包含余裕報酬

物体OBBの全8頂点をEE座標へ変換する。把持成立領域の下限をl、上限をu、物体頂点をpとすると、各方向jの余裕は次で定義する。

```text
m_j = min(min_vertex(p_j) - l_j, u_j - max_vertex(p_j))
```

正ならその軸で物体全体が包含され、負なら逸脱。領域のy寸法は、閉鎖中の実際の開口幅に従って変化する。

閉鎖中（開始・完了の遷移を含む）の追加報酬：

```text
phi_j(m) = clip(m_j / scale_j, -L, 1)
deficit_j = clip(-m_j / scale_j, 0, L)

r_closing = sum_j weight_j * (phi_j(new) - phi_j(old))
            - dt * sum_j penalty_j * deficit_j^2
            - dt * orientation_weight * (1 - alignment)
```

alignmentは物体とグリッパーのX/Z軸の内積平均。従来の姿勢報酬と、閉鎖時の個別の軸整合条件も維持。中心距離や画像中心だけで成功させない。

新実験の初期値：

| 項目 | x | y | z |
|---|---:|---:|---:|
| scale [m] | 0.020 | 0.010 | 0.005 |
| progress weight | 0.5 | 1.0 | 1.0 |
| deficit penalty | 1.0 | 1.0 | 1.0 |

L=4、orientation_weight=1。全係数は`joint_rewards.closing_*`、正規化は`containment_scales`と`containment_clip`、有効化は`containment_reward`で変更可能。元の接近・侵入・成功・失敗などの係数は変更していない。

各軸の余裕はtraceの`containment_margin_m`、infoの`containment_margin_x/y/z_m`、TensorBoardの`containment/*`へ保存。追加報酬は`closing_progress_*`、`closing_deficit_*`、`closing_orientation`に分離して既存報酬ログへ保存する。

事前診断では、同じ既存失敗経路・静止時間切れ・既知成功経路を新報酬で評価した。

| 経路 | 新累積報酬 | 新割引累積報酬 |
|---|---:|---:|
| 既存PPOの把持失敗 | −5.1554 | −4.8000 |
| 無検知静止時間切れ | −0.8000 | −0.5525 |
| 既知成功経路 | +36.5417 | +34.2338 |

成功経路は報酬の単体検証にのみ使用し、学習入力・初期状態生成・方策初期化に使っていない。この3経路の順位だけで、大域的な最適性や学習成立は保証しない。

## 2. 初期状態と閉鎖時間のカリキュラム

| 段階 | 初期条件 | 既定の閉鎖時間 |
|---|---|---:|
| A | 閉鎖開始直後、把持成立領域に近いが完全包含未達 | 1.0 s |
| B | 指間検知直前、グリッパーOPEN | 0.6 s |
| C | 元のStage 1初期姿勢、OPEN | 0.35 s |

段階は`curriculum_phase`、閉鎖時間は既存の`close_seconds`で指定する。各段階を別runとして切り替える。段階内では閉鎖時間を固定し、同じ観測・行動空間を維持する。成功率を見て段階移行する運用も可能で、自動的な合格判定・進級は行わない。

### A/Bの生成方法

1. 元のStage 1配置で車体・物体・机を生成する。
2. 設定された関節オフセット範囲から一様乱数で5関節角を生成する。
3. FKで物体相対Pose、形状の包含余裕、姿勢、検知領域との交差を計算する。
4. 関節範囲外、アーム・グリッパーと机の衝突、姿勢不適合、静止したまま閉鎖すると既に成功する状態を棄却する。
5. Aでは閉鎖後を仮定した余裕が各軸で(-15,-12,-3) mm以上、少なくとも1軸に1 mm以上の不足がある状態だけ採用する。
6. Bでは検知領域と交差せず、物体頂点から領域までの最短距離が20 mm以内の状態を採用する。この距離はOBB全体の真の最短距離の上界なので、遠い状態を近傍として採用しない。

初期速度は0。関節目標は採用した実角度に合わせ、教師行動は設定しない。Aでは通常のセンサ検知処理を呼び、時刻0でCLOSING、閉鎖進行度0にする。HOLDを直接設定せず、検知ボーナスもreset時には与えない。

提案分布は`initial_q + uniform(curriculum_offsets_lower, curriculum_offsets_upper)`。現設定は第1関節のオフセット[-0.40,+0.05] rad、他関節±0.03 rad。これらは初期状態の分布であり、PPOの行動範囲を狭めない。受理できなければ最大3000回で明示的にエラーとし、成功経路などへフォールバックしない。

FKで初期Poseの実現可能性と無衝突を検証するが、すべての初期状態に対する成功経路の存在や制限時間内の到達を証明したわけではない。

各段階6状態の短い監査では、初期静止閉鎖で既に成功する状態は全段階0/6だった。Aの指間検知率はreset条件により100%なので、検知を学習した証拠とは扱わない。必ず通常状態Cで評価する。

## 3. 行動飽和の記録と任意の対策

既存代表軌道の入力観測は[-1,1]内で、正規化の発散はなかった。Gaussian標準偏差は約(0.560,0.465,0.742,0.526,0.680)。平均は無制約の線形出力なので、範囲外へ出られる。Boxクリップで異なる大きな出力が同じ±π目標になる。これは出力・変換の構造として確認できたが、学習のどの更新が平均を押し出したかは未確定。

`ActionAuditCallback`はSB3が実際に生成した行動を読み取り、変更しない。

- `action_audit.csv`：Actor線形出力、分布平均、標準偏差、実サンプル、クリップ後行動、5関節目標、クリップ率・目標飽和率。
- `curriculum_episodes.csv`：各完了エピソードの段階、閉鎖時間、初期関節角・相対位置・包含余裕・サンプリング回数、成功、終了理由、報酬、閉鎖完了時の余裕。
- TensorBoard：`action_audit/*`、`curriculum/*`、`containment/*`、既存の各報酬項・PPO指標。

既定は全制御ステップをCSVへ記録する。間引きはPPO設定`action_audit_interval`で変更でき、集計ログは全ステップから計算する。終了直後の自動resetで状態が入れ替わるため、目標角はそのステップのクリップ後行動から計算する。

### 独立した追加アブレーション：平均制約

4条件の主比較は従来Gaussianを維持する。追加で試す場合だけ`--actor-mean-mode tanh`を指定する。

```text
mean = tanh(actor_linear_output)
raw_action ~ Normal(mean, std)
environment_action = clip(raw_action, -1, 1)
```

これは行動サンプルをtanh変換した分布ではない。SB3のforward・get_distribution・evaluate_actionsすべてで同じNormalを使用するので、raw_actionのlog probability計算は整合する。サンプルは範囲外へ出られ、クリップ率が0になる保証はない。

rollout bufferにはクリップ前サンプルを保存する既存SB3の仕様を維持した。監視処理は新たにサンプルを生成せず、log probability・行動・方策重みを書き換えない。分布を途中で暗黙変更しないため、通常の再開で平均方式が異なる場合はエラーにする。Stage 2への移植も同じ方式を要求する。

## 4. 4条件の学習コマンド

ワークスペース`C:\Users\m-kai\OneDrive\Documents\python`から実行する。新しい出力先を使い、既存の失敗モデルは初期化に使用しない。

公平な比較では各条件307,200環境ステップ。1段階102,400ステップはいずれもn_steps=1024の整数倍で、rollout丸めによる予算差を避ける。PPOハイパーパラメータ・初回seedは全条件同一。

### 従来PPO：同じ予算の新規対照

```powershell
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/joint_stage1.json --output runs/s1_baseline --total-timesteps 307200 --check-env --save-initial-model
```

保存済み`runs/joint_stage1_run/best/best_model.zip`も歴史的対照として評価できるが、学習予算が異なるので新規対照と区別する。

### 包含余裕報酬のみ

```powershell
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/stage1_margin_only_C.json --output runs/s1_margin --total-timesteps 307200 --check-env --save-initial-model
```

### カリキュラムのみ（前段PPOの追加学習）

```powershell
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/stage1_curriculum_A.json --output runs/s1_curr_A --total-timesteps 102400 --check-env --save-initial-model
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/stage1_curriculum_B.json --warm-start runs/s1_curr_A/final_model.zip --output runs/s1_curr_B --total-timesteps 102400 --check-env --save-initial-model
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/stage1_curriculum_C.json --warm-start runs/s1_curr_B/final_model.zip --output runs/s1_curr_C --total-timesteps 102400 --check-env --save-initial-model
```

### 包含余裕報酬＋カリキュラム

```powershell
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/stage1_combined_A.json --output runs/s1_both_A --total-timesteps 102400 --check-env --save-initial-model
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/stage1_combined_B.json --warm-start runs/s1_both_A/final_model.zip --output runs/s1_both_B --total-timesteps 102400 --check-env --save-initial-model
python -m reserch_test.rl.train_ppo --config reserch_test/rl/experiments/stage1_combined_C.json --warm-start runs/s1_both_B/final_model.zip --output runs/s1_both_C --total-timesteps 102400 --check-env --save-initial-model
```

通常のwarm-startでPPO重み・optimizerを復元する。完全なRNG・rollout状態の継続ではなく、各段階の乱数とtimestepカウンタは再開始する。learning_rate/clip_rangeは現設定では定数。既存の単一連続学習と全状態が同一という意味ではない。

平均制約は別出力先で、上記各段階のコマンドすべてへ`--actor-mean-mode tanh`を付けて試せる。これを一部の主条件だけに混ぜると、報酬／カリキュラムの効果と分離できなくなるので独立に比較する。

## 5. 共通条件での評価

通常初期状態C・閉鎖0.35秒が既定。モデルの学習時初期状態・報酬設定をそのまま評価へ持ち込まない。

```powershell
python -m reserch_test.rl.whole_body.curriculum_experiment evaluate --models baseline=runs/s1_baseline/final_model.zip margin=runs/s1_margin/final_model.zip curriculum=runs/s1_curr_C/final_model.zip combined=runs/s1_both_C/final_model.zip --episodes 20 --output runs/s1_comparison_normal
```

学習途中のA/Bモデルも通常Cで評価できる。同一条件の予算比較にはfinal_modelを使用し、各runのbest_modelは別途評価する。best_modelは既存方式どおりネイティブ平均報酬での選択なので、条件間で同じ選択尺度とは限らない。

カリキュラム条件・閉鎖時間の評価例：

```powershell
python -m reserch_test.rl.whole_body.curriculum_experiment evaluate --models baseline=runs/s1_baseline/final_model.zip margin=runs/s1_margin/final_model.zip curriculum=runs/s1_curr_C/final_model.zip combined=runs/s1_both_C/final_model.zip --phases A --close-times 1.0 0.6 0.35 --episodes 20 --output runs/s1_comparison_closure_times
```

これはユーザーが実行する評価コマンドであり、今回この規模の評価は実施していない。`--phases B`や`--stochastic`も選択可能。通常Cは固定配置なので決定的評価の繰り返しは同じ条件の再現確認であり、独立した汎化試験とは区別する。

出力：

- `comparison.csv`、`summary.json`：成功、指間検知、閉鎖完了、衝突、閉鎖完了時xyz余裕、行動クリップ・目標飽和率。
- `episodes.csv`：初期状態分布と個別結果。
- `actions.csv`：Actor平均、実サンプル、クリップ後、関節目標。
- `initial_states.json`：条件・seedごとの初期状態。全モデルで同一であることを検査。
- 共通の旧報酬`common_baseline_reward`と、同じ包含余裕報酬を加えた`common_containment_reward`を両方保存。異なるネイティブ報酬の値を直接比較しない。
- モデルファイルのパス・SHA-256、評価環境・sceneもJSONに保存。
- 代表軌道CSV・カメラ付き図。閉鎖前の衝突などで完了しなかった場合の閉鎖余裕は欠測とし、0に置き換えない。

初期分布のみの短い監査：

```powershell
python -m reserch_test.rl.whole_body.curriculum_experiment initial-states --samples 6 --output runs/s1_initial_states.csv
```

## 6. 実施した短時間確認

- 新規9件＋既存57件の計66テスト、約22秒で成功。構文チェックも成功。
- A/BのFK・関節範囲・無衝突・未成功・seed再現、閉鎖時間を変えても初期関節状態が同じことを確認。
- 包含余裕報酬の符号・有限性・姿勢項・成分和と返却報酬の一致を確認。
- SB3 forward/evaluate_actionsのlog probability一致、保存／読み込み、平均方式不一致の拒否を確認。
- 8ステップのrollout収集のみで、rawサンプルがbufferに保存されること、監視処理で方策重みが変化しないことを確認。PPO optimizer更新は行っていない。
- 異なる2つの未学習方策で共通初期状態の一致を検証。
- 既存Stage 1/2、移植、旧報酬OFF時、Phase 1、アーム診断との互換性を検証。旧デモのトップレベルimportには従来どおり`reserch_test`をsys.pathへ追加する実行条件が必要。
- 旧方策でC/A/B各1エピソードのスモーク：いずれも成功0、衝突0、閉鎖完了。新条件で学習した結果ではない。
- 旧方策のAで閉鎖1.0/0.6/0.35秒を各1回比較：全て失敗。単に時間を延ばすだけで既存方策が改善するとは確認していない。

結果：`runs/stage1_curriculum_initial_20261116_final.csv`、`runs/stage1_curriculum_final_smoke_20261116/`、`runs/stage1_close_time_smoke_20261116/`、`runs/stage1_containment_preflight_20261116/`。

## 7. バックアップ・変更ファイル

変更前バックアップ：`project_backups/before_stage1_curriculum_20261116_111043/`。254ファイル、14,191,774 bytes、全コピーのSHA-256一致を確認。`reserch_test`外の既存`runs`モデル・評価結果は移動・削除・上書きしていない。

追加：

- `rl/whole_body/closure_curriculum.py`：FK棄却選別・形状包含余裕・追加報酬。
- `rl/whole_body/action_audit.py`：実行行動監視と任意のGaussian平均制約。
- `rl/whole_body/curriculum_experiment.py`：初期状態監査・共通条件評価。
- `rl/experiments/stage1_margin_only_C.json`
- `rl/experiments/stage1_curriculum_A/B/C.json`（3ファイル）
- `rl/experiments/stage1_combined_A/B/C.json`（3ファイル）
- `test_closure_curriculum.py`、本書。

変更：`rl/whole_body/joint_config.py`、`joint_core.py`、`joint_tools.py`、`joint_transfer.py`、`rl/configs.py`、`rl/train_ppo.py`。Stage 2移植には平均方式の一致確認を追加し、従来linear方式の動作を維持した。

学習成立・新方策の成功率・実機把持は未確認。2D車体＋3D運動学による幾何学的把持モデルで、接触力・摩擦・実物保持を再現しない。仮の運用関節範囲とカメラ校正値も従来どおりである。
