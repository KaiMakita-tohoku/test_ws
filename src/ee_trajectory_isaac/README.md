# EE単体の学習ベースオンライン把持軌道生成（Isaac Sim / Isaac Lab）

既知の対象物座標、机の形状（Oracle Map）、EEの運動状態から、把持と離脱を含む未来軌道（TCPのXYZとYaw）を10 Hzで生成する方策を
PPOで学習する。グリッパはIR検出で自動的に閉じ、方策は開閉を指令しない。台車・アーム・スライドは含まない。

## 実行

```bash
cd src/ee_trajectory_isaac
source ../../env/isaaclab_venv/bin/activate           # 専用の仮想環境（下の「環境」）
python gripper.py                                      # EEのUSDと代表点を src/urdf_zentai から生成（assets/）
python tests/test_core.py                              # 単体テスト（torchのみ）
python tests/test_core.py physics                      # 環境起動、追従、指の連動、手動軌道による物理把持の検証
python evaluate.py reward --out results/reward_check   # 報酬の事前検証
python evaluate.py bench --set mode=physics num_envs=4096
python train.py --out results/geo_D0 --set method=D0 num_envs=4096 --transitions 30000000          # D0（Geometric）
python train.py --out results/geo_D1 --set method=D1 num_envs=4096 --transitions 30000000          # D1
python train.py --out results/phys_D0 --init results/geo_D0/model.pt --set mode=physics stage=S5 num_envs=4096 --transitions 6000000
python evaluate.py eval --runs scripted zero results/phys_D0 --set mode=physics stage=S5 --out results/eval_physics.json
python evaluate.py video --runs results/phys_D0 --set mode=physics stage=S5 --episodes 64
python evaluate.py plot                                # 学習曲線と評価の図（results/summary.png）
python evaluate.py zip
```

`--init` を付けなければPhysicsモードで最初から学習する。設定は `config.py`、`--set key=値` で変える。

## 環境

- Isaac Sim 6.0.1（pip）、Isaac Lab v3.0.0-beta2.patch1、RSL-RL 5.0.1、PyTorch 2.10.0+cu128、Python 3.12、RTX A5000 24 GB。
  `test_ws/env/`（gitの対象外、23 GB）に置いた専用の仮想環境。`~/isaacsim`（6.0.0）と `test_ws/.venv` は変更していない。
- 既存の6.0.0に対応するIsaac Labはこの版だけ（3.0.0はSim 6.2、3.1.0はSim 6.3用）。公式がバイナリ版Simと仮想環境の併用を非対応としているので、Sim本体もpipで入れた。
- 導入：`env/IsaacLab` に上のタグをclone、仮想環境で `isaacsim[all,extscache]==6.0.1.0`（`--extra-index-url https://pypi.nvidia.com`）、
  `-e isaaclab -e isaaclab_physx -e isaaclab_assets -e isaaclab_rl[rsl-rl]`、最後に `torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0`（cu128）。

## ファイル

| ファイル | 内容 |
|---|---|
| `config.py` | 全設定、Stageのフラグ |
| `trajectory.py` | 5次多項式、2区間計画、時間の引き延ばし、行動の解釈、全身制御向けの出力（シミュレータに依存しない） |
| `gripper.py` | URDFからのEE抽出とUSD生成、IRビーム、自動閉鎖、代表点 |
| `map_provider.py` | Oracle Map（SDF、法線、36方向距離、辺基準の深さ） |
| `env.py` | タスク（観測・報酬・終了・指標）とGeometricバックエンド |
| `sim.py` | Physicsバックエンド（Isaac Lab / PhysX） |
| `train.py` / `evaluate.py` | PPO学習 / 評価・診断用動作・報酬検証・ベンチマーク・動画 |

## EEモデル

- 抽出：`Gripper_Base_Link` 以下の11リンク（本体、モーター、レール、クランク、カメラ、指2本、リニアガイド2個、IRセンサ2個）。前腕（`Wrist_Twist_Link` など）は含めない。
  質量0.384 kg、重心、慣性はURDFの値を合成（テストで照合）。衝突形状：本体は凸分割、他は凸包。
- TCP：`Gripper_Base_Link` の (0.1076, 0, 0) m。水平把持（x軸まわり180°）なので、TCP座標（x前、y左、z上）では y、z の符号が反転する。
- IR光軸：TCPより12.4 mm前（基部から0.120 m）。指の動きに合わせて端点が移動する（端点間 3.2〜72 mm）。TCPとは別の位置として扱う。
- 指：片側0〜34.388 mm。パッド間隔は約3〜72 mm。指は先細りで、TCPの下41 mmまで本体（クランク）が出る。そのため把持高さは天板から52 mm以上とした。
- 仮想4自由度：world → x → y → z → yaw。Yaw軸をTCPに置いたので、関節座標がそのままTCPの位置・Yawになる。位置・速度の目標とPD、加速度のフィードフォワードで駆動し、重力は補償済み。実機アームの動力学は表さない。
- 指の連動：PhysXのMimic拘束（q2 = q1）。

### URDF・MJCF・USDの差異

1. 指の連動：URDFになし。MJCFはクランクとの腱2本。本USDはMimic拘束（クランクは固定部品）。
2. `Gripper_Robate`：URDFは可動範囲なし、MJCFは0〜0.938 rad。
3. 指の推力：URDFの `effort=0.15375` は 4.1 N·m × 0.0375 m に一致し、力（N）としては誤りの可能性が高い。使わず、モーター定格1.3 N·m ÷ 0.0375 m ÷ 2 ≒ 17 N から片指15 N（暫定）とした。
4. 指の可動範囲：README（旧CAD）には0.0475 mの記述があるが、現在のURDF・MJCFは0.0344 m。
5. TCPはURDF・MJCFに定義がない。既存の `ee_trajectory_rl` の値を、指パッド（基部から70.1〜145.1 mm）の中央として確認した。
6. 既存のUSDはなく、`view_isaac_sim.py` は毎回URDFを取り込む。

## グリッパの自動閉鎖

`OPEN → CLOSING → HOLDING`（リセットまで解除しない）。IRは100 Hz、検出から1周期後に閉鎖を開始、片指0.10 m/s、最大15 N（速度・力・遅延・ノイズは暫定値で設定可能）。
HOLDINGは指が止まったことだけを意味する。空振り（`empty`）、落下（`drop`）、弾き飛ばし（`knocked`）を別に記録する。
IR判定は線分と有限円柱（姿勢を考慮）、線分と天板の交差。対象物の真の姿勢は仮想センサの内部だけで使い、机による遮断は `ir_table` として分ける。

## 軌道

- 状態 q = [x, y, z, yaw]。現在状態 → 把持予定状態 → 離脱予定状態の5次多項式2区間。把持予定点で位置・速度・加速度を共有（C2連続）。
- D0（6次元）：把持Yaw（現在から±180°）、把持までの時間（0.2〜2.5 s、対数）、離脱変位（±0.4、±0.4、−0.05〜0.25 m）、離脱時間（0.3〜2.0 s）。把持予定点の速度・加速度は0。
- D1（11次元）：D0に把持時の並進速度（±0.4、±0.4、±0.1 m/s）、Yaw角速度（±45°/s）、離脱Yaw（±90°）を追加。
- グリッパの状態で意味が変わる。CLOSING：中間点は現在位置と把持予定点の間（比率を方策が決める）。HOLDING：現在状態から離脱先への1区間。
  使わない成分は環境が無視するだけで、log probability・entropyは全成分で計算する（PPOの比は正しい。分散は増える）。
- 0.1 sごとに再計画し、最初の0.1 sを実行する。計画の始点は前回の参照状態（C2連続）。実測との誤差はPDが吸収する（自由運動で最大0.2 mm）。
- 制約：区間時間だけを1〜17倍の候補で延ばし、すべての上限を満たす最短のもの（なければ違反が最小のもの）を使う。把持点・Yaw・離脱先は変えない。
  要求値での違反率 `raw_viol`、補正率 `corrected`、補正量 `correction`、補正後の違反率 `viol` を記録する。「補正だけで解けるか」は行動0固定の `zero` で測る。
- `trajectory.interface()` が全身制御向けの形式（時刻、位置、クォータニオンwxyz、速度、加速度、Jerk、有効マスク、把持・離脱姿勢）を返す。世界座標、SI単位、時刻は再計画時点が0。

## 観測（129次元、自動計算）

重力整列TCP座標（原点TCP、x進入方向、z上）。速度・加速度は世界座標の運動ベクトルを回転したもの。

| 名前（次元） | 内容・正規化 | 取得元 |
|---|---|---|
| v (4), a (4) | 並進・Yawの速度、加速度 / 上限 | 運動学。加速度は速度差分の低域通過 |
| object (3), object_known (1), object_size (2) | 把持予定点の相対位置 / 0.5 m、有効マスク（HOLDINGで0）、直径 / 0.05 m・高さ / 0.1 m | 既知の初期座標・寸法 |
| depth_tcp, depth_max, depth_object, depth_rel (各1) | 進入深さ / 0.2 m | 地図＋形状 |
| sdf_tcp (1), normal (2), v_n, a_n (各1) | 符号付き距離、外向き法線、その方向の速度・加速度 | 地図 |
| height, clearance (各1) | 天板からの高さ、グリッパの最小すき間 / 0.2 m | 地図＋形状 |
| map_confidence (1), rays (36), rays_valid (36) | 信頼度（Oracleは1）、10°ごとの外形までの距離（外側から正、内側から負、最大1 m）、有効マスク | 地図 |
| prev_yaw (2), prev_eta (1), hist (20), hist_ok (1) | 前回の把持Yaw（sin, cos）、残り時間 / 2.5 s、前回軌道の5点（位置 / 0.5 m、sin ΔYaw）、有効マスク | 内部 |
| ir, ir_time, opening, finger_speed (各1), state (3) | IR、検出後の時間 / 2 s、開口、指速度 / 0.1 m/s、状態One-hot | IR、指エンコーダ |

真値（対象物の実位置・姿勢・速度、接触、保持）を変えても観測が変わらないことをテストで確認している。机の寸法・中心・Yawは入力しない。

## 報酬

実行区間：接近の距離差分 5/0.5 m、保持の代理成立 3（1回）、持ち上げ 3、離脱 5（ポテンシャル差）、代理成功 10、失敗（机・空振り・落下の代理）−10、
過剰進入 −8∫(d/0.05)²dt、Jerk −1∫(|j|²/5² + 0.3 jψ²/12.57²)dt、時間 −0.3/s。
予測軌道（`pred`、別に記録）：Jerk・過剰進入の時間平均、要求値の制約違反、補正量 × −0.1·0.1 s、天板内の割合 × −2·0.1 s。時間平均なので、短い予測時間を選んでも得にならない。
予測上で把持点を通過しても報酬はない。

- 代理保持：HOLDINGで、開口が既知の直径±6 mm。代理成功：0.5 s以上の代理保持、TCPが5.5 cm以上上昇、天板外形からTCPまでが 5 cm＋半径＋3 cm 以上。
- 真値の成功（評価だけ）：両指が対象物を0.3 N以上で押し、指間にあり、相対速度0.1 m/s未満の状態が0.5 s以上続き、底面が天板から5 cm以上、外形から5 cm以上離れ、机との接触力が2 N以下。
- 許容深さは対象物の深さ＋5 cm（暫定）。TCPから指先まで3.75 cmなので、正面からの把持では超えない。

## カリキュラム

S1 固定 → S2 初期位置・Yaw → S3 初期速度 → S4 初期加速度 → S5 机・対象物。GeometricではS1から自動昇格（固定seed 512話、成功90%以上・机干渉1%以下・過剰進入5%以下・制約違反1%以下を2回連続）。
S6はD1、S7は `mode=physics`、S8は `random_physics`（質量のみ実装。摩擦・閉鎖速度のランダム化は未実装）。Physicsでは寸法を環境ごとに固定するため、1プロセス1 Stage。

## 結果（2026-12-25、学習seed 0のみ）

テスト：torch 26/26、PhysX 6/6。手動軌道による物理把持はS2の64/64で成功（摩擦だけで保持、滑り0.7 mm）。報酬の事前検証は不合格項目なし（`results/reward_check/`）。

速度（policy step/s、方策の更新を除く）：Geometric 4096並列で58k、Physics 4096並列で9.1k（18.3万 physics step/s、VRAM 6.4 GB）。Physicsの1 step 448 msのうち約390 msがPhysX。

短時間学習：Geometric各30M（11〜12分）、Physics各6M（11分）、Physics直接8M（15分）。
D0は8.4MでS3へ進み、過剰進入が5%を安定して下回らず昇格しなかった。D1はS2に25M使い、S3は1M未満。S4・S5にはどちらも到達していない。

Physics、S5（机・対象物・初期状態をランダム化）、1024話、同じseed、平均行動（`results/eval_physics.json`、図 `results/summary.png`）：

| | 真の成功 | 代理成功 | 不一致 | 机（代理） | 机と接触 >2 N | 時間切れ | 過剰進入 >1 mm | 時間 [s] | ∫Jerk² | 制約補正率 / 補正後違反 |
|---|---|---|---|---|---|---|---|---|---|---|
| scripted（診断用、学習なし） | 97.1% | 96.8% | 1.5% | 0.8% | 1.8% | 2.3% | 4.6% | 3.33 | 4.63 | 99% / 0.0% |
| 行動0（制約補正だけ） | 0% | 0% | 0% | 0.6% | 1.9% | 98.7% | 33.4% | - | - | 100% / 0.0% |
| geo_D0（Geometricのみ） | 72.5% | 73.1% | 1.7% | 1.5% | 2.8% | 24.4% | 57.7% | 3.47 | 4.75 | 64% / 0.3% |
| geo_D1（Geometricのみ） | 11.2% | 11.6% | 2.0% | 1.1% | 3.0% | 86.6% | 48.8% | 5.11 | 9.49 | 86% / 8.1% |
| phys_D0 | 97.6% | 98.6% | 1.1% | 0.9% | 1.9% | 0.5% | 19.6% | 3.24 | 4.86 | 61% / 0.1% |
| phys_D1 | 88.8% | 86.7% | 7.1% | 0.6% | 1.3% | 11.0% | 25.7% | 4.08 | 7.01 | 71% / 4.3% |
| phys_D0_scratch | 96.2% | 97.2% | 1.0% | 1.8% | 2.7% | 1.1% | 3.7% | 3.18 | 5.46 | 100% / 0.0% |

時間・Jerkは真に成功した話の平均。Jerkは参照軌道の値（m²/s⁵）。成功率の標準誤差は約0.5ポイント（phys_D1は約1）。

- D0は物理的な把持と離脱を学習できた。ただし、直進して戻るだけのscriptedと成功率は区別できず、Jerkと過剰進入では上回っていない。
- phys_D0の過剰進入は、1024話中113話で5 mm超、最大45 mm。Physicsで直接学習した方が少ない（17話、最大69 mm）。原因は未検証（seedは1つ）。
- D0とD1の比較は不公平：D1はS3の経験がほとんどないままPhysicsへ移った。D1が劣るとは結論できない。
- 学習曲線の最初の約2Mは、全環境が同時に始まるため、早く終わる話に偏って振動する。

失敗の内訳（レーン単位で確認）
- 机との接触の半分を代理判定が見逃す：Physicsでは接触でEEが表面に止まり、代表点が机の内側に入らない。接触 >2 N の51件（3方策）のうち、
  実位置の判定が拾うのは25件、参照位置なら49件（誤検出は各方策1件）。見逃した接触には失敗の罰が与えられていない。例：`phys_D0/videos_physics_S5/proxy_only_5`（縁に引っかかり、追従誤差41 mm）。
- D1で真は成功、代理は失敗（38件）：対象物が指の間で約0.3 rad傾き、開口が直径より約7 mm広い。許容±6 mmを外れ、離脱後も時間切れまで動き続ける。
- D1の時間切れ116件のうち112件は対象物が動いている。IRに入らないまま突いたか、上の傾き把持。方策は接触後の位置を知らないので、元の座標への接近を繰り返す例がある（`phys_D1/videos_physics_S5/timeout_1`）。

動画：`results/phys_D0/videos_physics_S5/`、`results/phys_D1/videos_physics_S5/`（成功、机、時間切れ、空振り、代理だけ成功。同名のPNGが時系列グラフ）。

## 未解決事項

- 机の代理判定を参照位置に変えること、開口の許容を広い側だけ緩めることは、必要性を確認しただけで未実装（学習条件が変わるため）。
- GeometricのS3昇格条件（過剰進入5%以下）を安定して満たせない。S4、S5はGeometricでは未学習。
- 学習seedは1つ。D0とD1の差、段階学習の効果は未確定。報酬のアブレーション、S8、D2、Eは未実施。
- グリッパの速度・力・摩擦・IR遅延は実機で未測定の暫定値。摩擦・閉鎖速度のランダム化は未実装。
- 実測Jerk（`jerk_act_int`）は接触とPhysXの速度ノイズに支配され、評価に使えない。
- 起動時の不具合（机の接触が抜ける、起動が止まる）はエンジン側の原因が未特定。落下試験と再起動で避けている。
- `sim_fault`：phys_D1の学習ログの値（最大389）は旧定義による誤検知。物体はすべてグリッパの接触後に動いていた。定義を「一度も接触せずに落ちた」に直した後も、
  geo_D1で1024話中4〜5件、phys_D0で0〜1件残る。接触は2サブステップに1回しか読まないため取りこぼしの可能性があるが、未確認。
- 方策の出力を使う全身制御、LiDAR、実機は対象外。
