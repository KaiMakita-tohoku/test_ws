# 知識の入口

起動時はAGENTS、ここ、decisions/current.md、tasks/current.mdの4ファイル。
以降は該当ルートだけを参照する。実験ログは必要な列だけを抽出する。

| 作業 | 追加ファイル |
|---|---|
| EE軌道生成器V8を理解する・使う・変える（解説書は `docs/ee_trajectory_guide/`、リポジトリ直下） | `tasks/ee_v8_interface.md` |
| Git管理外のモデル・データ・動画の場所と読み込み方 | `data_inventory.md` |
| 実機CAD差し替え・URDF・MJCF | `implementation/environment.md` |
| 報酬関数 | `decisions/reward_policy.md` `evidence/reward_design.md` `implementation/reward.md` |
| 時間相関探索 | `tasks/v27.md` `evidence/exploration.md` `implementation/ppo.md` |
| PPO探索 | `evidence/exploration.md` `evidence/action_space.md` `implementation/action_adapter.md` `implementation/ppo.md` `decisions/experiment_protocol.md` |
| EE行動空間・台車運動補償 | `tasks/v29.md` `evidence/action_space.md` `implementation/action_adapter.md` `evidence/experiments/v29.md` |
| C2認証とEE行動の実現可能性 | `tasks/v30.md` `evidence/experiments/v30.md` `implementation/action_adapter.md` |
| Critic修正 | `evidence/critic_learning.md` `implementation/ppo.md` |
| PPO学習予算・希少イベント定着 | `tasks/v31.md` `evidence/experiments/v31.md` `implementation/ppo.md` `implementation/evaluation.md` |
| v21再現 | `evidence/experiments/index.md` `evidence/experiments/v21.md` |
| GPU評価 | `implementation/evaluation.md` `implementation/logging.md` `decisions/experiment_protocol.md` |
| ZIP生成 | `implementation/notebook_and_archive.md` |
| 既存論文再現A・B・Cの環境高速化 | `tasks/paper_reproduction_gpu.md` `implementation/performance.md` |
| EEのオンライン軌道生成（上位層、src/ee_trajectory_generator） | `tasks/ee_trajectory_generator.md` |
| EEのオンライン軌道生成（3次元TCP＋Yaw・机の過剰進入、src/ee_trajectory_rl） | `tasks/ee_trajectory_rl.md` |
| EE単体のオンライン把持軌道生成（Isaac Lab、IR自動閉鎖、src/ee_trajectory_isaac） | `tasks/ee_trajectory_isaac.md` |
| 長距離・全周・高速のEE軌道生成（D2-A、D3、src/ee_trajectory_far） | `tasks/ee_trajectory_far.md` |
| 全身モデルでのEEの到達可能性・机との干渉（src/ee_reachability） | `tasks/ee_reachability.md` |
| 第15段階の計画（全身の実現可能性を報酬に入れる、S0〜S3） | `tasks/ee_stage15_plan.md` `tasks/ee_reachability.md` |
| 第16段階（S1b：把持中の減速の解消、報酬の時期の修正） | `tasks/ee_stage16_plan.md` `tasks/ee_stage15_plan.md` |
| 第17段階（S2：離脱軌道の先読み、事前検証で不合格） | `tasks/ee_stage17_plan.md` `tasks/ee_stage16_plan.md` |
| 第18段階（S3a：離脱計画を保持後も続ける構造、検証・学習・原因） | `tasks/ee_stage18_plan.md` `tasks/ee_stage17_plan.md` |
| 第19段階（S3aの離脱計画の長さ・学習信号の訂正、部分修正は保留） | `tasks/ee_stage19_plan.md` `tasks/ee_stage18_plan.md` |
| Pitchを含む一体の軌道（接近・把持・離脱、src/ee_motion）：検証結果 | `tasks/ee_motion_plan.md` `tasks/ee_reachability.md` |
| 一体の軌道の学習方式（軌道単位のPPO、候補のActorと評価器） | `tasks/ee_learning_design.md` `tasks/ee_motion_plan.md` |
| EE軌道生成の簡素化（幾何条件と強化学習だけ、src/ee_geometry_rl） | `tasks/ee_geometry_rl.md` `tasks/ee_learning_design.md` |
| 保持イベントで離脱を決める方法C | `tasks/ee_event.md` `tasks/ee_geometry_rl.md` |
| 把持可能領域（直径・Pitch・進入方向・速度）、グリッパの物理モデル、全身の静的到達可能領域（src/ee_grasp_field） | `tasks/ee_grasp_field.md` |
| 把持可能領域を使うEE軌道の学習 V0・V1・V2（src/ee_field_rl） | `tasks/ee_field_rl.md` |
| 同じ系列の次の段階 V3〜V5、任意形状の机、LiDARを前提とした観測 | `tasks/ee_field_general.md` |
| V4採用後の分析：離脱の減速、遠回り、報酬候補、GPUメモリ、凹形の観測、n2の提案 | `tasks/ee_field_leaving.md` |
| 離脱の簡単化 V6・V7の本学習 n2、遠回りを含む主評価、近道の増加の原因、n3の提案 | `tasks/ee_field_n2.md` |
| V8（V7＋近道の費用0.2、採用）の事前検証・本学習 n3・評価、費用の式の欠陥、対象物の押しと沈み | `tasks/ee_field_n3.md` |
| 縁に正接・近傍を主条件とする分析、対象物の沈みとα 50°の原因、2,048条件の最終評価の結果、今の観測とLiDAR・任意形状への移行案 | `tasks/ee_field_edge.md` |
| 真値と推定値の分離（A〜D）、V8の観測誤差への感度と必要な認識精度、LiDAR・カメラの取り付けと見え方 | `tasks/ee_field_estimate.md` |
| 必要な認識精度（誤差の方向、P1〜P3）、誤差つきの物理確認、天板の高さの余裕、最小のセンサ構成 | `tasks/ee_field_need.md` |
| センサ構成（LiDAR＋手首RGB＋IR）、走れる軌道でのLiDARの誤差、カメラの見え方、把持直前の補正方式 | `tasks/ee_sensing.md` |
| Mid-360と手首カメラの実機測定手順 | `tasks/ee_sensor_measurement.md` |
| V8と把持直前の補正の入出力、仮定した誤差を実測値に差し替える手順 | `tasks/ee_v8_interface.md` |
| Pitchを含むEE軌道の学習（g3）、全身の標準評価B-F、g2の新しい基準値 | `tasks/ee_pitch.md` |
| 前進だけの全身動作、連続走行の範囲、Pitch付き把持の速度限界、到達可能性の評価関数 | `tasks/ee_forward.md` |
| 机と平行な走行、車輪の摩擦、Pitchの到達可能性 | `tasks/ee_parallel.md` `tasks/ee_whole_body.md` |
| 全身ロボットの物理追従（src/ee_whole_body） | `tasks/ee_whole_body.md` `tasks/ee_reachability.md` |
| Mobile PPOと把持後の退避 | `tasks/paper_reproduction_retreat.md` `tasks/paper_reproduction_gpu.md` |
| A-I・B-Iの報酬重みOptuna探索 | `tasks/paper_reproduction_retreat.md` |
| A-I・B-IのCUDA Graph実行 | `implementation/performance.md` `evidence/performance.md` |
| A-I-Auto・B-I-Auto（指間センサ自動閉鎖） | `tasks/paper_reproduction_retreat.md` |
| A-I-Auto-v2・B-I-Auto-v2（IRビーム閉鎖・ポテンシャル型報酬） | `tasks/paper_reproduction_retreat.md` |
| C-IR-Auto-Forward-v2（IRビーム閉鎖・指が物体幅で停止） | `tasks/paper_reproduction_retreat.md` |
| A/B-I-Auto-v3（target_kl）・C-IR-Auto-Forward-v3（距離のポテンシャル化） | `tasks/paper_reproduction_retreat.md` |
| C-IR-Auto-Forward-v4（ポテンシャル差＋小さな毎ステップ距離罰）・C-v3学習結果 | `tasks/paper_reproduction_retreat.md` |
| A/B-I-Auto-v4（Aの接近ポテンシャル倍率・Bのapproach_velocityのポテンシャル化） | `tasks/paper_reproduction_retreat.md` |
| A/B-I-Auto-v5（搬送項・把持前罰のポテンシャル化）・C-v4重み比較とOptuna | `tasks/paper_reproduction_retreat.md` |
| B-I-Auto-v6（保持項のポテンシャル化）・A-v5 seed 1・C貫通の位置ずれ調査・C-IR-Auto-Forward-v5（接近ポテンシャルに横ずれと向き）・指と物体の押し（A・C）・A・B・C掴んだまま走り去る | `tasks/paper_reproduction_retreat.md` |
| 計算性能 | `evidence/performance.md` `implementation/performance.md` `tasks/performance_v25.md` |
| PPO・Mixing・射影 | `decisions/training_policy.md` `evidence/advantage_mixing.md` `evidence/gradient_conflict.md` |
| 局所Safety Filter | `tasks/v26.md` `implementation/safety_filter.md` `evidence/experiments/v26.md` |
| 観測・安全性 | `decisions/observation_policy.md` `implementation/observation.md` `implementation/environment.md` `evidence/safety.md` |
| 把持・既知の不具合 | `evidence/grasp_and_transport.md` `evidence/known_bugs.md` |

メタデータ台帳は [catalog.md](catalog.md)。全体を読む必要がある場合に限って開く。
