# 知識メタデータ台帳

| ファイル | 概要 | 作業 | 更新日 | 状態 |
|---|---|---|---|---|
| archive/completed_tasks/index.md | completed_tasks | history | 2026-12-13 | historical |
| archive/completed_tasks/v24.md | v24のCPU段階 | completed research phase | 2026-12-13 | historical |
| archive/completed_tasks/v29.md | v29 CPU検証完了 | completed CPU task | 2026-12-14 | completed, GPU held |
| archive/completed_tasks/v30.md | v30 CPU物理検証完了 | completed CPU physical task | 2026-12-14 | completed, GPU held |
| archive/completed_tasks/v31.md | v31 CPU統合検証と学習Notebook準備 | completed CPU task | 2026-12-14 | CPU complete, GPU pending |
| archive/completed_tasks/zentai3_cad_20261223.md | zentai3 CAD差し替え | CPU model validation | 2026-12-23 | completed |
| archive/completed_tasks/zentai3_cad_20261223_2.md | zentai3 CAD再差し替え | CPU model validation | 2026-12-23 | completed |
| archive/historical_instructions/index.md | historical_instructions | history | 2026-12-13 | historical |
| archive/index.md | 過去の判断とタスク | history | 2026-12-13 | current |
| archive/superseded_decisions/index.md | superseded_decisions | history | 2026-12-13 | historical |
| decisions/current.md | 現在の決定 | startup | 2026-12-24 | current |
| decisions/experiment_protocol.md | experiment_protocol | experiment_protocol | 2026-12-13 | current |
| decisions/observation_policy.md | observation_policy | observation_policy | 2026-12-13 | current |
| decisions/research_constraints.md | research_constraints | research_constraints | 2026-12-13 | current |
| decisions/reward_policy.md | reward_policy | reward_policy | 2026-12-13 | current |
| decisions/training_policy.md | training_policy | training_policy | 2026-12-13 | current |
| evidence/action_space.md | action_space | action_space | 2026-12-13 | current |
| evidence/advantage_mixing.md | advantage_mixing | advantage_mixing | 2026-12-13 | current |
| evidence/critic_learning.md | critic_learning | critic_learning | 2026-12-13 | current |
| evidence/experiments/index.md | 実験索引 | reproduction | 2026-12-13 | current |
| evidence/experiments/v01-v10.md | v01-v10 | reproduction | 2026-12-13 | current |
| evidence/experiments/v11-v15.md | v11-v15 | reproduction | 2026-12-13 | current |
| evidence/experiments/v16-v20.md | v16-v20 | reproduction | 2026-12-13 | current |
| evidence/experiments/v21.md | v21 | reproduction | 2026-12-13 | current |
| evidence/experiments/v22.md | v22 | reproduction | 2026-12-13 | current |
| evidence/experiments/v23.md | v23 | reproduction | 2026-12-13 | current |
| evidence/experiments/v25.md | v25 | reproduction | — | CPU validation complete |
| evidence/experiments/v26.md | v26 CPU Safety Filter検証 | v26 CPU evidence | — | provisional |
| evidence/experiments/v27.md | v27 時間相関探索のCPU結果 | v27 exploration evidence | — | CPU verified |
| evidence/experiments/v28.md | v28 内発的報酬のCPU比較 | intrinsic exploration evidence | — | CPU verified |
| evidence/experiments/v29.md | v29 台車運動補償つきEE速度行動 | action_space | 2026-12-14 | CPU verified, GPU held |
| evidence/experiments/v30.md | v30 実現可能なEE行動空間とC2認証 | action space and certification evidence | 2026-12-14 | CPU physical validation, GPU held |
| evidence/experiments/v31.md | v31 既存角度方式の学習予算検証準備 | training budget and event retention | 2026-12-14 | CPU integration, GPU unexecuted |
| evidence/exploration.md | exploration | exploration | 2026-12-13 | current |
| evidence/gradient_conflict.md | gradient_conflict | gradient_conflict | 2026-12-13 | current |
| evidence/grasp_and_transport.md | grasp_and_transport | grasp_and_transport | 2026-12-13 | current |
| evidence/index.md | 根拠索引 | evidence | 2026-12-13 | current |
| evidence/known_bugs.md | known_bugs | known_bugs | 2026-12-13 | current |
| evidence/performance.md | v25 CPU環境性能の予備計測 | runtime performance | — | provisional |
| evidence/reward_design.md | reward_design | reward_design | 2026-12-13 | current |
| evidence/safety.md | safety | safety | 2026-12-13 | current |
| implementation/action_adapter.md | action_adapter | action_adapter | 2026-12-13 | current |
| implementation/environment.md | environment | environment | 2026-12-23 | current |
| implementation/evaluation.md | evaluation | evaluation | 2026-12-13 | current |
| implementation/logging.md | logging | logging | 2026-12-13 | current |
| implementation/notebook_and_archive.md | notebook_and_archive | notebook_and_archive | 2026-12-13 | current |
| implementation/observation.md | observation | observation | 2026-12-13 | current |
| implementation/performance.md | v25環境性能の計測 | runtime performance | — | current |
| implementation/ppo.md | ppo | ppo | 2026-12-13 | current |
| implementation/reward.md | reward | reward | 2026-12-13 | current |
| implementation/safety_filter.md | v26 Safety Filter | local collision avoidance | — | provisional |
| tasks/current.md | 現在のタスク | startup | — | CPU validation complete, GPU approval pending |
| tasks/ee_trajectory_generator.md | EEのオンライン軌道生成（Receding Horizon、PPO） | ee trajectory generation | 2026-12-24 | Stage 1-3 compared (3 seeds x 50M) |
| tasks/ee_trajectory_rl.md | EEのオンライン軌道生成（3次元TCP＋Yaw、PPO、机の過剰進入） | ee trajectory rl 3d | 2026-12-24 | v2: S0-S4, curriculum split, short 50M done; 200M pending |
| tasks/ee_trajectory_isaac.md | EE単体のオンライン把持軌道生成（Isaac Lab、物理把持、PPO） | ee trajectory isaac lab grasp | 2026-12-25 | Stage 4 paused: evaluation fixes, limited grasp time; remaining training on hold |
| tasks/ee_trajectory_far.md | 長距離・全周・高速のEE軌道生成（D2-A、D3-G、D4、D5） | ee trajectory long range fast | 2026-12-28 | Stage 14 (1 seed): bonus for the kept speed raised to 8 / 16 (R3, R4): 22.6 / 22.4 cm front, 25.5 / 24.5 cm behind, still slow (0.28 / 0.26 m/s), shallow grasps at speed in 13 / 11 % of the starts (D4 24 %); tuning of the weights ended; next (one generator for grasp pose, speed and exit) not approved |
| tasks/ee_reachability.md | 全身モデルに基づくEEの到達可能性 | whole body reachability arm table collision | 2026-12-29 | Kinematic model checked against MuJoCo / Pinocchio; five joints cannot hold the gripper level at a free x, y, z, yaw with a fixed base; workspace, table grasps by yaw, speeds, and whole-body motions behind five saved EE policies (56 - 68 % learned, 93 % B3); share taken along without stopping (57 - 70 % of 96 starts), light evaluator AUC 0.96, no policy trained |
| tasks/ee_stage19_plan.md | 第19段階（S3aの離脱計画の長さと学習信号） | leave plan length signal S3a | 2026-12-30 | Length comparison done, separate leaving network never run, on hold |
| tasks/ee_motion_plan.md | Pitchを含む一体の軌道の検証 | whole motion pitch candidates F1 | 2026-12-30 | Pre-training checks complete (128 starts); training results in ee_learning_design.md |
| tasks/ee_learning_design.md | 一体の軌道の学習方式の設計 | trajectory PPO MP3 generator evaluator | 2026-12-30 | Evaluator work closed (stages 1, 1b: criteria not met); trajectory-level PPO actor implemented, main training of 397,312 motions done (1 seed): target not met, mixture collapsed to one component; motions allotted to every via count (200,704 motions, 1 seed): no improvement, whole-body share lower; KL limit per kind rejected by an offline check, not trained; conditional flow behind the mixture trained as an exploratory run although one check failed (200,704 motions, 1 seed): better than the allotted mixture, not better than the joint one, no effect of correlations found, worse from behind; distributions and PPO tuning closed; rewards compared on stored motions (no training): both ways to bring in the whole body pass the fixed rules, most of the gain is the larger weight |
| tasks/ee_geometry_rl.md | 幾何条件と強化学習だけのEE軌道生成 | geometry reward rear gripper table whole motion PPO | 2026-12-31 | Checks before training done: rear of the gripper and depth agree with the stored whole-body search (76 % of pairs), penalty for going backwards does not; main training stopped by its rule after 102,400 motions (whole body 35.9 %): the leaving was not learned; second training with the curve cut at the grasp 43.8 %, also stopped by the rule; work on the gripper alone closed, next: tracking with the whole robot (proposed) |
| tasks/ee_event.md | 保持イベントで離脱を決める方法C | event driven two decisions hold replanning leaving C2 | 2026-12-31 | Implemented, unit tests passed, short physics check done; main training not approved |
| tasks/ee_whole_body.md | 全身ロボットの物理追従 | whole body tracking wheels friction tipping Isaac Sim | 2026-12-31 | 1 of 64 kinematically solved motions followed in physics: the search ignores wheel friction and dynamic tipping |
| tasks/ee_parallel.md | 机と平行な走行とPitchの全身成立性 | parallel base wheel friction dynamics pitch reachability reversal arm compensation | 2026-12-31 | Wheel force model validated; 19 of 64 re-solved with friction; parallel base keeps poses but not the old EE paths; base reversals were a weakness of the search, see ee_forward |
| tasks/ee_forward.md | 前進だけの全身動作と到達可能性の評価関数 | forward only base particle beginnings running range pitch grasp speed reach function AUC | 2026-12-31 | Forward-only whole body found for 41 of 64; pitch above 5 deg hurts grasps from 0.75 m/s; reach function AUC 0.73 fails, not in the reward |
| tasks/ee_pitch.md | Pitchを含むEE軌道の学習 g3 | g3 pitch action standard B-F baseline g2 alignment error tracking 10 ms | 2026-12-31 | g3 trained 25 updates and failed (7.0 % against 30.5 %): pitch got no learning signal and kept its random start value; g2 baseline 30.5 % (grasp, no stop, forward-only whole body), 19.5 % with physics; tracking evaluation was one tick off |
| tasks/ee_grasp_field.md | 把持可能領域とグリッパの物理モデル | gripper crank AK40-10 closing time grasp field diameter pitch direction speed reach common region | 2027-01-01 | Old closing speed was 10 times too slow. Main search stopped by its rule at 2.13 M trials: the form of the function is the limit, not the trials; where it says 90 % it is right (94 to 97 %), but it misses 31 % of the good conditions. Aim 42 mm x sin(travel - yaw) with +-5 mm; 8 of 16 variables matter; common with the whole body: pitch 10 to 25 deg. Design for learning in 13.7, V0-V3 not approved |
| tasks/ee_field_general.md | EE軌道生成の次の段階 V3〜V5、任意形状の机、観測の分離 | leaving no stop exit edge placement outline polygon signed distance rays unseen lidar interface short cut saved way | 2027-01-01 | Run n1 (V3, V4, 25 updates, seed 0) done, V4 adopted by the rules fixed before: held to the exit never below 0.5 m/s 55.1 % against 19.1 % (V3), +35.9±8.3 points, grasp equal; price: speed at the grasp 1.42 to 0.86 m/s and 0.8 m more way after it. Design: V4 pays the slowest speed until the exit instead of around the grasp; V3 mixes objects 5-20 mm from the edge; polygon outline equals the rectangle code within 1.4 um; 32 rays rebuild convex boards to 97 %, concave ones not; the old crossing counts slides along the edge; f1 reproduced to the bit |
| tasks/ee_field_leaving.md | V4採用後の学習なしの分析と n2 の提案 | leaving braking detour yardstick excess reward candidates knot slowness memory fragmentation concave observation lead-in | 2027-01-01 | No training, no physics. Fast motions of V4 mostly make a detour after the grasp (never below 0.5 m/s with at most 1 m excess: 3.8 %). Without the leaving knot and slowness 59 % of the starts have a fast and short plan among 40 draws, 10 % as it is. Way or time rewards change little. GPU growth is unused reserved memory, not kept tensors. n2 (V6, V7) done later: ee_field_n2.md |
| tasks/ee_field_n2.md | 本学習 n2：V6・V7（離脱の簡単化） | n2 V6 V7 single quintic leaving detour main measure short cut alpha limit sinking memory n3 V8 | 2027-01-01 | V7 (one curve from the grasp to the exit) raises held + 0.5 m/s + detour up to 1 m + no short cut from 2.1 to 43.6 % (+41.4±8.3 points, one seed), grasp -1.8; but short cuts across the board +7.2 points, over the limit of 5 fixed before, so V4 stays. V6 +1.6. Short cuts grow because V7 passes the object towards the exit. n3: ee_field_n3.md |
| tasks/ee_field_n3.md | 本学習 n3：V8（V7＋近道の費用0.2、採用） | n3 V8 shortcut cost weight gaps stretches excess depth pushed sunk alpha diameter adopted events films | 2027-01-01 | V8 ADOPTED by 5 rules fixed before (one seed, same 128 starts): main measure 44.3 % (V4 2.1, V7 43.6; +0.8±5.9 against V7, not better), short cuts 18.8 % (V7 26.8: -8.0±4.3), grasp 94.1 %, object not worse than V7 but worse than V4. Short cuts that vanished became detours over 1 m or slow passes. Weight 0.4 had failed before the training; 0.2 chosen after that. End of reward tuning on the rectangle |
| tasks/ee_field_edge.md | 縁付近の配置を主条件とする評価と、2,048条件の最終評価 | gap tangent edge E1 E2 E3a E3b taken in sinking support outward alpha limit final evaluation 2048 starts Wilson observation LiDAR visibility outline unseen | 2027-01-01 | Final evaluation (30,720 motions, run once, starts now opened): all rules fixed beforehand were met. Touching the edge V8: grasp 96.1 %, normally taken in 88.3 (V4 94.6, V7 84.0), main measure 47.1 (V4 2.1, V7 45.6), never pushed off before the beam. Weak: thin objects taken outwards (sinking), exit behind (slow). One seed. The LiDAR below the board top still sees side, edge, underside and an object at the near edge: wrist camera not shown to be necessary; next: visibility study without training, not approved |
| tasks/ee_field_estimate.md | 真値と推定値の分離、観測誤差への感度、LiDARの見え方 | s_true s_est estimate observation error sensitivity plan generation localisation accuracy LiDAR mount optical axis blind cone camera C270 visibility Cramer-Rao | 2027-01-01 | No training, no physics. Errors act through the curve, not through the network (B about 0). Needed (95 %): object 2 mm (5 mm: +2.8 points touched early; 10 mm: grasp -0.6), board height +-5 mm (10 mm too low: hits the board in half of the cases), outline 100 mm is enough. LiDAR axis points forwards and UP 45 deg, 0.511 m: blind straight ahead above 7 deg. Best possible 4.6 mm after 2.2 s from the front with the base turned 45 deg, nothing from behind |
| tasks/ee_field_need.md | 必要な認識精度の再整理、誤差つきの物理確認 | requirement accuracy direction travel lateral P1 P2 P3 contact before beam pushed board height margin LiDAR bound camera view physics 1536 | 2027-01-02 | V8, E1. Errors along the travel do not matter (15 mm in physics, 30 mm in geometry), across it they do. Across, 95 %: 10 mm for the grasp, about 4 mm without pushing, about 2 mm without contact before the beam. Of the motions that touched before the beam 90 to 100 % still grasped. Board believed 5 mm too low: grasp -6.2 (touches the board), 10 mm too high: -0.4; so add 5 mm |
| tasks/ee_field_rl.md | 把持可能領域に基づくEE軌道生成 V0・V1・V2 | alpha travel yaw aim pitch speed new gripper action mask field reward held flicker lanes | 2027-01-01 | Implemented and checked without training: V1 grasps as often as V0 (99 % of the motions run), +10 points without a stop, median 0.72 instead of 0.43 m/s; the field reward of V2 changes nothing (0.1 % of the motions pay); verified before the training: 400 Hz physics and 1 m between the environments misjudge no hold and grasp like 1000 Hz; training f1 done (25 updates each, one seed): V1 grasps as often (95.3 against 93.8 %) at 1.30 instead of 0.69 m/s, but crosses the board more (+13 points), goes around less, brakes hard within 1 s after the grasp, and the whole-body motions are not more often found (25.0 against 32.0 %, not significant). Why (no training): the braking is in the plan, behind the board, a piece twice as long in time as needed; the crossing comes from alpha; an object at the edge (E1, E2) keeps the grasps, shortens the entry by 8 cm, does not cure braking or short cuts |
| tasks/ee_stage15_plan.md | 第15段階の計画 | stage 15 plan reward F1 whole body S0 S1 S2 S3 | 2026-12-29 | Depth cost replaced by lack of whole-body poses (threshold 0.10, weight 10); checked on 1,666 saved motions; S0 / S1 trained 8M each, three seeds from the same R3: whole body found 73.6 -> 79.9 % (R3 76.0), motions without stop not better than R3; slower only while the fingers close, approach reward charges moving on then |
| tasks/ee_stage16_plan.md | 第16段階の計画と結果 | stage 16 S1b approach reward momentum potential shaping speed at hold | 2026-12-29 | Approach reward frozen at the beam, momentum bonus known 0.5 s after the hold (potential, sum 0): speed at the hold 0.24 -> 0.32 m/s, whole body and non-stop at 0.2 m/s 24 -> 41 % (R3), whole-body share back to R3 (76 %, S1 82 %); one seed |
| tasks/ee_stage17_plan.md | 第17段階の計画と結果 | stage 17 S2 look ahead leaving plan potential F1 prediction | 2026-12-29 | Cost of F1 along the plan the policy made (not trained): AUC 0.84 for contacts after the hold about 1 s before it, but the leaving section is dropped at the hold (21 cm off after 0.5 s, direction 42-55 deg); check failed, S3 next |
| tasks/ee_stage18_plan.md | 第18段階の計画と結果 | stage 18 S3a leaving plan kept after the hold structure C2 | 2026-12-29 | The leaving section of the grasp plan goes on after the hold (no learning): plan against motion 21 -> 6 cm, rank correlation 0.60 -> 0.91, no jumps; whole body 74 -> 49 % with the policy not adapted, 63 % with the leaving exchanged for the least cost of F1. Trained 8 M from R3: whole body 53 % (S1b 76 %), non-stop 0.2 m/s 43 %; leaving hardly learned, plan too short (0.73 s) |
| tasks/performance_v25.md | v25独立性能調査 | runtime performance | — | C2 prototype and CPU equivalence validated |
| tasks/v24.md | v24作業仕様 | v24 | 2026-12-13 | current |
| tasks/v25.md | v25 作業仕様 | observation, geometric diagnostics, CPU validation | — | CPU validation complete |
| tasks/v26.md | v26 旋回優先Safety Filter | v26 safety experiments | — | CPU validation |
| tasks/v27.md | v27 時間相関・複数時間スケール探索 | v27 exploration | — | CPU validation complete |
| tasks/v28.md | v28 内発的報酬探索 | v28 exploration | — | CPU validation complete |
| tasks/v29.md | v29 台車運動補償を含むEE行動空間 | task-space action experiment | — | CPU comparison complete, GPU held |
| tasks/v30.md | v30 実現可能なEE行動空間とC2認証 | task-space action feasibility | — | CPU physical validation complete, GPU held |
| tasks/v31.md | v31 既存関節角度行動・学習予算と成功経験定着 | learning-budget and rare-event retention | — | CPU integration complete, GPU awaits approval |
