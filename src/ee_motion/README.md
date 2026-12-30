# ee_motion：Pitchを含む一体の軌道（接近・把持・離脱）

学習前の検証と、軌道の評価器（段階1・1b、基準に届かず終了）。強化学習は短い確認（10回の更新）と本学習1回（397,312本、seed 0、目標は未達）、種類別の学習とFlowの学習（各200,704本、seed 0）を実行した。計画・基準・結果は `knowledge/tasks/ee_motion_plan.md`、学習方式の設計は `knowledge/tasks/ee_learning_design.md`。

| ファイル | 役割 |
|---|---|
| `pose.py` | 姿勢の定義（x, y, z, yaw, pitch、roll用の場所） |
| `motion.py` | 1つの行動（37個の数）→ 1本の曲線。加速度まで連続、再計画しても同じ曲線 |
| `sim5.py` `asset.py` | Pitch関節付きグリッパのPhysX。Yawの±360度の折り返しはここで処理 |
| `judge5.py` | 全方式に共通の物理判定（厳密な成功を含む） |
| `grasp.py` | Pitch・速度ごとの把持試験 |
| `whole.py` `pitch_path.py` | 全身の探索（Pitchの許容を変えた比較） |
| `reach5.py` | Pitch対応のF1と、その独立な検証 |
| `candidates.py` `evaluate5.py` | 候補の生成・物理・全身・比較 |
| `rank5.py` | OracleとTop-1、1環境での実時間 |
| `analysis5.py` | 部位×区間、不成立の原因 |
| `dataset5.py` | 学習用データ（`data/manifest.json`。本体はGit管理外） |
| `evaluator5.py` | 計画だけから結果を予測する評価器E1（特徴量）・E2（時系列）。データ、学習、方式の選択 |
| `stage1.py` | 新しい128条件での最終評価、乱数256本からの選択、1環境の時間 |
| `diagnose5.py` | 評価器が外す原因、混合の影響、ランキング学習の比較 |
| `chain5.py` | 全身姿勢の標本の間を移れるかの軽量な近似（保証なし） |
| `improve5.py` | 段階1b：時刻別ラベルと遷移の入力の比較 |
| `online5.py` | 重複計算をなくした1回の判断と、その時間 |
| `actor5.py` | 1つの軌道を1行動とする方策（経由点数×混合ガウス）とPPOの更新。`tests/test_actor.py` |
| `train5.py` | 開始条件、報酬の検証、短い学習（最大10回の更新）、固定128条件での評価 |
| `main5.py` `main5.sh` | 本学習、途中の評価と停止、方向別・多様性・予測と実際の集計（`summary`）、1環境の時間 |
| `flow5.py` | 混合ガウスを基底とする条件付きFlow（`actor5.py` の `Flow`）の学習前の検証。学習後の分析（`apart`：相関と幅の寄与、`reaches`：全身の報酬が学習に届くか、`times`、`summary`）。学習は `SPLIT_RUN=flow bash split5.sh LOGDIR` |
| `split5.py` `split5.sh` | 経由点の数ごとに学習データを確保する学習（49回の更新）と、軌道・選択を分けた評価。`check`：更新の方法を物理なしで比べる（保存した行動と報酬から学習を再現） |
| `reward5.py` | 全身の報酬の入れ方の比較。保存済みの軌道だけを使い、学習・物理・新しい探索なし（設計書27・28章） |
| `retreat5.py` | EEの後退（向きに対して後ろへ動くこと）の量と、禁止した場合の影響。保存済みの軌道だけ（設計書30・31章） |
| `film5.py` | 動画。`ee` はPhysX、`whole` は運動学の再生（制御・動力学なし） |

S1b64・S3a64（`candidates.py old64`）は実装のみで未実行。IsaacSimを使う `phys`・`ee`・`grasp` は、他のGPU計算と同時に動かさない。
