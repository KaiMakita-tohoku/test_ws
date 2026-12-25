# ee_trajectory_isaac

## 目的
実機のEE（グリッパ）だけを切り出し、既知の対象物座標・机形状・EEの運動状態から、把持と離脱の未来軌道（位置XYZ＋Yaw）を
強化学習方策がオンライン（10 Hz）で生成する。低Jerkで、机へ必要以上に進入しないこと。グリッパはIR検出で自動的に閉じる。
仕様：2026-12-25 ユーザー指示「EE単体の学習ベースオンライン把持軌道生成の実装」。

## 守ること
- 軌道生成の主体は方策。把持Yaw・時間・離脱先を解析的に選ばない。MPC・最適化・経路探索を使わない。
- 制約処理は区間時間の引き延ばしだけ（`trajectory.Planner.stretch`）。把持点・Yaw・離脱先は変えない。サンプルごとの切り詰めをしない。
- `evaluate.py` の scripted 動作は診断と報酬検証だけに使う。教師・観測・フォールバックにしない。
- 真値（対象物の位置、接触、保持）を観測・報酬・終了判定に入れない。使ってよいのは仮想IRセンサの生成と評価だけ（`test_observation_has_no_simulator_truth`）。
- IRの反応や指の閉鎖完了を把持成功と呼ばない。Geometricモードの成功を物理的な把持成功と呼ばない。Oracle MapをLiDARと呼ばない。
- 対象物をグリッパに固定しない（Physicsモード）。
- `src/urdf_zentai`、`src/ee_trajectory_rl`、`src/ee_trajectory_generator`、`~/isaacsim` は読むだけ。`results/` の既存の実験を上書きしない。
- 把持Yawの総当たり（`analyze.py yaw`）は診断専用。方策の実行に組み込まない。
- ベースライン（`scripted`、`scripted tuned`、`scripted brake`）を比較から外さず、方策と同じ離脱指定と運動制約を与える。
- 物理は200 Hz・反復16を維持する。下げると真の保持が崩れ、代理判定では気づけない。
- 数時間以上のGPU学習は、条件と予算を示して承認を得てから。

- 方式の比較は `compare.py`（同じ初期条件、対応のある差と信頼区間）で行う。話のばらつきと学習seedのばらつきを混同しない。
- Isaac Simは同時に1つだけ動かす（`sim.launch` の排他ロックを外さない）。並行起動は接触の抜けを起こしやすい。

## 高速化
環境ごとのPythonループ、学習中のCPU転送、描画をしない。すべて [N, ...] のtorch演算。学習は `num_envs=4096`、rollout 64（8192は1.6倍速いが、同じ時間での成績の優位は未確認）。

## 作業のしかた
- 起動方法・仕様・結果はREADME.md。設定は `config.py` に集約し、実行ごとに `config.json` を保存する。
- 変更後は `python tests/test_core.py` と `python tests/test_core.py physics`。
- ログ（`results/*/log.jsonl`、`results/*.log`）やソース全体を繰り返し読まず、必要な列・範囲だけを抽出する。
- 新しいファイルやレポートを増やさない。結果はREADMEの「結果」に追記する。

## 注意（既知の不具合）
- Isaac Sim 6.0.1 は起動時に物体と机の接触が抜けることがある（全環境のことも一部だけのこともある。`replicate_physics` のどちらでも起きた）。起動時の落下試験
  （`sim.PhysicsBackend._self_check`）が不合格ならプロセスを起動し直す。外さないこと。`sim_fault`（一度も接触せずに物体が落ちた話の数）が
  0.5%を超えたら原因を調べるまで結果を使わない。`phys_D1` のログは旧定義の誤検知（README「未解決事項」）。

## 進捗と未解決事項
README.md の「結果」「未解決事項」を参照。
