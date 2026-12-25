# EE単体の学習ベースオンライン把持軌道生成（Isaac Sim / Isaac Lab、IR自動閉鎖グリッパ）

Updated: 2026-12-25
Status: 第2段階（判定・Jerk・制約の検証、T0〜T6、D0/D0.5/D1各5M）まで完了。長時間・複数seedの本学習は承認待ち

ユーザー指示（2026-12-25、仕様書「EE単体の学習ベースオンライン把持軌道生成の実装」を貼付）。実装は `src/ee_trajectory_isaac`、環境は `env/isaaclab_venv`（git対象外）。
仕様・全結果・コマンドは `src/ee_trajectory_isaac/README.md`、作業規則は同 `AGENTS.md`。

## 第1段階の所見（学習seed 0、Physics S5、1024話、平均行動）

Source: src/ee_trajectory_isaac/results/eval_physics.json

- 真の成功率：D0 97.6%、D1 88.8%、D0（Physicsで直接）96.2%、学習なしの直進動作 97.1%、行動0は0%。把持は接触と摩擦だけによる。
- D0は学習が成立したが、学習なしの直進動作に対する優位は示せていない（∫Jerk² 4.86 対 4.63、過剰進入1 mm超 19.6% 対 4.6%）。
- D1はGeometricのS3をほとんど経験せずPhysicsへ移ったため、D0との優劣は判断できない。
- 机との接触の約半分を代理判定が見逃す（51件中25件だけ検出）。第2段階で参照位置の判定に変更（49件）。
- Geometricで学習しただけの方策は、Physics S5で72.5%（D0）、11.2%（D1）。S5は学習時に未経験の条件で、モード差と条件差は分離していない。

## 第2段階の所見（2026-12-25、学習seed 0、各5.24M、T0〜T6は各1024話）

Source: src/ee_trajectory_isaac/results/stage2/tasks_T4_T6.json

- 「停止してから直進」が離脱領域つきのT4・T5で100%成功する。成功率では学習の価値を示せず、比較はJerk・過剰進入・時間の兼ね合いで行う。
- T5の真の成功率／過剰進入1 mm超／∫Jerk²：停止→直進 100%／5.2%／11.4、調整済み直進 98.7%／56.6%／7.8、直進 91.4%／19.4%／7.1、D0.5 90.9%／3.2%／7.7、D0 69.5%／17.1%／8.5、D1 4.3%。学習は途中で、優劣は判断できない。
- 学習方策の失敗の大半は、IRに入る前に対象物を突くこと。対象物の移動を観測できず、復帰しない。

Source: src/ee_trajectory_isaac/results/stage2/heat.json

- 直進が弱いのは0.4〜0.5 m/sで横向き（30〜90°）の初期速度（80〜86%）。第1段階のD0は同じ条件で95〜100%。学習の余地がある条件はここ。

Source: src/ee_trajectory_isaac/results/stage2/yaw.json

- 把持Yawは対象物方向が平均で最良（±25°で0.5〜6ポイント低下）。最良のYawは初期Yaw誤差・横方向速度・辺の向きで変わるが、選び直して成功率が上がるのはT5だけ（94.3%→96.5〜97.3%）。EE単体では離脱領域の指定だけではYawの選択は難しくならない。

Source: src/ee_trajectory_isaac/results/stage2/grasp.json

- 代理保持（−6〜+10 mm）：独立テスト8,192件で保持の99.9%を検出、終了時の誤検出0件。第1段階の「落下の見逃し」はラベルの誤り。

Source: src/ee_trajectory_isaac/results/stage2/jerk_contact.json

- 実測Jerk（Savitzky–Golay 0.25 s）：自由運動の誤差約1%。接触中は並進RMSだけ使える（差7%以内）。瞬時値とYawは使えない。

Source: src/ee_trajectory_isaac/results/stage2/speed.jsonl

- ソルバー反復16→8で真の成功が98%→87%に落ちるが、代理判定では見えない。200 Hz・反復16を維持し、速度は8192環境（15.4k step/s、4096の1.6倍）で稼ぐ。

Source: src/ee_trajectory_isaac/results/sim_events.jsonl

- 起動時に物体と机の接触が抜ける不具合は54回中3回。一部の環境だけのこともある。同じseedで再起動すると合格。原因は未特定で、起動時の落下試験で検出する。

## 限界

1 seed。グリッパの速度・力・摩擦は暫定値。Oracle Map（LiDARではない）。台車・アームなし。実機未検証。
