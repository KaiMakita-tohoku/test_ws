# EE単体の学習ベースオンライン把持軌道生成（Isaac Sim / Isaac Lab、IR自動閉鎖グリッパ）

Updated: 2026-12-25
Status: 環境構築・D0/D1の短時間学習・Physicsモード評価まで完了。追加の学習は承認待ち

ユーザー指示（2026-12-25、仕様書「EE単体の学習ベースオンライン把持軌道生成の実装」を貼付）。実装は `src/ee_trajectory_isaac`、環境は `env/isaaclab_venv`（git対象外）。
仕様・全結果・コマンドは `src/ee_trajectory_isaac/README.md`、作業規則は同 `AGENTS.md`。

## 所見（学習seed 0、Physics S5、1024話、平均行動）

Source: src/ee_trajectory_isaac/results/eval_physics.json

- 真の成功率：D0 97.6%、D1 88.8%、D0（Physicsで直接）96.2%、学習なしの直進動作 97.1%、行動0は0%。把持は接触と摩擦だけによる。
- D0は学習が成立したが、学習なしの直進動作に対する優位は示せていない（∫Jerk² 4.86 対 4.63、過剰進入1 mm超 19.6% 対 4.6%）。
- D1はGeometricのS3をほとんど経験せずPhysicsへ移ったため、D0との優劣は判断できない。
- 机との接触の約半分を代理判定が見逃す（51件中25件だけ検出）。参照位置で判定すれば49件。未修正。
- Geometricで学習しただけの方策は、Physics S5で72.5%（D0）、11.2%（D1）。S5は学習時に未経験の条件で、モード差と条件差は分離していない。

## 限界

1 seed。グリッパの速度・力・摩擦は暫定値。Oracle Map（LiDARではない）。台車・アームなし。実機未検証。
