# 付録C　設定値と一覧

観測52個の一覧は[第5章](05_observation.md)の表5.1、行動37個は[第6章](06_actor.md)の番号の表、報酬の項は[第10章](10_reward.md)の表10.1、評価指標は[第16章](16_evaluation.md)の表16.2にあります。ここでは残りの設定値をまとめます。

**表C.1　軌道**

| 名前 | 値 | 場所 |
|---|---|---|
| αの範囲 | ±50° | [`ee_field_rl/config.py:20`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/config.py#L20) |
| 横の狙い／補正 | 42 mm × sin α ／ ±10 mm | 同上 |
| 前後のずれ | ±15 mm | [`ee_field_rl/trajectory.py:75`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/trajectory.py#L75) |
| 把持の速さ | 0.2〜1.5 m/s、0.9 $v_{\max}$ 以下 | 同上 |
| 把持のPitch | 0〜30° | 同上 |
| 天板との隙間 | 3〜20 mm | 同上 |
| 出口の高さ | 天板から0.12〜0.45 m | [`ee_field_rl/trajectory.py:88`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/trajectory.py#L88) |
| 経由点の距離／高さ | 0.3〜2 m ／ 天板から0.06〜0.45 m | [`ee_geometry_rl/trajectory.py:89`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_geometry_rl/trajectory.py#L89) |
| 接近の時間のゆとり | 1〜1.3倍 | 同上 |
| Pitchを止める時間 | 前 0.05 s＋40 mm/v、後 0.25 s＋30 mm/v | [`ee_field_rl/config.py:35`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/config.py#L35) |
| 制限（水平／上下／Yaw／Pitch） | 表9.1 | [`ee_motion/motion.py:15`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/motion.py#L15) |
| 時間の倍率 | 0.5、0.6、0.7、0.8、0.9、1、1.1、1.2、1.35、1.5、1.7、2、2.4、3、4、6 | [`ee_motion/motion.py:57`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/motion.py#L57) |
| 最長の動作 | 16 s | [`ee_geometry_rl/config.py:6`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_geometry_rl/config.py#L6) |

**表C.2　ネットワークと学習**

| 名前 | 値 |
|---|---|
| Actor | 52 → 256 → 256、LayerNorm＋SiLU、119,999個の重み |
| 標準偏差 | 初期値0.5、範囲0.05〜1。条件によらない |
| 条件×本数 | 512×8 |
| ラウンド | 25 |
| 学習率、最適化 | $3\times10^{-4}$ 、Adam |
| 更新 | 1,024本ずつ、最大20周 |
| ε | 0.2 |
| KLの停止／縮小 | 0.1／0.15 |
| エントロピーの係数 | 0.02（経由点数）、0.001（37個の数） |
| 勾配の長さの上限 | 1 |
| 乱数の種 | 0 |

**表C.3　報酬の重み**（[`ee_geometry_rl/config.py:25`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_geometry_rl/config.py#L25)、近道だけ [`ee_field_rl/config.py:34`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/config.py#L34)）

| 項 | 重み | 半分になる値 |
|---|---|---|
| 把持 | 1.1 | — |
| 最低速度 | 0.5 | 0.5 m/sで満点 |
| 後端 | 0.4 | 1 s |
| 近道・過剰進入 | 0.2 | 0.3 m |
| 後退 | 0.1 | 0.5 m |
| 並進ジャーク | 0.1 | 50 m²/s⁵ |
| Yaw・Pitchのジャーク | 0.05 | 25 rad²/s⁵ |
| 時間 | 0.01／s | — |
| 机との接触 | 0.3 | — |
| IR前に押した | 0.2 | — |
| 不成立 | −1.51 | — |

**表C.4　物理とグリッパ**

| 名前 | 値 |
|---|---|
| 物理／制御 | 400 Hz／100 Hz |
| 環境の間隔 | 1 m |
| 閉鎖速度（指1本の指令） | 0.40 m/s |
| IRから指令までの遅れ | 1刻み（10 ms） |
| 保持の条件 | 指の間にある、滑り0.1 m/s未満、両指0.3 N超 |
| 摩擦係数 | 0.8 |

**表C.5　センサ補正**（値はすべて仮定または設計値）

| 名前 | 値 |
|---|---|
| 補正の時刻 | 把持の1.0秒前、0.5秒前 |
| 横の上限 | 40、20 mm |
| 高さの上限 | 30、15 mm |
| 天板の余裕 | 5 mm |
| LiDARの点のばらつき | 距離2 cm、角度0.15° |
| LiDAR／画像の遅れ | 50 ms／50 ms |
| カメラ | 1280×720、30 Hz、焦点距離1410.6 px |
| カメラの誤差（95 %） | 検出3 px、角度0.3°、位置2 mm、焦点距離0.5 %、時刻5 ms |
