# 第2章　最終手法V8の全体構成

この章では、V8の処理を入力から出力まで一望します。細部は後の章で扱うので、ここでは「どの部分が学習で、どの部分が数式か」を掴んでください。

## 2.1 1枚で見るV8

![図2.1　V8の全体。左の列は推論と学習に共通、右の点線の中は学習時だけの処理](../figures/f02_overview.svg)

*図2.1　V8の全体。左の列は推論と学習に共通、右の点線の中は学習時だけの処理*

左の列を上から読みます。

1. **開始条件**：手先の状態、机、対象物、出口、最高速度。
2. **観測ベクトル**：それらを52個の数にまとめる（[第5章](05_observation.md)）。
3. **Actor**：52個の数を受け取るニューラルネットワーク（[第6章](06_actor.md)）。学習で変わるのは、この中の重み119,999個だけです。
4. **確率分布**：経由点の数を選ぶ確率と、37個の数のガウス分布。
5. **行動の決定**：学習中は分布から乱数で引き、推論では最も確からしい値を使う。
6. **軌道パラメータ**：37個の数を、角度・距離・速度など意味のある量に変える（[第8章](08_action_to_path.md)）。
7. **節点**：開始・（経由点）・把持・出口で満たすべき位置と速度。
8. **5次スプライン**：節点を滑らかに結び、速度・加速度・ジャークの制限を守る時間を決める（[第9章](09_spline.md)）。
9. **EE軌道**：100 Hzの時系列。
10. **IRによる閉鎖**：軌道とは独立に、グリッパが自分で閉じる（[第4章](04_physics.md)）。

青い箱が**学習で決まる部分**、灰色の箱が**幾何・数式・規則で決まる部分**、橙の箱が物理です。灰色の部分は学習で変わりません。

> **直感**　Actorは「旅程の要点（どの向きで、どの速さで取り、どの向きで去るか）」だけを決める人です。要点から実際の道順と時刻表を作るのは、決まった計算式です。

## 2.2 学習のときの流れ

![図2.2　学習1回分（1ラウンド）の流れ](../figures/f02_training.svg)

*図2.2　学習1回分（1ラウンド）の流れ*

学習では、512個の開始条件それぞれについて8本、合計4,096本の動作を引き、全部を物理シミュレーションで最後まで実行します。動作1本につき報酬が1つ決まり、**同じ条件のほかの7本の平均より良かったか**を学習信号にします（[第12章](12_eight.md)）。この「4,096本の収集と、それを使った更新」を本書では**1ラウンド**と呼び、V8は25ラウンド、合計102,400本で学習を終えました。

## 2.3 推論のときの流れ

![図2.3　推論の流れ。乱数も物理シミュレーションも使わない](../figures/f02_inference.svg)

*図2.3　推論の流れ。乱数も物理シミュレーションも使わない*

推論では乱数を使いません。経由点の数は確率が最大のもの、37個の数は平均値を使うので、同じ入力なら同じ軌道になります。この選び方を本書では**代表の行動**と呼びます。

> 最終評価の2,048条件では、代表の行動の経由点数は**すべて0個**でした。1個・2個の経由点は学習中の探索では選ばれましたが、学習が進むほど使われなくなりました（図13.3）。

## 2.4 後から加えたセンサ補正

![図2.4　V8の後に加えたセンサ補正の構成。緑がV8にない部分](../figures/f02_correction.svg)

*図2.4　V8の後に加えたセンサ補正の構成。緑がV8にない部分*

V8は、与えられた机と対象物の位置が正しいものとして軌道を作ります。実機では測定誤差があるので、把持の1.0秒前と0.5秒前に位置と高さを測り直し、**V8の軌道に小さなずれを足す**機能を別に作りました（[第17章](17_correction.md)）。

**表2.1　2つの系統の区別**

| | V8本体 | センサ補正 |
|---|---|---|
| 主なファイル | `config.py` `policy.py` `trajectory.py` `reward.py` `train.py` `final.py` | `estimate.py` `need.py` `lidar.py` `drive.py` `wrist.py` `loop.py` `height.py` |
| V8の重みを変えるか | 学習で決めた | 変えない |
| 正式評価（第16章） | 含まれる | **含まれない** |
| 確かさ | 物理シミュレーション30,720試行 | 一部は物理1,024本、高さの補正は幾何の計算だけ |

どちらも実機では確認していません。

## 2.5 ファイルの関係

![図2.5　主なファイル。4つのディレクトリにまたがる](../figures/f02_files.svg)

*図2.5　主なファイル。4つのディレクトリにまたがる*

V8は `ee_field_rl` だけでは動きません。研究の段階を追って作ったため、土台の部品が前の段階のディレクトリにあります。

**表2.2　学習コマンドから呼ばれる順**

| 順 | 処理 | 場所 |
|---|---|---|
| 1 | 学習のループ | [`ee_field_rl/train.py:206`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/train.py#L206) |
| 2 | 対象物の配置を振り分ける | [`ee_field_rl/place.py:52`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/place.py#L52) |
| 3 | 観測を作る | [`ee_motion/actor5.py:39`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L39) |
| 4 | 行動を引く | [`ee_field_rl/train.py:201`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/train.py#L201) |
| 5 | 軌道に変える | [`ee_field_rl/trajectory.py:186`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/trajectory.py#L186) |
| 6 | 幾何の費用 | [`ee_geometry_rl/geometry.py:31`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_geometry_rl/geometry.py#L31) |
| 7 | 物理を実行する | [`ee_field_rl/train.py:48`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/train.py#L48) |
| 8 | 把持・保持を判定する | [`ee_motion/judge5.py:33`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/judge5.py#L33) |
| 9 | 出口までの速度、近道 | [`ee_field_rl/leave.py:44`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/leave.py#L44)、[`ee_field_rl/shortcut.py:19`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/shortcut.py#L19) |
| 10 | 報酬 | [`ee_field_rl/reward.py:11`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/reward.py#L11) |
| 11 | Advantageと更新 | [`ee_motion/actor5.py:149`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L149)、[`ee_motion/actor5.py:154`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L154) |

実行したコマンドは次の2つです。

```
# 学習（V8の本学習 n3。実際には next.sh がこれを呼んだ）
python -m ee_field_rl.train main n3 V8 25
# 最終評価（未使用の2,048条件、V4・V7・V8）
OPEN_RESERVED=yes bash ee_field_rl/final.sh
```

## 2.6 V8の設定

V8の設定は1行に書かれています（[`ee_field_rl/config.py:34`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/config.py#L34)）。

**表2.3　V8の設定と意味**

| 設定 | 値 | 意味 | 章 |
|---|---|---|---|
| `form` | `FREE`（α、狙い、速度、Pitch、高さの範囲） | 行動をどの範囲の軌道に変えるか | 8 |
| `LEAVE` | `'single'` | 離脱は経由点なしの1本の曲線 | 8、9 |
| `field` | 0 | 把持可能領域の関数を報酬に**使わない** | 7 |
| `place` | E0 50 %、E1 10 %、E2 10 %、E3 30 % | 対象物と机の縁の距離の配分 | 4 |
| `flow` | `'exit'` | 最低速度を出口まで見る | 10 |
| `short` | 0.2 | 近道・過剰進入の費用の重み | 10 |
| `whole` | True | 近道の費用の修正版を使う | 10 |

## 2.7 要点

- 学習で決まるのはActorの重みだけ。軌道の作り方・制限・報酬は固定の数式。
- 学習は「4,096本を最後まで実行 → 1本に1つの報酬 → 更新」を25回。
- 推論は乱数なし。最終評価では全条件で経由点0個が選ばれた。
- センサ補正はV8と別の機能で、正式評価には入っていない。

## 2.8 演習

1. 次のうち、学習によって変わるものをすべて選べ：スプラインの係数の公式、Actorの重み、αの上限50°、代表の行動の値、加速度の上限。
2. V8の学習で物理シミュレーションを実行した動作は、合計で何本か。計画が制限を満たさなかった動作も数に含めてよい。
3. [`ee_field_rl/config.py:32`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/config.py#L32) と V8 の行を読み、V7とV8の違いを列挙せよ。
