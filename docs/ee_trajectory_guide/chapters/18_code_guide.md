# 第18章　コードを読むためのガイド

本書のリンクはすべて、コミット `efd3e81c` のGitHubの行に固定しています。その後コードが変わっても、リンク先は本書の説明と一致します。

## 18.1 ディレクトリ

**表18.1　V8が使うもの**（`src/` の下）

| ディレクトリ | V8での役割 |
|---|---|
| `ee_field_rl/` | 本体。設定、軌道、報酬、学習、評価、センサ補正 |
| `ee_geometry_rl/` | 土台。37個の数の番号、把持点で切る曲線、Pitch、幾何の費用、報酬の重み |
| `ee_motion/` | 土台。5次曲線、Actor、PPO、物理の実行、判定 |
| `ee_grasp_field/` | グリッパのクランクのモデル、把持可能領域の探索 |
| `ee_trajectory_isaac/` | 土台。Isaac Simの環境、グリッパの制御、IR |

**使わないもの**：`ee_reachability/`、`ee_whole_body/`（全身の探索と追従）、`ee_trajectory_rl/`、`ee_trajectory_far/`、`ee_trajectory_generator/`（以前の方式。一部の部品は上から読み込まれる）、`lidar_static/`（測定プログラム、保留中）。

## 18.2 読む順番

1. [`ee_field_rl/config.py:20`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/config.py#L20)：何が設定できるか。
2. `plans`　[`ee_field_rl/trajectory.py:186`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/trajectory.py#L186)：行動から軌道へ。本体は約200行。
3. `build`　[`ee_motion/motion.py:121`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/motion.py#L121)：曲線と時間。
4. `observe`　[`ee_motion/actor5.py:39`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L39)、`Mixture`　[`ee_motion/actor5.py:57`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L57)、`update`　[`ee_motion/actor5.py:154`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L154)：方策と学習。
5. `reward`　[`ee_field_rl/reward.py:11`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/reward.py#L11) → `reward`　[`ee_geometry_rl/reward.py:10`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_geometry_rl/reward.py#L10)：報酬。
6. `learn`　[`ee_field_rl/train.py:206`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/train.py#L206)：全体のループ。

## 18.3 主な関数とテンソルの形

$N$ は動作の本数（学習4,096、評価は任意）、 $L$ は刻みの数です。

**表18.2　主な関数と入出力**

| 関数 | 入力 | 出力 |
|---|---|---|
| `observe`　[`ee_motion/actor5.py:39`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L39) | 開始条件 `s`（辞書） | `[N, 52]` |
| `dist`　[`ee_motion/actor5.py:124`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L124) | `[N, 52]` | 経由点数の確率 `[N, 3]`、平均、標準偏差 |
| `plans`　[`ee_field_rl/trajectory.py:186`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/trajectory.py#L186) | `s`、`kind [N]`、`x [N, 37]`、`f`（設定） | 計画の辞書（表18.3） |
| `quintic`　[`ee_motion/motion.py:20`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/motion.py#L20) | 両端の位置・速度・加速度、`T` | 係数 `[…, 6]` |
| `build`　[`ee_motion/motion.py:121`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/motion.py#L121) | 節点 `P, V [N, K, 5]`、始点の加速度、制限、ゆとり | `Motion`（係数、時間、成立） |
| `costs`　[`ee_geometry_rl/geometry.py:31`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_geometry_rl/geometry.py#L31) | 計画、`s` | 後端・後退などの費用 `[N]` |
| `measure`　[`ee_field_rl/shortcut.py:19`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/shortcut.py#L19) | 計画、輪郭、`s` | 節約・過剰進入 `[N]` |
| `judge`　[`ee_motion/judge5.py:28`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/judge5.py#L28) | 物理の記録、`s` | 把持、IR・保持の時刻など `[N]` |
| `advantage`　[`ee_motion/actor5.py:149`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L149) | 報酬 `[512, 8]` | Advantage `[512, 8]` |
| `update`　[`ee_motion/actor5.py:154`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L154) | 方策、観測、行動、Advantage | 更新の統計（方策は書き換わる） |

**表18.3　計画の辞書の主なキー**

| キー | 形 | 内容 |
|---|---|---|
| `R[0]`〜`R[3]` | `[N, L, 5]` | 位置・速度・加速度・ジャーク。 $x,y,z$ [m]、Yaw、Pitch [rad]。最初の行は0.01秒後 |
| `ticks` | `[N]` | 有効な刻みの数 |
| `tg` | `[N]` | 把持の予定時刻 [s] |
| `grasp` | `[N, 5]` | 把持の姿勢 |
| `alpha` | `[N]` | α [rad] |
| `fine` | `[N]` | 成立したか。偽なら実行しない |

**表18.4　開始条件 `s` の主なキー**

| キー | 形 | 内容 |
|---|---|---|
| `p0`、`v0`、`a0` | `[N, 4]` | 開始の $x,y,z$ 、Yawと、その速度・加速度 |
| `obj` | `[N, 3]` | 対象物の中心 |
| `d`、`h`、`m` | `[N]` | 直径、高さ [m]、質量 [kg] |
| `centre`、`tyaw`、`half` | `[N, 2]`、`[N]`、`[N, 2]` | 机の中心、向き、半分の辺 |
| `top`、`thick` | `[N]` | 天板の上面の高さ、厚さ |
| `region` | `[N, 2]` | 出口 |
| `v_max` | `[N]` | 最高速度 |

## 18.4 学習済みモデルを読み込んで使う

`src/` で、`env/isaaclab_venv` のPythonを使います。シミュレータは不要です。

```python
from ee_field_rl import estimate as ES

actor, form = ES.load()                # n3_V8_u25.pt（採用したV8）
s = ES.scene('E1')                     # 最終評価の2,048条件、縁に正接の配置
P = ES.planned(actor, form, s, s)      # 観測 → 代表の行動 → 軌道
i = 1936
print(P['kind'][i], P['tg'][i], P['fine'][i])
print(P['R'][0][i, :5])                # 最初の5刻みの x, y, z, Yaw, Pitch
```

`planned` の3番目の引数は「方策に教える推定値」、4番目は「軌道を作る基準」です。誤差の影響を調べるときは、別々の値を渡します。

本書の計算を再現するには、次を実行します。

```
cd docs/ee_trajectory_guide/scripts
python trace.py            # 第14章の数値
python checks.py           # 本書の式とコードの照合
```

モデルはGit管理外です。保存場所は `knowledge/data_inventory.md` の一覧にあります。

## 18.5 コマンド

```
cd src
# 単体試験（シミュレータなし）
python -m ee_field_rl.tests.test_all
# 学習（承認が必要。GPUを約1時間占有）
APPROVED=1 bash ee_field_rl/next.sh n3 LOGDIR V8
# 最終評価（実施済み。同じファイルがあれば再実行しない）
OPEN_RESERVED=yes bash ee_field_rl/final.sh
# センサ補正の計算（学習・物理なし）
python -m ee_field_rl.loop study 0
python -m ee_field_rl.height study
```

> 新しい学習をするときは、実行名（`n3`）を必ず変えてください。同じ名前の結果があると停止するか、続きから再開します。

## 18.6 変えたいとき、どこを見るか

**表18.5　変更するものと場所**

| 変えたいもの | 場所 | 再学習 | 注意 |
|---|---|---|---|
| 把持の速さの範囲 | [`ee_field_rl/config.py:20`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/config.py#L20) の `FAST` | 必要 | 1.5 m/sを超える把持は探索で成功率が低い |
| Pitchの範囲 | 同 `PITCH` | 必要 | 高さの表（`low`）も同じ範囲で作られる |
| αの範囲、狙い | 同 `ALPHA`、`AIM`、`ACROSS` | 必要 | 50°を超えると許容幅がほぼない |
| 経由点の数の上限 | [`ee_motion/actor5.py:23`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L23)、[`ee_field_rl/trajectory.py:27`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/trajectory.py#L27) | 必要 | Actorの出力の数と番号がすべて変わる |
| 報酬の重み | [`ee_geometry_rl/config.py:25`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_geometry_rl/config.py#L25) | 必要 | 以前の版と共有。**値を書き換えず**、`VARIANTS` に新しい設定を足す |
| 近道の重み | [`ee_field_rl/config.py:34`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/config.py#L34) の `short` | 必要 | |
| 運動の制限 | [`ee_motion/motion.py:15`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/motion.py#L15) | 推奨 | 推論だけでも変えられるが、不成立が増える |
| 最高速度 | 開始条件の `v_max` | 不要 | 観測に含まれる。学習した範囲内で |
| 机の形 | [`ee_field_rl/outline.py:24`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/outline.py#L24) | 必要 | 観測の16方向の距離は今は矩形の式。任意の輪郭は幾何だけ対応済み |
| 観測 | [`ee_motion/actor5.py:39`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L39) | 必要 | 52個の順番はモデルに固定。変えると既存のモデルは使えない |
| グリッパの形・閉鎖 | [`ee_grasp_field/crank.py`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_grasp_field/crank.py)、[`ee_field_rl/config.py:9`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/config.py#L9) | 推奨 | 把持可能領域の探索からやり直すのが望ましい |
| センサの誤差 | [`ee_field_rl/drive.py:37`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/drive.py#L37)、[`ee_field_rl/loop.py:37`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/loop.py#L37)、[`ee_field_rl/height.py:36`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/height.py#L36) | 不要 | 測定値への差し替え方は `knowledge/tasks/ee_v8_interface.md` |
| 補正の時刻・上限 | [`ee_field_rl/loop.py:33`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/loop.py#L33) | 不要 | ジャークの余裕を確認 |

既存のモデルと結果を残すため、設定は**上書きせず、新しい名前で追加**してください。

## 18.7 コードと資料の食い違い

本書を書くときに見つけた、コードの動作と説明文の違いです。**コードを正**として本書を書きました。研究コードは変更していません。

**表18.6　説明文とコードの違い**

| 場所 | 書いてあること | 実際 |
|---|---|---|
| `knowledge/tasks/ee_grasp_field.md` の見出し部 | 大規模探索は承認待ち | 完了している（213万試行）。見出しは本書の作成時に訂正した |
| 同 格子試験の狙い | $45\sin\alpha$ mm | V8は $42\sin\alpha$ mm。別の段階の値 |
| `ee_field_rl/config.py` の冒頭の説明 | V0・V1・V2の説明だけ | 実際にはV8まで定義されている |
| `ee_field_rl/reward.py` の冒頭の説明 | g2の報酬から変えていない | V4以降は速度の区間、V8は近道の費用が違う |
| `ee_geometry_rl/trajectory.py` の説明 | 進行方向＝Yaw | V1以降は `ee_field_rl/trajectory.py` で $\alpha$ だけ違う |
| `ee_motion/actor5.py` の `to_plan`、`ANGLES` | 27番も1周する角度 | V8は使わない。使うのは `ee_geometry_rl/trajectory.py` の `to_plan`（1、9、17、33番） |
| 報酬の記録の `deep` | 奥へ入った時間の費用 | V8では近道・過剰進入の費用 |
| 学習記録の `crossing` | 机上の横断 | 以前の版の指標。V8の採否には使っていない |
| `config.py` の `EVALUATION` の `main` | 把持＋非停止＋全身 | 最終評価の主評価は式 (16.2) |
| `Mixture`（混合）というクラス名 | 混合ガウス | V8では山が1つなので、ただのガウス分布 |

## 18.8 要点

- V8は5つのディレクトリにまたがる。本体は `ee_field_rl`、数学の土台は `ee_motion`。
- 変更は `config.py` の `VARIANTS` に新しい名前を足すことから始める。
- 行動や観測の意味を変えると、学習済みのV8は使えなくなる。

## 18.9 演習

1. 最高速度1.0 m/sの条件で、学習なしにV8の軌道を作るには、どの値を変えてどの関数を呼べばよいか。
2. `plans` の戻り値で、0.50秒の時点の手先の $x$ 座標はどこにあるか。
3. 「遠回り」を報酬に加えた版を作るとき、追加・変更するファイルと、変えてはいけないファイルを挙げよ。
