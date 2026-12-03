# 車体軌道生成用の2次元環境

本書の環境モデルは**2次元運動学モデル**です。物理的な把持、転倒、接触力、滑り、加速度応答は再現しません。PPO・Gymnasium・Task 1の報酬・学習処理は、追加の [rl/README.md](rl/README.md) を参照してください。元の環境モデルはRL依存なしで使用できます。

URDF由来の寸法・リンク配置・5軸FK/IK・左右タイヤ形状を維持しています。URDF/STLを実行時に読み込む必要はありません。依存ライブラリは NumPy、描画時のみ Matplotlib です。

## ファイル構成

| ファイル | 役割 |
|---|---|
| `mobile_manipulator_2d.py` | 既存モデル、差動二輪積分、FK/IK、従来デモ・描画・再生操作。計算だけの利用時はMatplotlibを読み込まない |
| `manipulator_environment.py` | 独立した机・物体・ゴール、シーンJSON、SAT衝突判定、把持姿勢の可解性、描画なしの環境ステップ |
| `trajectory_tools.py` | 時刻付き軌道、CSV入出力、運動学検証、規則ベース生成、評価 |
| `trajectory_view.py` | シーン・軌道・把持可能領域のMatplotlib描画。計算モジュールからは読み込まない |
| `trajectory_environment.py` | シーン作成・生成・評価・領域計算・再生のCLI |
| `test_trajectory_environment.py` | 短い決定的な単体テスト |

以下のコマンドはワークスペースのルートから実行します。

## シーンを作成・変更する

```powershell
python reserch_test/trajectory_environment.py scene reserch_test/output/scene.json
```

生成されたJSON内の `table`、`object`、`goal` をそれぞれ変更できます。

- `pose: [x, y, yaw]` はワールド座標の**中心位置・姿勢**。m、rad。
- `size: [length, width]` は各物体のローカルX/Y方向の全寸法。m。
- `table.height` は天板高さ。`object.z` は把持目標点のワールド高さ。
- 把持目標点は既存モデルの `Gripper_Base_Link` 原点。指先や物体表面ではありません。
- `goal.pose` は車体の `base_link` の目標姿勢。`goal.size` は表示する目標領域。

Pythonでは `Scene`、`Table`、`GraspObject`、`Box2D` を構築します。データは不変なので、変更には `dataclasses.replace()` または新しいインスタンスを使います。

## 左右から通過する参照軌道を生成する

```powershell
python reserch_test/trajectory_environment.py generate --scene reserch_test/output/scene.json --side both --output reserch_test/output/passage.csv
```

`passage_left.csv` / `passage_right.csv` を作成します。

- `--side left/right`: 机のローカル+X方向を向いたときの左側（+Y）／右側（-Y）の通路。
- `--approach left/right/both`: 机のローカル-X端／+X端のどちらから進入するか。
- `--approach both --side both` では4通りを生成。ファイル名は例として `passage_left_from_right.csv`。
- `--initial-pose X Y YAW`: ワールド座標の開始車体姿勢。省略時は机の外側に設定。
- `--speed`、`--passage-speed`、`--turn-rate`、`--clearance`、`--dt` で速度・余裕・時間刻みを変更。

規則は「外側でその場旋回→直進→物体と同じ机ローカルXを低速通過→ゴール」。旋回中心は車軸中心です。車体と車軸の原点差も反映します。机の回転に対応します。到達可能性を仮定せず、物体付近を通過した結果を別途評価します。

生成後に机との衝突を検査し、衝突する配置では `PlanningError` を返します。任意の障害物配置で解を保証する大域経路計画器ではありません。右端から進入して右側のゴールに戻る設定では、通過後に机の外側を戻ります。必要に応じてゴールを反対側に変更してください。

### CSVデータ形式

1行目は `# {JSONメタデータ}`、2行目は次の列名です。

```text
t,x,y,yaw,v,omega
```

| 列 | 意味 |
|---|---|
| `t` | 開始からの時刻 [s]。0開始、厳密な昇順 |
| `x,y,yaw` | ワールド座標の `base_link` 姿勢 [m,m,rad]。Yawは折り返さない |
| `v` | 車軸中心での前進速度 [m/s]。負値は後退 |
| `omega` | 車体Yaw角速度 [rad/s] |

**行iの入力を区間 `[t_i, t_(i+1))` に一定保持**します。最終行の `v,omega` は0。最後の行は終端状態です。非等間隔の時刻にも対応します。メタデータにはスキーマ、単位、座標系、入力保持方式と生成時のシーンを保存します。

`Trajectory.validate_kinematics()` で各区間の入力を積分し、次の行の姿勢との整合を検証します。`sample(t)` は円弧運動を再積分するため、旋回中にXYを直線補間しません。将来の追従RLでは、参照姿勢・参照入力・実車体との差をこの形式から取得できます。

## 評価する（描画なし）

```powershell
python reserch_test/trajectory_environment.py evaluate reserch_test/output/passage_right.csv --output reserch_test/output/evaluation.json --dt 0.5
```

`--scene` 省略時はCSV内のシーンを使用します。`--height-world` と `--yaw-world` でワールド把持高さ・Yawを固定指定できます。省略時は物体の `z`・Yawを使います。

主な評価値:

- 衝突有無、接触部品名、最初の検出時刻。
- 車軸中心／アーム付け根から物体中心へのXY最小距離、各時刻の物体の車体相対XY座標。
- FK確認済み把持可能姿勢の滞在時間、IK不明時間、外側境界外の時間。
- 物体への最接近時の車体速度、把持可能時間内の平均速度。
- 所要時間、終端のゴール位置・Yaw誤差。

滞在時間・最接近時刻・通過速度は評価刻みに依存する推定値です。状態分類は各評価区間の左端で計算します。`--dt` を小さくすると時間分解能が上がります。`--ik-iterations` は**各初期値**の探索反復数です。減らすと計算は速くなりますが、不明判定が増えます。

### 衝突判定

車体本体と左右タイヤの凸輪郭をそれぞれ、机の回転矩形とSATで照合します。境界接触も衝突です。車輪回転によってタイヤ輪郭が不自然に回転しないよう、車軸方向から外形を計算します。

移動区間はデフォルトで並進20 mm以下・旋回0.03 rad以下に細分して検査します。端点だけを調べる方式より通り抜けを抑制しますが、**数学的に連続な衝突検出ではありません**。非常に薄い障害物・境界付近は取りこぼす可能性があります。`motion_collisions()` / `check_trajectory_collisions()` の解像度を変更できます。

天板のXY投影を高さにかかわらず固体障害物として扱う保守的モデルです。机の脚や天板下への進入、アームの衝突は扱いません。衝突しても接触力は発生しません。

## 把持可能領域を計算・表示する

```powershell
python reserch_test/trajectory_environment.py workspace --height 0.264 --yaw 0 --resolution 0.2 --output reserch_test/output/workspace.npz --plot reserch_test/output/workspace.png
```

`workspace` の高さ・Yawは**アーム付け根座標系**です。`--extent XMIN XMAX YMIN YMAX` で探索範囲を指定できます。NPZは `xs,ys,height,yaw,status,schema` を含みます。

各XYサンプルで5軸IKを解き、その関節角を5軸FKに戻して位置とYawを検証します。Roll/Pitchは拘束しません。

| コード | 状態 | 意味 |
|---|---|---|
| `1` / 緑 | `reachable` | 指定位置・高さ・Yawを満たす関節角をFKで確認できた |
| `0` / 淡色 | `outside_bound` | リンク間距離の和から証明できる外側球境界の外 |
| `-1` / 灰 | `ik_failed` | 数値IKが収束せず不明。到達不能と断定しない |

格子の色はサンプルの分類を可視化したものです。境界を厳密に表す連続領域ではありません。凸包で穴や不明点を埋めません。可解性は関節形状に基づくもので、実機の可動制限・物理的把持・自己衝突を保証しません。

従来の `set_hand_target()` が収束しない場合も、例外を `IKConvergenceError`（`ValueError` の派生）として数値失敗と明示します。

## 再生する

```powershell
python reserch_test/trajectory_environment.py replay reserch_test/output/passage_right.csv
python reserch_test/trajectory_environment.py replay reserch_test/output/passage_right.csv --workspace reserch_test/output/workspace.npz
```

Play/Pause/Reverse/Replayとスライダーを使用できます。机・物体・ゴールをシーンから描画し、接触部位を赤くします。対象物の位置にIKを試み、失敗時は数値不明を表示して再生を続行します。そのフレームの腕は中立姿勢で表示します。逆再生・シーク順序によって結果が変わりません。

領域オーバーレイは保存した**付け根基準の固定高さ・Yaw**の条件で車体に追従します。一方、物体の把持判定は**ワールド基準の物体高さ・Yaw**を毎フレーム付け根座標へ変換して行います。車体が旋回すると条件が異なるため、オーバーレイの色と対象物のIK状態を同一視しないでください。

画面なしで保存する例:

```powershell
python reserch_test/trajectory_environment.py replay reserch_test/output/passage_right.csv --no-display --output reserch_test/output/replay.html
```

従来デモは今までどおりです。

```powershell
python reserch_test/mobile_manipulator_2d.py
```

## 将来の学習ループとの接続

`reserch_test` をPythonの検索パスに含めるか、このディレクトリから実行します。

```python
from manipulator_environment import BaseTrajectoryEnvironment, Scene

env = BaseTrajectoryEnvironment(Scene())
obs, info = env.reset()
obs, info = env.step(
    drive_velocity=(0.2, 0.1),       # 連続入力 v, omega
    hand_target=(0.4, 0.1, 0.3),    # 付け根基準 x, y, theta
    dt=0.02,
    reject_collision=True,
)
```

`hand_target=None` は関節角を保持して車体だけを更新します。`info` に衝突検査結果と `accepted` が入ります。`reject_collision=True` は接触時刻で停止するのではなく、区間全体を更新せずに返します。手先IKの数値失敗は例外で通知され、状態は更新されません。観測は時刻、車体姿勢、手先姿勢、関節値のコピーです。

Task 1の報酬・終了条件・連続行動・速度/加速度制限・PPOとのインターフェースは `rl/` に追加しています。指定速度での通過とアーム協調は今後の作業です。

## 検証コマンド

今回実行したのは新規9件の短い単体テスト、従来再生操作の1件、0.2秒・3フレームの表示／CSV／評価の確認と構文チェックです。広い領域探索や長い軌道の評価は実行していません。

```powershell
python -m unittest discover -s reserch_test -p test_trajectory_environment.py
python -m unittest discover -s reserch_test -p test_mobile_manipulator_2d.py
python -m py_compile reserch_test/mobile_manipulator_2d.py reserch_test/manipulator_environment.py reserch_test/trajectory_tools.py reserch_test/trajectory_view.py reserch_test/trajectory_environment.py
```

上記の生成・評価・領域計算コマンドは必要な分解能を選んで実行してください。特にIK格子計算・全フレーム動画保存は、サンプル数と探索反復数に応じて時間がかかります。
