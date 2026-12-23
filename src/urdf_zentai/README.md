# zentai3 (ROS 2 Jazzy)

パッケージ名は `zentai3` です。

## 2026-12-23 CAD更新（第2出力）

現行モデルは `zentai3_20261223_2` の61リンク・60関節です。駆動輪とスライド等のSTL座標変更に対応し、左スライド鋼部品の固定関節を左スライド原点に合わせています。URDFと固定・自由ベースのMJCFは同じCAD構成を使用します。MuJoCoの可動関節は固定版17、自由版18（free jointを含む）です。操作入力は10個です。キャスターには±0.3839 radの受動ロッカーと2個の受動車輪があり、床との摩擦なし接触はキャスター車輪に設定しています。駆動輪の接触摩擦は従来の設定値です。

肩旋回のゼロ姿勢ではアームが車体前方（`base_link` の +X）を向きます。肩曲げ・肘曲げにはCADの有限角度を適用しています。新しいCADの指ゼロは旧クランク位置から約13.11 mm開いた位置です。従来の開き側端点を基準に、残りの指ストロークを約34.39 mm、クランクの開き角を約53.75°としました。これは表示・シミュレーションの設定値です。

最新の生CAD出力から再生成する場合は次を実行します。既存の質量入力と新部品の対応は `config/link_mass_density.csv` を参照してください。両肘モーターのベルト前部品には旧左右合計1.080 kgを等分し、開いたモーターSTL4件は指定質量の凸包近似を使います。質量・密度が空欄の7リンクはCAD慣性を採用しています。

```bash
.venv/bin/python src/urdf_zentai/scripts/repair_urdf.py
.venv/bin/python src/urdf_zentai/scripts/update_material_inertias.py \
  --csv src/urdf_zentai/config/link_mass_density.csv \
  --convex-hull-link Gripper_Motor_Link \
  --convex-hull-link Wrist_Twist_Motor_Link \
  --convex-hull-link Elbow_Motor_1_Before_Belt_Link \
  --convex-hull-link Elbow_Motor_2_Before_Belt_Link \
  --write --report src/urdf_zentai/config/link_inertias_report.json
.venv/bin/python src/urdf_zentai/scripts/generate_mjcf.py
```

MuJoCoのSTL面数上限を超えた3部品（キャスター両輪・LiDAR）は、生成器がSTLの三角形を保持したMSHに変換します。同梱MJCFを配布するときは `mujoco/` と `meshes/` を相対配置のまま含めてください。GenesisではCPUの表示用ロードを確認しました。読み込み時には旧URDFパーサーへのフォールバックがあるため、Genesisでの物理特性は別途確認が必要です。

## Genesisで表示

ワークスペース直下から、Genesis 1.4.6が入った仮想環境で起動します。

```bash
.venv/bin/python src/urdf_zentai/scripts/view_genesis.py
```

CPUを既定とし、URDFの初期姿勢を固定表示します。マウスで視点を操作でき、
ウィンドウを閉じるかCtrl+Cで終了します。物理時間は進めず、衝突計算も無効です。
ROSの`package://`パスは起動時に解決するため、ROS環境のsourceは不要です。
元のURDF・メッシュは変更しません。

```bash
# ウィンドウなしで読み込みを確認
.venv/bin/python src/urdf_zentai/scripts/view_genesis.py --headless
# GPU環境が利用できる場合
.venv/bin/python src/urdf_zentai/scripts/view_genesis.py --backend gpu
```

GPU指定はNVIDIA CUDAを明示的に使用します。まず通常の端末で`nvidia-smi`と
次のコマンドを実行し、GPUが認識されることを確認してください。

```bash
.venv/bin/python -c "import torch; print(torch.cuda.is_available())"
```

制限された実行環境では`/dev/nvidia*`が見えず、ホスト側のドライバーが
読み込まれていてもCUDAを使用できない場合があります。その場合は通常の端末から
起動してください。通常の端末でも`nvidia-smi`が失敗する場合はホスト側の
ドライバー・デバイス公開状態の確認が必要です。

### 旧53リンク版の質量・密度の記録

最新の再エクスポートでは全53リンクのSTLが揃い、ベアリング5リンクの表示も復元済みです。
組立座標・車軸補正を再適用し、固定・自由ベースのMJCFを再生成しています。
下記の旧更新記録の「STLがありません」は解消済みです。

入力済みの密度4件を保持し、既存材質設定またはリンク名から分かる11件を追加しました。
アルミは2700、SUS304は7930 kg/m³（既存設定値）、STEELの3リンクは
ユーザー指定のS45Cとして7850 kg/m³（[白銅のS45C資料](https://www.hakudo.co.jp/e-catalog-japan/e-stock/book/pdf/343.pdf)）です。
合金・鋼種が判明したら実際の値へ更新してください。モーター・樹脂・タイヤなどの
材質や構成を特定できないリンクは空欄です。CSVの前後空白も整理しました。
CSV入力を使って全53リンクの質量・重心・重心まわりの慣性テンソルを更新済みです。
`config/link_inertias_report.json` に入力値・実効密度・計算結果・形状検査を保存しています。
`Gripper_Motor_Link`、`Wrist_Twist_Motor_Link`、`Elbow_Motors_Link` は
開いたSTLのため、ユーザー指定により一様な凸包と指定質量で近似しました。
視覚メッシュ・衝突メッシュは変更していません。
`Shoulder_Bearings_Link` も追加された密度7850 kg/m³で再計算済みです。
左右の `Wheel_Tire_Link` / `Wheel_Motor_Link` はユーザー指定により質量を優先し、
タイヤ各0.7134 kg・車輪モーター各0.49 kgで再計算しています。
密度欄の600 kg/m³はこの4リンクの計算には使用しません。
固定・自由ベースのMJCFも再生成済みです。

今回の設定での再計算（ワークスペース直下で実行）:

```bash
.venv/bin/python3 src/urdf_zentai/scripts/update_material_inertias.py \
  --csv src/urdf_zentai/config/link_mass_density.csv --prefer-mass \
  --convex-hull-link Gripper_Motor_Link \
  --convex-hull-link Wrist_Twist_Motor_Link \
  --convex-hull-link Elbow_Motors_Link \
  --write --report src/urdf_zentai/config/link_inertias_report.json
.venv/bin/python3 src/urdf_zentai/scripts/generate_mjcf.py
```

`config/link_mass_density.csv` に全リンクをURDFの順で並べています。
各行の `mass_kg`（kg）または `density_kg_m3`（kg/m³）のどちらか一方へ、
正の数値を入力してください。両方空欄の行は再計算対象外とし、既存慣性を保持する想定です。
両方を入力した行は入力エラーとして扱う想定です。

- `material`: 材質のメモ。名前から明確なものだけ記入済みで、数値入力の代わりにはなりません。
- `reference_urdf_mass_kg`: 現在のURDF質量の参考値。入力値としては使用しません。
- `mesh_file` / `mesh_available`: STLの相対パスと作成時の有無。
- `notes`: 補足事項や入力値の出典を自由に記録できます。

質量指定時はSTL体積から一様な実効密度を求め、密度指定時はSTL体積から質量を求める方式で、
重心と重心まわりの慣性テンソルを再計算するための入力表です。
STLが不足するリンクは質量だけ入力しても形状からの慣性計算はできません。
CSVはExcelでも開けるUTF-8 BOM付きです。
`scripts/update_material_inertias.py --csv config/link_mass_density.csv` で読み込めます
（パスは作業ディレクトリ基準）。`--write` でURDFへ反映、`--report PATH` で結果を保存します。
重複入力は通常エラーです。質量優先を明示する場合に限り `--prefer-mass` を指定します。
凸包近似は `--convex-hull-link LINK_NAME` を対象ごとに指定します（質量入力が必要）。

### 2026-10-21 CAD更新への対応

分割された追加部品にも組立座標からリンク座標への配置補正を適用しました。
車軸は新設の `Left_Wheel_Tire_Link` / `Right_Wheel_Tire_Link` の外周から求め、
ハブとタイヤの慣性原点も補正しています。MJCFの固定版・自由版も再生成済みです。

今回の出力には `Wrist_Twist_Bearing_Link`、`Elbow_Twist_Bearings_Link`、
`Elbow_Bend_Bearings_Link`、`Shoulder_Bearings_Link`、`BA6590_Link` のSTLがありません。
これらはリンク・関節・慣性を保持し、visual/collisionのみ省いています。
STLが揃ったら、生のCADエクスポートから `repair_urdf.py` を再実行してください。

表示座標・車軸・指軸・GUIの連動検証とビルド、オフスクリーン描画を確認しています。
更新形状では既存のMuJoCo動力学テストのうち、接地接触と動的な肘拘束精度の
2項目は通っていません。物理シミュレーション用の接触・拘束調整は別途必要です。
以下の旧19部品構成に関する説明や物性の集計は、更新前の記録です。

```bash
cd /home/makita/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-select zentai3 --symlink-install --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash
ros2 launch zentai3 display.launch.py
```

RVizと関節操作GUIが開きます。10個のスライダーで車輪・スライド機構・
アーム・グリッパーの可動関節を操作できます。指はグリッパー回転に連動します。
回転は度、直動はメートルで表示し、URDFの範囲内で `/joint_states` を30 Hzで配信します。
`Reset to zero` で初期姿勢に戻せます。固定関節は操作対象外です。
これはモデル表示用の操作で、実機への駆動指令ではありません。

```bash
# RVizを起動しない
ros2 launch zentai3 display.launch.py use_rviz:=false
# GUIなしで初期姿勢を配信する
ros2 launch zentai3 display.launch.py gui:=false use_rviz:=false
```

GUIには `python3-tk`、表示には `rviz2` が必要です。
従来の `display.launch` と `gazebo.launch` はROS 1用として残してあります。
ROS 2では上記の `display.launch.py` を使用してください。

今回のSTLは、肘モーターを除く全19部品（独立したキャスターを含む）が共通の組立座標で出力されています。
従来の組立座標に対する原点移動は約 `(0.22046447, -0.07572108, -1.018)` mです。
この移動を打ち消したうえで初期姿勢の各リンク座標へ変換し、URDFの
visual/collision originへ設定しています。左右スライド部のメッシュはCADの組立位置を保持しています。
車輪の回転中心のみ、タイヤ外周から求めた実車軸に合うよう関節原点を補正し、
車輪の慣性原点も同じ物理位置に保つよう変換しています。
スライドユニット全体を移動して車軸を合わせることはしません。STL自体は保持しています。
肘モーター2つはリンクのローカル座標なので配置補正は不要です。
再エクスポート時は、前回の補正をそのまま流用せずメッシュの座標系を確認してください。
座標の回帰検証: `python3 src/urdf_zentai/test/test_mesh_frames.py`（numpy/scipyが必要）。

## グリッパーのスライダクランク（旧CADゼロの式）

`Gripper_Rotate_Link` の関節 `Gripper_Robate` をθとして、
`x(θ) = 0.0375 cos(107°−θ) + sqrt(0.030² − (0.020 − 0.0375 sin(107°−θ))²)`
から両指の移動量 `x(θ) − x(0)` を計算します（長さはm、ROS関節角はrad）。
θ=0のCAD組立姿勢を保持し、両指には同じ正の変位を設定します。
各指のURDF軸・姿勢によって左右対称に開きます。
非線形のためURDFの線形mimicは使用せず、GUIノードが毎回の配信時に計算します。

既存の指ストローク0〜0.0475 mに収まる単調な開き側の範囲を使用します。
回転GUI範囲は0〜75.5°（計算上のストローク端は約75.586°）です。
これは現在のURDFストロークから求めた表示用範囲で、実機の可動角の測定値ではありません。
指の独立スライダーはなく、連動する変位をmmで表示します。

検証: ROS 2環境をsourceして `/usr/bin/python3 src/urdf_zentai/test/test_slider_crank.py`。

## 肘の傘歯車差動

GUIの `Elbow_Motor_1` / `Elbow_Motor_2`（度）を入力に、減速比1として
`Elbow_Bend = (motor_1 + motor_2) / 2`、
`Elbow_Twist = (motor_1 - motor_2) / 2` を計算します。
同方向に同量回すとBendのみ、逆方向に同量回すとTwistのみが動きます。
Twistの正方向はモーター1が正・モーター2が負となる規約です。
Bend/Twistの独立スライダーをモーター角スライダーに置き換え、出力角を表示します。
モーターGUI範囲は±180°で、実機の可動範囲を示すものではありません。
更新されたURDFの実関節 `Elbow_Motor_1` / `Elbow_Motor_2` を入力として使い、
`/joint_states`には両モーターとBend/Twistを含む全可動関節角をradで配信します。
各モーターのスライダーは1つずつで、表示される傘歯車も入力角に従って回転します。
`Reset to zero`で両モーターと肘の出力角がゼロに戻ります。

検証: `/usr/bin/python3 src/urdf_zentai/test/test_elbow_differential.py`。

## MuJoCo / MJCF

修正済みURDFから作成した、ROSなしで読み込めるMJCFを同梱しています。

- `mujoco/zentai3.xml`: ベース固定、URDFと同じ原点。床のみ0.25 m下げて配置。スライド全ストロークとアーム・指の動作確認用（現行17関節）。
- `mujoco/zentai3_floating.xml`: ベース自由。車体の移動・転倒も計算（現行はfree jointを含む18関節）。

標準起動は自由ベース版です。重力は `(0, 0, -9.81)` m/s²で、床接触・摩擦を含めて車体が自由に動きます。
このワークスペースでは `.venv` のMuJoCoで確認しています。

```bash
cd /home/makita/ros2_ws
# MuJoCoの3D画面と、URDF版と同様の関節操作GUIを開く。
.venv/bin/python3 src/urdf_zentai/scripts/view_mujoco.py
# ベース固定で関節だけを確認する場合
.venv/bin/python3 src/urdf_zentai/scripts/view_mujoco.py --fixed
# ウィンドウなしの動作確認
.venv/bin/python3 src/urdf_zentai/scripts/view_mujoco.py --headless --duration 2
```

ROS 2からも起動できます（ワークスペースの `.venv` を自動検出します）。

```bash
source /opt/ros/jazzy/setup.bash
source /home/makita/ros2_ws/install/setup.bash
ros2 launch zentai3 mujoco.launch.py
# ベース固定で関節だけを確認する場合
ros2 launch zentai3 mujoco.launch.py floating:=false
```

別のPython環境を使う場合は `python_executable:=/path/to/python3` を指定します。
GUIの回転スライダーは度、スライドはm表示です。実際の肘Bend/Twist角と両指の変位も表示します。
`Pause` で一時停止し、`Reset to initial pose` で車体・全関節・速度・操作値を初期状態に戻せます。
GUIか3D画面のどちらかを閉じると、両方とも終了します。
スライダーからは位置サーボへ目標値を送り、回転1 rad/s・直動0.15 m/sを上限に滑らかに変更します。
指や肘出力の位置を直接書き換えず、MJCFの機構拘束で連動させます。
3D画面は [MuJoCo passive viewer](https://mujoco.readthedocs.io/en/stable/python.html#passive-viewer) を使い、物理計算と同期します。

独立入力はスライド2・車輪2・肩2・肘モーター2・手首1・グリッパー回転1です。
角度の制御値はrad、直動の制御値はmです。指と肘Bend/Twistは受動関節で、
独立のアクチュエーターを持ちません。初期状態には `home` キーフレームを使い、
固定版の初期スライド変位はURDFと同じ0 m、可動範囲は両方とも0〜0.252 mです。
車体とリンクの初期配置をURDFに合わせ、床だけをz=-0.25 mへ下げて伸長時の干渉を避けています。
CADのゼロ姿勢での車軸中心高さは約0.234698 m、車輪半径は0.1 mです。
自由版は接地用の `home` としてスライド0.1433428 m、車体高さ0.005 mから開始します。
MuJoCoの標準ビューアにXMLを直接読み込む場合も、`home` を選んでリセットしてください。

MJCF内に機構の拘束を含むため、Python側で毎ステップ位置を上書きする必要はありません。
肘はfixed tendonの線形拘束で `(m1+m2)/2` と `(m1-m2)/2` を再現します。
指はクランク半径37.5 mm・オフセット20 mm・ロッド長30 mmの空間tendonを用い、
両端間距離を一定にすることでスライダクランク式を幾何学的に再現しています。
仮想ロッドのsite/tendonは表示グループ4に置き、通常は非表示にしています。
MuJoCoの拘束には数値的な柔らかさがあるため、動的な負荷時には微小な誤差が出ます。
仕組みは [MuJoCo equality/tendon公式仕様](https://mujoco.readthedocs.io/en/stable/XMLreference.html#equality-tendon) に基づいています。

慣性・質量・関節軸・形状配置はURDFを引き継いでいます。
位置サーボのゲイン・減衰・摩擦は動作確認用の仮設定です。
衝突形状はCADメッシュの凸包です。組立部品の凸包同士の干渉を避けるため、
ロボット内の自己衝突を有効にしています。`Elbow_Motor_1_Link`・`Elbow_Motor_2_Link` を含む自己衝突だけ除外し、これらと床の接触は残します。MuJoCo標準の同一剛体・親子剛体の衝突除外は維持します。肩曲げの衝突メッシュは下部・フォーク左右の3凸包に分割し、単一凸包が開口部を埋めて生じていた約34 mmの初期貫通を解消しています。視覚形状・質量・慣性・関節配置は維持しています。生成時の `--no-split-shoulder-collision` で従来の単一凸包に戻せます。
穴・凹形状を使った接触や精密な把持を検証する場合は、衝突形状の分割が必要です。
自由ベース版には姿勢安定化や走行制御器を含めていないため、車体は転倒し得ます。

URDF・STLを再エクスポートしたら、先にURDFの座標・指軸の補正を済ませ、次で再生成します。
生成にはnumpy/scipy、確認にはMuJoCoが必要です。

```bash
.venv/bin/python3 src/urdf_zentai/scripts/generate_mjcf.py
.venv/bin/python3 src/urdf_zentai/test/test_mjcf.py
source /opt/ros/jazzy/setup.bash
colcon build --packages-select zentai3 --symlink-install --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
```

`mujoco`ディレクトリと`meshes`ディレクトリを相対配置のまま使ってください。
`mj_resetDataKeyframe(model, data, 0)` で、Pythonからも初期姿勢と制御値を設定できます。

旧版ではキャスターが `Caster_Link` / `Caster` として独立しました。
キャスターの床接触だけを `friction="0 0 0"`、`condim="1"`、`priority="1"` とし、
垂直抗力のみが働きます。車体・左右駆動輪の接触摩擦は維持します。
`Caster` はモーターなしの受動回転で、関節減衰・関節摩擦・追加慣性は0です。
MuJoCo/URDF両GUIの操作対象は従来どおり独立した10入力です。

最新エクスポート用の補正スクリプトも同梱しています。
現在のメッシュ原点移動量を既定値とし、左右100 mm半径タイヤの外周から
実車軸を算出して関節原点を補正します。スライド部の組立位置は動かしません。
補正済みのURDFにはマーカーを付け、二重適用を防止します。
エクスポート時の座標系が変わった場合は `--mesh-offset X Y Z` で正しい移動量を指定してください。

```bash
# 生のCADエクスポートを置いた後
.venv/bin/python3 src/urdf_zentai/scripts/repair_urdf.py
.venv/bin/python3 src/urdf_zentai/scripts/generate_mjcf.py
```

## 旧版リンクの材質と質量・慣性

`config/link_materials.json` に材質と密度を定義しています。シャーシ・左右Brake・左右Slide_Unitはアルミ（2700 kg/m³）、CasterはSUS304（7930 kg/m³）として扱います。
密度の参考値は [UACJのアルミニウム物性資料](https://www.uacj.co.jp/development/rd/review/vol11no1/pdf/vol11no1_all.pdf) と [日本製鉄のSUS304物性表](https://www.nipponsteel.com/product/stainless/list/stainless_steel_shapes/features/) に基づきます。アルミ合金の詳細は未指定のため、2700 kg/m³を仮定しています。

|リンク|材質|質量（kg、メッシュからの推定）|
|---|---|---:|
|Chasis_Link|アルミ|7.731923|
|Left_Brake_Link|アルミ|1.206564|
|Right_Brake_Link|アルミ|1.206564|
|Left_Slide_Unit_Link|アルミ|1.385954|
|Right_Slide_Unit_Link|アルミ|1.385955|
|Caster_Link|SUS304|1.006623|

STLの各三角形を符号付き四面体として積分し、質量・重心・重心まわりの慣性テンソルを計算します。視覚メッシュのscale・originを適用し、URDFのリンク座標系で重心と慣性を記録します。衝突用の凸包体積からは計算しません。
結果は `config/link_inertias_report.json` に保存しています。
スライドには微小な頂点差・複数面の共有がありますが、1 µmの許容差で境界が閉じ、座標原点を変えた体積誤差も小さいことを確認しています。メッシュ全体を指定材質の均質体とする推定であり、別材質の内蔵部品や重複ソリッドを厳密に分離した値ではありません。実測値やCADの材質別物性がある場合はそちらを優先してください。

メッシュや材質を変更したら、次の順に再計算します（書き込み前の確認は `--write` を外します）。

```bash
/usr/bin/python3 src/urdf_zentai/scripts/update_material_inertias.py \
  --write --report src/urdf_zentai/config/link_inertias_report.json
/usr/bin/python3 src/urdf_zentai/scripts/generate_mjcf.py
```

キャスターの接触摩擦0は維持します。既存の学習runは保存済みの `robot.mjb` を使うため、新しい物性は新規学習から反映されます。


### 軸受まわりの人工的な自己接触の除外

`Elbow_Twist_Link` と `Shoulder_Bearings_Link` のbodyペアをMJCFのcontact/excludeで除外しています。
離れた軸受間を単一凸包が埋めることによる人工接触への対処です。床との接触や他ペアの判定は維持します。
固定版・自由版とも生成器から再現できます。URDFの形状・質量・慣性は変更していません。
