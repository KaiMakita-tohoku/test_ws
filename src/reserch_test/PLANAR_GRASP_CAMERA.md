# 平面グリッパーの指貫通防止・水平カメラ（v2）

単一PPO、行動4次元、URDF FK、EE高さ795 mm、肘高さ制約、関節速度・加速度制限、
車体の差動二輪運動学と机の2D衝突判定を維持した。観測は72→75次元。
長時間・短時間を含めPPO学習は実行していない。BC、模倣、教師行動、重み移植なし。

## アームの自由度

機構のFKは実際のURDFの5関節を使用する。
独立操作はShoulder_Revolve、Shoulder_Bendの2関節、Elbow_Bendは高さ拘束の従属関節、
Elbow_Twist/Wrist_Twistは0固定。5関節すべてが独立に動く構成ではない。
EEはGripper_Baseから+X方向110 mmの指間中心。従来の軽量環境と同じ定義である。

## 指形状・正常進入・途中交差

指間座標は+Xが指先方向、+Yが左、+Zが上。
左右指を長さ70 mm、厚さ5 mmの長方形として描画・判定する。
開口幅は内面間距離。指はx=−35〜+35 mm、根元側には厚さ5 mmの横壁も置く。
物体は40×40 mmの回転長方形（高さ90 mmは検知プリズム交差に使用）。

正常進入には次を要求する。

1. 物体の前縁（最小x）が指先断面x=+35 mmを、前方から後方へ横切る。
2. 相対中心が−X方向へ動いている。
3. 通過時の物体の左右外形全体が開口内にある。
4. 指・根元壁との不正な交差がない。

正常進入と既存の指間プリズム検知が同時成立して初めて自動閉鎖を開始する。
カメラ検出では閉鎖しない。初期状態で既に検知・把持成功しない条件も維持する。

20 msサブステップごとに、物体のグリッパー相対XYと相対Yawの前後状態を検査する。
相対中心は線形、Yawは最短角度で補間する。移動＋回転による外形移動が約2 mm以下になるよう分割し、
各小区間の端点多角形の凸包を検査する。回転弧と弦の差はsagitta上限で保守的に膨張する。
並進は掃引凸包で検査するため、両端では接触していない高速横切りも検出する。
これは指定した相対Pose補間上の検査であり、物理連続時間の実リンクCCDではない。
微小な回転弧膨張は保守的な判定を生じ得る。根元・側面からは`finger_penetration`でterminatedとなる。

閉鎖時は、まず「前回開口に対する物体/手先の相対運動」を検査する。
その後に指を内向きに動かし、物体の左右外形で停止させる。
正常進入後の顎の接触・内側面に沿う移動と、指の厚みを横切る動作を区別する。
閉鎖による指の移動は、この外形で止める幾何ルールで処理し、不正な貫通として数えない。

閉鎖完了時の局所挟み込み判定は維持し、物体全体の8頂点包含は要求しない。
成功には車体速度0.2 m/s以上を引き続き要求する。指貫通と車体衝突は成功に優先する。

## 水平カメラ

`planar_grasp/camera.py`として独立実装。旧3Dカメラの多角形クリッパー`clip_image`を再利用した。
画像生成・認識器は使用しない。URDF FKの指間中心とYawから、カメラを手前−X方向100 mmに置く。
水平光軸は+X、初期水平画角60°、前方距離上限2 m、near=1 mm。取付Yaw・位置オフセット・画角・距離は設定可能。
軽量グリッパーに合わせた水平モデルで、実機レンズのキャリブレーション値ではない。

物体のXY OBBをカメラ座標へ変換し、near/farで切って水平ピンホール投影する。
物体外形の投影区間が画角と交われば部分可視も検出する。完全な背面・画角外・距離外は非検出。
物体中心の横方向をy、前方をx、半画角をhとすると、

`camera_u = clip(-y/(max(x,near)*tan(h)), -1, 1)`

`camera_depth = clip(x/camera_max_depth, 0, 1)`

画像左が−1、中央0、右+1。非検出時は3値とも0。
外形だけ見えて中心が画角外ならuをクリップする。画像内バウンディングボックス中心とは区別する。

観測は旧72次元の順序を変えず、末尾に
`camera_detected, camera_u, camera_depth`を追加する。75次元float32、行動は従来どおり4次元。
物体の3D真値相当の相対位置観測は今回削除していない。
カメラは把持判定と独立しており、検出だけで成功にはならない。

## 報酬・ログ

接近、把持成功、車体衝突、時間切れ等の係数は維持した。
侵入進捗報酬だけを正常進入後に有効化し、不正な側面接近を侵入報酬で優遇しない。
新たな`finger_penetration`成分を追加、初期値−10。
カメラ検出自体に報酬は追加していない。

info/traceに正常進入、貫通部位・局所位置・小区間比率、カメラ3値・取付位置・Yaw・部分可視状態を記録する。
貫通位置は保守的な交差領域付近の可視化用目印で、物理接触点ではない。
summaryには指貫通率・正常進入率を追加。車体衝突率とは分けて出力する。
MP4には指の長方形、根元壁、緑の指先側進入領域、カメラの位置・向き・画角、u、終了理由、貫通目印を表示する。
動画実測時間の検証を維持し、MP4と同名のJSONに入力枚数・期待/実測時間を保存する。

## 変更・追加ファイル

- 追加: `rl/planar_grasp/camera.py`, `fingers.py`。
- 更新: `rl/planar_grasp/config.py`, `env.py`, `evaluate.py`, `view.py`。
- 追加設定: `rl/experiments/planar_grasp_camera.json`。
- テスト: `test_planar_camera_fingers.py`追加、`test_planar_grasp.py`を新仕様に更新。
- 文書: 本書、旧仕様文書への案内。

旧`planar_grasp.json`、既存の学習済みZIP・評価CSV・図・動画は変更していない。
旧72次元モデルは新75次元環境と互換性がない。既存結果の20%成功と新幾何条件の成功率も直接同じ指標とは扱わない。
新規学習スクリプトは従来どおりチェックポイントを読み込まない。

## 実行方法

作業ディレクトリは`C:\Users\m-kai\OneDrive\Documents\python`。未使用の出力先を使う。

```powershell
python -m reserch_test.rl.planar_grasp.train --config reserch_test/rl/experiments/planar_grasp_camera.json --output runs/planar_grasp_camera_run1 --timesteps 200000 --device auto
```

```powershell
python -m reserch_test.rl.planar_grasp.evaluate --model runs/planar_grasp_camera_run1/best_model.zip --episodes 20 --seed 1000 --output runs/planar_grasp_camera_eval1 --video
```

未学習方策はモデル指定を省略し、同じ設定とseedで実行する。確率的評価は`--stochastic`。

```powershell
python -m reserch_test.rl.planar_grasp.evaluate --config reserch_test/rl/experiments/planar_grasp_camera.json --episodes 2 --seed 1000 --output runs/planar_grasp_camera_baseline --video
python -m unittest reserch_test.test_planar_camera_fingers reserch_test.test_planar_grasp reserch_test.test_joint_camera reserch_test.test_closure_curriculum reserch_test.test_video_encoding -q
```

## 確認結果・バックアップ

新規カメラ/指16テスト、既存平面10テスト、旧カメラ/カリキュラム/MP4互換30テスト、計56件成功。
Gymnasium/SB3 check_env、75次元有限観測、4次元行動、関節/高さ制約、CSVも確認した。構文チェック成功。
未学習方策2エピソードは0/2成功・0/2指貫通・0/2車体衝突・2/2領域外。
学習可能性の統計的評価ではなく、API・動画の短時間確認のみである。
出力: `../runs/planar_grasp_camera_smoke_20261118/`。

変更前にプロジェクト外の`../project_backups/before_planar_camera_fingers_20261118_030858/`へ
191ファイルを保存し、全コピーのSHA-256一致を確認した。
旧モデル・実験結果の削除、Git操作、PPO追加学習は実施していない。

物理的な把持・摩擦・接触力・詳細3Dアーム衝突は引き続き省略する。成功は幾何学的な非停止挟み込みである。
