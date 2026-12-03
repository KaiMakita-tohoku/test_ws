# 正常進入による即時把持

## 現在の成立条件

`fingers.audit`の既存の指先側進入判定が成立した最初のアームサブステップで、物体を即時に捕捉する。
判定そのものは変更していない。指外側・根元からの不正侵入は引き続き失敗。
X=0断面、追加の挿入深さ、厳密な横方向整列、0.35秒の閉鎖待ちは要求しない。
時間分解能は既存のアーム更新周期20 ms。

捕捉時の車体速度が0.2 m/s以上なら`success`、未満なら既存と同じ`stopped_grasp`でterminatedとする。
速度不足でも物体は幾何学的には捕捉済みだが、タスク成功報酬は与えず既存の失敗報酬を使う。
車体衝突を捕捉より優先し、衝突したステップでは捕捉しない。時間切れだけtruncated。
成功報酬は捕捉時点で一度だけ付与する。終了後のstepは従来どおり拒否する。

## 物体の固定

捕捉時の指間座標系における物体のXY位置・相対Yawを保存する。
その後の物体世界Poseは次から計算する。

```text
p_object = p_EE + R(yaw_EE) * attached_relative_xy
yaw_object = yaw_EE + attached_relative_yaw
```

これは既存の水平グリッパー近似のXY/Yaw拘束である。高さはEEと同じ795 mm。
3D接触、力、摩擦、保持力、物体の動力学は計算しない。`physical_grasp=False`を維持する。
エピソードは捕捉の成功/速度不足で終わるが、終了後に検証用に車体・アームを動かした場合も相対Pose保持を確認した。

観測・カメラ・描画は、設定ファイルの初期物体座標ではなく現在の物体Poseを参照する。
ログに`object_attached`、`object_pose_world`、`grasp_time_s`、`grasp_rule=instant_front_entry`を追加した。
把持後の画像上位置が、車体とアームを移動・回転させても一致することもテストした。

## 互換性と削除した処理

5次元行動・86次元観測、Elbow_Twist、高さ・肘高さ・関節速度/加速度制約、単一PPO、カメラを維持する。
学習済みモデルをそのまま評価するため、グリッパーの4状態one-hot等の入力配置は維持した。
`CLOSING`は予約チャネルとなり、即時捕捉では通過しない。状態はOPEN→HOLD。
progress=1/closed=True/旧`closure_complete`は瞬時の象徴的な閉鎖を示し、実機の閉鎖完了計測ではない。
`closure_mode=instant_symbolic`を明記する。

実行経路から閉鎖タイマー、X=0断面の交差、挿入深さ、横整列による閉鎖後の把持可否判定を削除した。
旧`close_seconds`・`pinch_length`・`pinch_centre_tolerance`の設定キーは保存済み設定を読めるよう受理するが、即時把持には使用しない。
接近/進入/衝突/時間等の報酬係数は変更せず、成功報酬の成立時点だけを即時把持へ合わせた。
集計には`geometric_capture_rate`、`stopped_grasp_rate`を追加した。

旧閉鎖待ち方式の診断CLI `twist_validation.py` は誤った把持評価を出さないよう廃止案内に置き換えた。
旧ソースは変更前バックアップ、旧結果は`runs/planar_grasp_twist_finite_final_20261118/`にそのまま保存されている。
関節生成器そのものの有限時間試験は現行テストで維持している。

## 同じ既存方策の20エピソード比較

使用モデル: `runs/planar_grasp_twist_run1/best_model.zip`。
決定的方策、seed=1000〜1019。追加学習なし。
比較前: `runs/planar_grasp_twist_contact_eval1`。
比較後: `runs/planar_grasp_twist_instant_eval1`。

|指標|変更前|変更後|
|---|---:|---:|
|非停止タスク成功|0/20|11/20（55%）|
|正常進入・幾何学的捕捉|正常進入13/20、把持0/20|捕捉13/20（65%）|
|速度不足で終了|0/20|2/20（10%）|
|不正な指貫通|7/20|7/20（35%）|
|閉鎖後の把持不成立|13/20|該当処理なし|
|車体・机衝突|0/20|0/20|
|時間切れ|0/20|0/20|

- 成功時平均車体速度: 0.246662 m/s。
- 成功時平均把持時刻: 1.712727秒。
- 全例平均終了時間: 1.827秒。
- 全例平均報酬: 15.3094。

捕捉13例の終了時刻が、旧評価での最初の正常進入/CLOSING時刻と一致することも確認した。
正常進入条件を緩めて捕捉例を増やした結果ではない。
成功率0→55%はタスクの把持成立定義を変えた結果であり、追加学習による方策改善ではない。

## 出力・再評価

`../runs/planar_grasp_twist_instant_eval1/`にsummary.json、episodes.csv、20軌道の車体/アーム/参照CSV、trace JSON、代表図を保存。
メタデータに`gripper_contact_rule=instant_front_entry_capture_v2`を記録した。
新しい評価先を指定すれば、同じモデルで再実行できる。

```powershell
python -m reserch_test.rl.planar_grasp.evaluate --model runs/planar_grasp_twist_run1/best_model.zip --episodes 20 --seed 1000 --output runs/planar_grasp_twist_instant_eval2
```

今回は学習を行っていない。将来の学習も既存CLIを使えるが、新しい成功定義であることを区別し、別の出力先を使用する。

## テスト・変更ファイル・保持確認

49テスト成功。新規即時捕捉9件は、正常進入直後の成功、0.2 m/sの包含境界、速度不足、側面/根元拒否、
把持後の相対位置/姿勢保持、カメラ、関節制限、車体衝突優先、成功報酬の単発性を検査する。
旧閉鎖/離脱テストは新しい吸着状態のテストへ更新し、不要な旧判定への依存を除いた。

```powershell
python -m unittest reserch_test.test_instant_entry_grasp reserch_test.test_entry_contact reserch_test.test_planar_camera_fingers reserch_test.test_planar_grasp reserch_test.test_twist_reference -q
```

主な変更:

- `env.py`: 即時捕捉、物体Pose拘束、現在Poseによる観測、報酬/終了時点。
- `evaluate.py`: 新定義の率とメタデータ。
- `view.py`: 各時刻の物体Poseと即時捕捉表示。
- `twist_validation.py`: 旧閉鎖診断の廃止案内。
- 新規`test_instant_entry_grasp.py`、関連テスト更新、仕様文書。

正常進入を判定する`fingers.py`、アーム生成器、設定、学習処理、カメラ投影は変更していない。
変更前バックアップは`../project_backups/before_instant_entry_grasp_20261118_171917/`。
208ファイル、13,229,329 bytesをコピーし、SHA-256を照合した。
使用モデル・設定・元評価のCSV/JSON/20軌道の計24ファイルも、評価前後でSHA-256一致を確認した。
既存モデル・設定・結果の上書きや削除、Git操作、PPO追加学習は行っていない。
