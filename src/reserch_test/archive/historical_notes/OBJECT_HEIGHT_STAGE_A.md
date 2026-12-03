# 物体高さ変更・Stage A再検証（2026-11-18）

## 変更範囲

- 既存のモデル・実験設定・報酬・制御は保持。追加学習なし。
- 新設定: `rl/experiments/stage1_A_taller_object.json`。
- `object_geometry.size_m` を寸法の唯一の入力とし、ローダーが共通の3D寸法・2D寸法・机上の中心高さへ展開する。プロファイルを持たない旧設定は従来どおり。
- 実装: `rl/whole_body/object_geometry.py`、`rl/configs.py`。
- 診断・MP4: `rl/whole_body/taller_object_diagnostics.py`。既存動画出力・FK・衝突・把持・カメラ処理を再利用。
- テスト: `test_taller_object.py`。

## バックアップ

変更前のソース・設定・ドキュメントをプロジェクト外の
`../project_backups/before_taller_object_20261118_001800/` に保存。
272ファイル、14,424,909 bytes。全ファイルのサイズ・SHA-256をマニフェストと照合済み。
`runs/` の既存モデル・結果は移動・削除・上書きせず、新しい出力ディレクトリのみ作成。
使用モデル `runs/s1_both_A/final_model.zip` は実行前後のSHA-256一致を確認。

## 結果

物体は40×40×60から40×40×90 mm。底面750 mmを維持し中心780→795 mm、上端810→840 mm。
指の長さ75 mm、高さ60 mm、把持成立領域の高さ65 mmは変更なし。

**現行の全体包含＋姿勢条件では90 mm物体の把持成功は不可能。**
姿勢条件からEE-Z投影幅は少なくとも78.98 mmとなり、65 mmの把持領域を超える。
通常Stage AのFK再サンプリングも3000候補で失敗。
勝手に成功条件を緩和せず、元のseed=1000のStage Aロボット状態に新物体を置いた
「診断専用」の同一初期状態比較を行った。有効な新Stage A初期分布とは扱わない。

|新物体での条件|結果|終了時刻|
|---|---|---|
|初期実関節角を目標として保持|衝突なし、把持失敗|1.00 s|
|決定的PPO|Finger_1_Linkと机が衝突|0.10 s|
|確率的PPO|Finger_1_Linkと机が衝突|0.12 s|

既知の成功スクリプトを元の設定（閉鎖時間0.35秒）で再検証すると、
旧物体は0.74秒で成功、新物体は0.74秒で把持失敗（Z包含余裕−27.5 mm）。
これはスクリプトによる検証のみで、模倣学習・方策初期化には使用していない。

質量・慣性・材質の動力学はこの運動学モデルには存在せず、寸法からの自動再計算もない。
物体の8頂点、カメラ投影、衝突/包含判定は同じ更新済み寸法を参照する。
机との距離は既存衝突用OBBと天板・脚の距離。0は接触または重なりであり、貫通深さではない。

## 出力

`../runs/stage_A_taller_object_20261118/`

- `TALLER_OBJECT_REPORT.md` / `report.json`: 寸法、8頂点、初期化失敗、全比較結果。
- `tall_deterministic.mp4`: 3D全体＋指先拡大、0.1倍速、衝突表示、終端2秒静止。
- `*_base.csv`, `*_arm.csv`, `*_geometry.csv`: 各条件の軌道・関節・包含余裕・指/指先クリアランス。
- `geometry_comparison.png`: 変更前後の指クリアランスとZ包含余裕。
- `video_validation.json`: 1600×900 MP4のデコード確認。

## 再実行

既存出力を保護するため、必ず未使用の出力先を指定する。

```powershell
python -m reserch_test.rl.whole_body.taller_object_diagnostics --output runs/stage_A_taller_object_repeat
python -m unittest reserch_test.test_taller_object reserch_test.test_joint_camera reserch_test.test_closure_curriculum -q
```

短時間テスト32件成功。追加したローダー確認を含む3件も再実行成功。
構文チェック成功。MP4はH.264、1600×900、30 fps、約3.7秒でデコード確認済み。
高さ変更のみでは問題を解消しないため、次に全体包含モデルと実際の局所把持条件の整合を検討する必要がある。
今回は把持領域・成功条件は変更していない。
