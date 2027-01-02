# environment

Updated: 2027-01-02
Status: current
Use: environment

v21の埋め込みランタイムをv23で再利用。C2と安全終了は探索変更から分離。

Source: git efd18901:src/reserch_test/reward_redesign_v23/runner23.py

v25ではTensorGeometryの左右タイヤとシャーシの平面投影を台車座標で使用する。タイヤの向きを保つ3枚の矩形、LiDAR外部パラメータと車軸オフセットを特徴計算へ渡す。衝突判定は元の物理swept SATを残す。

Source: git efd18901:src/reserch_test/reward_redesign_v25/runs/configs/footprint_spec.json


## 2026-12-23の実機CADモデル（第2出力）

`src/urdf_zentai`の現行モデルは61リンク・60関節。CAD出力の複数座標系を部品群ごとに補正し、左右スライド・受動キャスター・指・センサーの接続を検証した。MuJoCoの固定版・自由版は同じURDFから生成し、独立制御入力は10個。肩旋回ゼロではグリッパーが車体前方（+X）を向く。過去の実験モデルと方策は各実験成果物を参照する。

Source: src/urdf_zentai/README.md

### 後輪のオムニホイール（2027-01-02）

ユーザー指示により、後輪のSTLを車輪本体とローラー18個×2輪に分け、各ローラーが自由に回る `urdf_zentai_omni.urdf` とMJCFを追加した。CADのSTLにはローラーが左10個・右6個しかなく、残りは同形で補った。表示の既定はこちら。`urdf_zentai.urdf` と従来のMJCFは研究コードが直接読むため変更していない（従来のMJCFの後輪は摩擦なしで滑り、回らない）。質量はユーザー指定の材質（ローラーはニトリルゴム、軸受とシャフトは鉄）から計算し、1輪0.335 kgの残りを枠に割り当てた。ゴムの密度1200 kg/m³、摩擦0.8、軸受の抵抗0、ゴムのばねは仮定で、実測ではない。

Isaac Simでは `isaac_omni_wheels.py` が衝突形状を丸み付き円柱に置き換え、ローラーをゴムの接触として、床との摩擦だけで回す。駆動輪は斜めに付くこともあるため、平らな円柱ではなくCADのタイヤ断面と同じ丸い形を使う（ユーザー指示）。240 Hz、CPU、1台の9条件（最大1.5 m/s、傾き最大21.6°）で、車輪の表面と車体の速さの差は約0.01 m/s以下。60〜120 Hzではローラーの入れ替わりに対して刻みが粗く、正しく転がらない。GPU計算と多数環境の並列、実機との比較は未確認。

Source: src/urdf_zentai/docs/wheel_contact.md
Source: src/urdf_zentai/scripts/build_omni_wheels.py
Source: src/urdf_zentai/test/test_omni_wheels.py
Source: src/urdf_zentai/scripts/isaac_omni_wheels.py
Source: src/urdf_zentai/test/check_isaac_omni_wheels.py

[差し替えの完了記録](../archive/completed_tasks/zentai3_cad_20261223_2.md)
