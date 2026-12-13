# observation

Updated: 2026-12-13
Status: current
Use: observation

147次元。LiDAR、自己位置、関節、IR、カメラおよび制御内部状態を使用。真値診断とは分離。

Source: src/reserch_test/reward_redesign_v21/runtime.py

v25のBは部位別・8方向のP1静的距離と有効ビットの22成分。CはP0による現在/前回指令の各0.2/0.5/1.0秒の3部位距離、0.5秒の9候補最小距離、観測有効ビットの28成分。統合Dは197次元。距離は0.5 mで除算し±1に制限。無効距離には0と別の有効性ビットを使う。追加列をActor・Criticともゼロ初期化する。

Source: src/reserch_test/reward_redesign_v25/runs/configs/observation_spec.json
Source: src/reserch_test/reward_redesign_v25/runner25.py
