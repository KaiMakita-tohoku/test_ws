# action_adapter

Updated: 2026-12-13
Status: current
Use: action_adapter

前進専用台車の0は中点。−1が停止。clip/非線形変換とC2物理制約は別段。

Source: git efd18901:src/reserch_test/reward_redesign_v20/action_space_specification.md

## v29の比較用アダプタ

Bは台車相対の速度を既存制約付き微分IKに渡す。C/Dは車軸の並進・旋回によるEE速度を差し引いてから同じIKへ渡す。差動二輪の車軸と車体原点は別なので、旋回レバーはEE位置から車軸位置を引く。Cは世界軸、Dは台車方位の軸で絶対速度を指定する。前回行動は同じ観測位置にクリップ済みActor行動を保存し、後段のIK指令とは別。PPOはクリップ前サンプルを保持する。

Source: git efd18901:src/reserch_test/reward_redesign_v29/adapter29.py

## v30のC2認証候補比較

Dの有限候補は現行参照速度または認証済み軌道の次区間速度とIK解から生成する。ランプと制動の両方を従来認証器に通し、要求相対速度との次区間FKの誤差で選択する。認証候補なしでは同じ安全fallbackを継続。B/Cは従来の候補順序。学習外のR2のみ参照軌跡の次状態を見る。

Source: git efd18901:src/reserch_test/reward_redesign_v30/adapter30.py
