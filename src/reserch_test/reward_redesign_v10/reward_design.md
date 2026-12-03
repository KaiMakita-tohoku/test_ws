# v10報酬設計

| 距離 | Record-signed | Signed-difference | Record-positive |
|---|---|---|---|
| EE中心距離 | `R10_ee_record_signed` | `R10_ee_signed` | `R10_ee_record_positive` |
| 把持範囲までの距離 | `R10_grasp_record_signed` | `R10_grasp_signed` | `R10_grasp_record_positive` |

1制御stepの報酬は物理サブステップの和。新記録、悪化、回復を別々に計算する。新記録は `max(0, best−current)`、悪化は `min(0, previous−current)`。回復は、正の距離差から新記録を引いた量。Record-signedは新記録＋悪化、Signed-differenceは新記録＋悪化＋回復、Record-positiveは新記録のみを係数6で支払う。初期値は各距離の実測初期値、保持成立後は接近報酬を停止して既存の搬送報酬へ切り替える。姿勢・進入および搬送の進捗規則は維持する。

移動中進捗ボーナスは全条件で対応距離の新記録に限定する。Signed-differenceで回復報酬が発生しても、ボーナスは再支払いしない。主比較6条件は危険時の正進捗抑制なし。R9c（進入型0.07 m）は適用済みの参考として別に採点する。障害物進入費用0.07 m・係数2、把持、搬送、時間費用、終端報酬は維持。台車進捗、静的クリアランス、停滞、速度ペナルティは0。観測の履歴スロットは既存の値と同じで、比較全条件は90次元・5行動。

新規の単一PPO、通常A、64環境×64 step、γ=.995、gentle。C2認証、衝突・貫通、最低把持速度0.2 m/s、LiDAR、カメラ、2本IR、搬送目標(1.5,−2.0) m／半径0.15 mを維持する。
