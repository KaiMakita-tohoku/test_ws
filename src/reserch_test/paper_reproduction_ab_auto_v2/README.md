# A-I-Auto-v2・B-I-Auto-v2

A-I-Auto・B-I-Auto（`../paper_reproduction_ab_auto`）の改良系列。TASK_MODE `A_I_AUTO_V2`・`B_I_AUTO_V2` のときだけ有効で、v1と手動グリッパの経路は変わらない（CPUでビット一致を確認）。

1. 自動閉鎖のきっかけはIRブレークビームセンサとする。片方の指から反対側の指へ、指の間を横切る光線を置き、物体の外形が光線に掛かったら閉じ始める。捕捉前に遮断が解けると開く。
   光線の位置は、設定セルの `IR_BEAM_FROM_TIP`（指先からの距離、0〜0.07 m、既定0.045 m）で変えられる。0.045 mでは、0.04 m角の物体がまっすぐ入ると、遮断の時点で指の間に完全に入っている。斜めに入る場合や、指先に近い位置にする場合は、物体がはみ出した状態で閉じ始めることがある。そのときは2.により指は物体の幅で止まり、物体が奥へ入ると把持が成立する（把持の成立判定は既存のまま）。
2. 物体が指の範囲（x∈[−tip, tip]）に掛かっている間、指は物体の幅より狭く閉じない。
3. 進捗なしで毎ステップ得られた項をポテンシャル差 Φ(s')−Φ(s) にする（終了時も実際の最終状態のΦを使う）。
   - A：接近項（approach_near・far）と検出項（detection）。
   - B：radius＋車体から把持前位置までの距離（−base_speed·距離/dt。速さの大きさの代わり）と、グリッパ形状項。

生成：`python build.py` → `../reproduction_A_jung_inequality_auto_v2_fast_gpu.ipynb`、`../reproduction_B_fastgrasp_inequality_auto_v2_fast_gpu.ipynb`。
試験：`python test_cpu.py`（v2の合成試験、短縮学習とCheckpoint再開、v1経路のビット一致）。
Notebookの学習・評価・出力・Optunaは既定でオフ。学習にはGPU承認が必要。
