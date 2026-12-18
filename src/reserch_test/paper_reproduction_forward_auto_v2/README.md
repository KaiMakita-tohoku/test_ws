# C-IR-Auto-Forward-v2（IRブレークビームによる自動閉鎖）

`reproduction_C_inequality_retreat_auto_forward_fast_v3_4_gpu.ipynb` を元に、A/B-I-Auto-v2 の変更点1・2をCへ入れた改良系列です。v3.4のNotebookは変更していません。

生成Notebook：`../reproduction_C_inequality_retreat_auto_forward_v2_gpu.ipynb`（TASK_MODE `C_IR_AUTO_FORWARD_V2`）

## 変更点

1. **閉じ始め＝IRブレークビームの遮断。** 片方の指から反対側の指へ、指の間を横切る光線を置きます。物体が光線に掛かると閉じ始め、把持の前に遮断が解けると開きます。
   - 光線の位置は、設定セルの `IR_BEAM_FROM_TIP`（指先からの距離 m、0より大きく0.07以下）で変えます。
   - 既定値0.045では、0.04 m角の物体がまっすぐ入ると、遮断の時点で物体全体が指の間に入っています。
2. **指は物体の幅で止まる。** 物体が指の長さの範囲に掛かっている間は、物体の幅より狭く閉じません。v3.4までは、物体が指先からはみ出していると、指は物体を挟まずに開度0まで閉じていました。

A/Bの変更点3（ポテンシャル型報酬）は、Cには入れていません。Cの把持前の報酬は距離と行動の罰（負の値）だけで、毎ステップ正の報酬を稼げる項がありません。退避の報酬は、すでにポテンシャル差です。報酬・観測（16次元）・行動（4次元）・成功条件・PPO・アームはv3.4と同じです。

## 検証

```bash
cd src/reserch_test
../../.venv/bin/python paper_reproduction_forward_auto_v2/build.py     # Notebook を生成
../../.venv/bin/python paper_reproduction_forward_auto_v2/test_cpu.py  # CPU 試験
```

`test_cpu.py` は次を確かめます。

- v2の試験（`validate_auto_v2.py`）：
  - 直進：光線の遮断までは開いたままで、物体の幅で止まって把持する。光線0.01 mでは、より早く閉じ始める。
  - 光線の手前で停止すると、閉じない。
  - 指の間に置くと、把持してresetまで保持する。
  - 物体が離れると開く。
- v1の試験と、短縮学習・途中再開の一致。
- 短縮の統計照合。
- v1モード（`C_IR_AUTO_FORWARD`）の40ステップ×8環境が、v3.4 Notebookとビット一致すること。

Notebookの検証セルは、GPUでこのv2の試験も実行します。v3.4の保存済みのアーム再生（v3.3の不一致データ）は、タスクモードが違うため省略します。アームはv3.4と同じで、制動境界の試験は実行します。検証ログは `forward_auto_v2_validation/`、学習結果は `paper_reproduction_inequality_runs/C_IR_AUTO_FORWARD_V2_<preset>_v2_<日時>/` に出ます。
