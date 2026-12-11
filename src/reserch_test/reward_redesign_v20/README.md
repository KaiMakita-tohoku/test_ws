# v20 実行手順

Colabで親ディレクトリのv20 Notebookを開く。セルを順に実行すると依存を準備し、埋め込みランタイムを展開する。既存のローカルファイルは不要。実行フラグは既定で全てFalse。

- CPUでは目的に応じて `RUN_CPU_VALIDATION`、`RUN_REWARD_DIAGNOSTICS`、`RUN_CONTROLLER_COMPARISON`、`RUN_EXPLORATION_DIAGNOSTICS`、`RUN_VIDEO_EXPORT` を有効にする。
- Colabで将来GPU比較を実行する際はGPUランタイムを選び、`GPU_CONDITIONS` で条件を指定し、`RUN_GPU_COMPARISON` と `APPROVE_GPU_COMPARISON` を有効にする。既定候補はB・D。両方とも新規初期化する。
- 延長は同条件で保存したモデルを配置し、`CHECKPOINT`、`CHECKPOINT_CONDITION`、`EXTENDED_TARGET` を指定する。延長フラグは2つとも有効にする。復元時には環境をresetする。
- `RUN_FINAL_EVALUATION` は指定モデルを共通20 seedで決定論的・確率的に評価する。実行結果はZIPに集約される。

ローカルで再生成するには `python build.py`。回帰試験は `python run_cpu.py regression`、統合試験は `python run_cpu.py smoke`、空ディレクトリ検証は `MPLBACKEND=Agg python standalone.py`。

[設計](v20_design.md) · [CPU検証](validation_report.md) · [行動仕様](action_space_specification.md)
