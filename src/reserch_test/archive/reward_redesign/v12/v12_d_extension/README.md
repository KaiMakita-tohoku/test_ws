# V12-D 追加学習と再生分析

Colabに親ディレクトリの `planar_grasp_colab_single_ppo_reward_redesign_v12_d_extension.ipynb` を単体でアップロードする。全フラグの既定値はFalse。

| 操作 | 設定 |
|---|---|
| CPU短縮 | `RUN_V12_D_CPU_SMOKE = True` |
| 最終方策の再生 | `RUN_V12_D_REPLAY = True`、`CHECKPOINT_PATH` に信頼できる既存結果ZIP |
| 中間方策の再生 | 上記に加え `REPLAY_MEMBER = 'factorial/V12-D/best_original_start_single_ppo.zip'` |
| 65,536から継続 | GPUランタイム、`RUN_V12_D_EXTENSION = True`、`CHECKPOINT_PATH` に既存結果ZIP |
| 新規から262,144 | GPUランタイム、`RUN_V12_D_EXTENSION = True`、`CHECKPOINT_PATH = ''` |

直接アップロードしたSB3のV12-D最終checkpointも指定できる。checkpoint単体の場合は、今回のアーカイブに含まれるV12-D最終重みのハッシュと照合する。タスク設定を照合できる結果ZIPを優先する。SB3モデルはpickleを使用するため、作成元を信頼できるファイルを使う。

継続時にはモデルとAdam、PPOカウンタ、固定学習率を引き継ぐ。保存ZIPは環境の進行中エピソードや乱数列を保持していないため、通常Aで環境を初期化する。観測の正規化ラッパーは使用しない。軌跡まで同一の再開は保証できない。完全な連続系列が必要な比較には新規初期化を使用する。

65,536遷移を起点として32,768遷移ごとに共通20 seedで決定論的に評価し、262,144で終了する。ログとモデルは実行ごとの新規ディレクトリとZIPに保存される。再生は決定論的・確率的系列を別行で保存し、確率的評価では学習同様にgSDEノイズを4制御stepごとに更新する。

`event_windows.jsonl.gz` は各イベントの前後最大5制御step。行は環境ID、環境内エピソードID、step、グローバル遷移番号で対応する。同一エピソードの反復は別イベントとなり、窓の重複行は同じ遷移番号を持つ。Advantageは収集したバッファから取得する。異常中断でロールアウトが未完了なら未計算のAdvantageは欠測になる。

開発環境からは `python build_notebook.py` で再生成できる。`check_cpu.py` は空のディレクトリでNotebookを起動し、新規128遷移の短縮学習を実行する。
