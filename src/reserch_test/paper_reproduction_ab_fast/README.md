# A-I・B-I の CUDA Graph 実行

`build.py` が元Notebookを読み、`reproduction_A_jung_inequality_fast_gpu.ipynb` と `reproduction_B_fastgrasp_inequality_fast_gpu.ipynb` を生成する。元Notebookは書き換えない。環境、報酬、PPO設定、評価、Checkpoint形式は元と同じ。`EXECUTION_BACKEND='EAGER'` にすると元の実行経路に戻る。

## 原因（2026-12-17、RTX A5000、他プロセス共存）

- 元A-Iの学習run（`A_I_STANDARD_20261216_133607_479186`）は1 rolloutあたり中央値19.53秒、約210 TPS。収集14.41秒、更新5.11秒。
- 64環境の env.step は約190 ms。1ステップあたりtorch呼び出し約2万、カーネル起動約16,400、ホスト同期72回。GPUの実処理は約56 msで、起動処理が支配的だった。
- 呼び出しの約半分はFingerSweepの32刻み逐次判定（ブール演算）だった。ホスト同期は、毎ステップ生成する定数テンソルとPythonタプル添字によるものだった。

## 変更（`source_patches.py`、`graph_runtime.py`）

1. 定数テンソルを (device, dtype, 値) ごとにキャッシュし、タプル添字をデバイス上の添字テンソルに置き換えた。値は同一。
2. FingerSweepの逐次判定を、9ビット入力・3ビット状態の遷移表（512項目）に置き換えた。表は元の式をPythonのブール値で全組合せ評価して生成する。
3. `GraphStep`：env.step 全体を1つのCUDA Graphとして記録する。環境・台車・アーム・掃引のテンソル属性を固定バッファに結び付ける。外部から属性が差し替わった場合（reset、restore、Checkpoint読込）は次の呼出しで書き戻す。報酬重みは記録時に固定し、変更されたら停止する。リセット用乱数生成器のseed・状態変更は再生時に反映される（確認済み）。
4. `GraphUpdate`：PPOのミニバッチ（順伝播、逆伝播、勾配クリップ、ログ統計）をCUDA Graphにした。randperm とAdamの更新は元のeager処理のまま。
5. 評価（1環境）も `GraphStep` で実行する。

## 検証（すべて元Notebookのeager実行とのビット一致）

| 試験 | 条件 | 結果 |
|---|---|---|
| `test_graph_step.py` | A 64環境×150 step、B 48環境×150 step。乱択行動、途中に外部reset | 出力と全状態が一致、乱数状態も一致 |
| `test_sweep_scan.py` | 逐次判定の単体試験。CUDA 40万レーン、CPU 4万レーン | entry・departing・failed・overflowが一致。進入成立128件を含む |
| `test_training.py` | STANDARDの2 rollout（収集＋PPO更新） | 保存値、GAE、指標、パラメータ、Adam状態、統計が一致 |
| `test_evaluate.py` | A評価の決定論的・確率的各2話（各300 step）、および validate_ab（Checkpoint再開を含む） | 一致・通過 |
| 生成Notebook実行 | A fast（Optunaを1試行×8,192遷移に縮小） | CUDA検証、Graph一致検証、学習、評価、Optuna集計まで通過 |

速度（rollout 2回目、他プロセス共存）：

- A：226〜242 → 1,268〜1,280 TPS（5.3〜5.6倍）。収集12.8 → 2.9秒、更新4.1 → 0.3秒。
- B：221 → 1,342 TPS（6.1倍）。
- 評価：A 1話300 stepあたり約57秒 → 約6.7秒。

## 限界

- 自然な行動では把持の発生頻度が低く、把持以降の分岐は逐次判定の単体試験と、元Notebookの段階強制試験でのみ確認している。
- 残りのGPU時間の約半分はcuBLASのfp64小行列積（gemmSN）。要素積に置き換えると1ステップ44 → 24 msになるが、丸めが1e-14程度変わる（cuBLASの和の順序が形状ごとに違う）ため採用していない。
- 環境数を増やすとstep時間がほぼ比例して伸びる（64：44 ms、256：120 ms、1024：427 ms）。環境数の変更はPPO条件の変更になるため行っていない。
- 他のGPUプロセスと共存した状態での測定値である。

## 再生成

```
cd src/reserch_test
python paper_reproduction_ab_fast/build.py
python paper_reproduction_ab_fast/test_graph_step.py reproduction_A_jung_inequality_gpu.ipynb 150 64
python paper_reproduction_ab_fast/test_sweep_scan.py reproduction_A_jung_inequality_gpu.ipynb cuda:0 20000 20
python paper_reproduction_ab_fast/test_training.py reproduction_A_jung_inequality_gpu.ipynb 2
python paper_reproduction_ab_fast/test_evaluate.py reproduction_A_jung_inequality_gpu.ipynb 2
```

生成元の元Notebookを変更した場合は、再生成してから再試験する。
