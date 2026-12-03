# v4 適応型移動把持
上位の `planar_grasp_colab_single_ppo_curriculum_v4.ipynb` は単体実行できる。全実験フラグは既定False。ColabでGPU runtimeを選んでから以下のいずれかを設定して実行する。

- `RUN_ADAPTIVE_SMOKE=True` は元バンク、64台×64 step×2 rolloutで配線を確認する。評価seed数は短縮。
- `RUN_ADAPTIVE_CURRICULUM=True` と `ADAPTIVE_BANK_PATH=None` は、v3と同じバンクでseed42・397312遷移の適応型比較。保存済みのv3 Control／Fixedの結果を `V3_RUN` に指定すれば既存回収ZIPに含む。再学習する場合は引き継いだ `RUN_PICKUP_CURRICULUM_COMPARISON` がControlとFixedを同条件で実行する。
- `RUN_V3_PHASE_REEVALUATION=True` と `V3_RUN=/path/to/v3_output` は、v3の各Phase終了モデルを元バンクのA0–A3と共通20 seedで決定論的に評価する。軸別探索分散は保存の標準偏差を二乗して算出できる。割引return・報酬成分・初期行動平均と価値・投影理由も出力する。
- 拡張バンクによる比較は `ADAPTIVE_BANK_PATH` を変更して別実行にする。外部バンクは学習前に全snapshotを再生して検証する。元バンク条件と別ディレクトリで保存する。
- `ADAPTIVE_SETTINGS` で閾値・最小滞在・連続判定・評価間隔を設定する。学習のタスク進捗と通常Aの独立評価は別記録。

結果ZIPは新しい比較・再評価セルの終了、例外時と末尾の回収セルで更新する。通常Aのみで選ばれたcheckpointは実行中に best_pickup_probe として保存し、終了時に best_normal_A_single_ppo.zip として回収できる。100試行確認はこのcheckpointに対してだけ行う。

## バンク収集
保存checkpointに対応する protocol.json とモデルZIPが必要。v2・v3の同じ物理設定のcheckpointを複数指定できる。

```bash
python tools/expand_bank.py --checkpoint /path/to/v2/best_pickup_probe_single_ppo.zip \
  --checkpoint /path/to/v3/4_1d_single_ppo.zip --seeds 400 --device cuda --output expanded
```

各seedの通常A resetから前向きに評価。成功軌道単位で学習・評価に分離し、残りstep順のA0–A2と内部区間を採取する。成功しなかったseedも collection.json に残る。いずれかの分割で必要な軌道が得られないとバンクは書き出さない。全状態は元の行動列と安全検証を通す。保存方策と行動は収集・再現検証用。

## 開発
`python tools/build_notebook.py` で生成。追加ソースは src/、バンク拡張と詳細集計は tools/、回帰は tests/。現時点の展開ソースはv3差分で、配布Notebookには依存するシミュレーション全体が埋め込まれる。

拡張バンクを埋め込む場合は検証済みJSONを `expanded_pickup_bank.json` として置いて再生成し、`USE_EMBEDDED_EXPANDED_BANK=True` を指定する。元バンクは引き続き既定の選択。全モジュールを展開したソースは src/runtime/。
