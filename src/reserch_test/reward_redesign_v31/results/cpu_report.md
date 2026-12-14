# v31 CPU統合検証

V25-A相当を新規初期化して使用。台車・関節角度指令、147次元観測、C2基準実装、V22-D報酬とV23-D学習構造を維持。保存された成功軌跡は診断用。

通常45秒環境、64環境×64ステップのCPU学習 4,096 遷移。時間 209.1 秒、Actor更新ノルム 0.3345、Critic更新ノルム 5.107、PCGrad射影で変化したバッチ 191。更新前の生行動log-prob最大差 0。自然イベント窓 0 件。

- cpu / evaluation_0_common_deterministic.json、20 seed。平均最短EE 1.017 m、正常進入 0、正常移動把持 0、搬送 0、平均前進 0.465 m/s、停止率 0.0%。
- cpu / evaluation_4096_common_deterministic.json、20 seed。平均最短EE 0.985 m、正常進入 0、正常移動把持 0、搬送 0、平均前進 0.437 m/s、停止率 0.0%。
- gpu / evaluation_0_common_deterministic.json、20 seed。平均最短EE 1.008 m、正常進入 0、正常移動把持 0、搬送 0、平均前進 0.461 m/s、停止率 0.0%。
- gpu / evaluation_16384_common_deterministic.json、20 seed。平均最短EE 0.574 m、正常進入 0、正常移動把持 0、搬送 0、平均前進 0.256 m/s、停止率 0.0%。
- gpu / evaluation_32768_common_deterministic.json、20 seed。平均最短EE 0.490 m、正常進入 0、正常移動把持 0、搬送 0、平均前進 0.157 m/s、停止率 0.0%。
- gpu / evaluation_49152_common_deterministic.json、20 seed。平均最短EE 0.602 m、正常進入 0、正常移動把持 0、搬送 0、平均前進 0.177 m/s、停止率 2.6%。
- gpu / evaluation_65536_common_deterministic.json、20 seed。平均最短EE 0.850 m、正常進入 0、正常移動把持 0、搬送 0、平均前進 0.057 m/s、停止率 12.5%。
- gpu / evaluation_65536_common_stochastic.json、20 seed。平均最短EE 0.507 m、正常進入 0、正常移動把持 0、搬送 0、平均前進 0.209 m/s、停止率 24.1%。
- gpu / evaluation_65536_independent_deterministic.json、40 seed。平均最短EE 0.875 m、正常進入 0、正常移動把持 0、搬送 0、平均前進 0.071 m/s、停止率 9.3%。
- gpu / evaluation_65536_independent_stochastic.json、40 seed。平均最短EE 0.583 m、正常進入 0、正常移動把持 0、搬送 0、平均前進 0.201 m/s、停止率 25.3%。

## Checkpointと診断

学習ネットワークと両Optimizer、PopArt、Mixing履歴、RNG、gSDE行列、VecEnvテンソルとレーン別C2参照軌道を保存。評価・イベント履歴は同じrunの隣接ファイルに保存。CPU分割検証は128遷移から256遷移までの更新で比較。C2の純粋な係数キャッシュとランタイムの関数は起動時に再構築する。ライブラリ版違い、CUDA上、任意の中間サブステップからの完全一致は未検証。

Criticは全状態／近傍／保持別に記録し、Return分散が小さくEVを評価できない場合は空欄。勾配は固定サンプルの生Advantage診断と、実更新ミニバッチのMixing後・射影後を区別。成功イベントの尤度はgSDEの周辺Gaussianによる。同一時系列の探索行列や成功確率の推定は対象外。人工把持は診断専用で、学習・定着評価に含めない。

V12-Dでは262,144遷移後に共通20 seedの停止割合99.27%、把持・搬送0件。今回の学習予算不足は検証仮説。
