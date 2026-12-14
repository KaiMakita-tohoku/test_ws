# v25のSB3 GPU警告と短時間計測

## 結論

警告は初期Actorを作る一時的な標準SB3 PPOから出る。GPUログには実際の独自PPOの更新が記録されている。この環境ではCUDAを認識できず、新規の同条件GPUタイムは取得できなかった。保存済みGPUログの方が速い参考値を示すが、これだけでデバイスの優劣を確定できない。本学習のデバイスは現状を維持する。

## 警告の経路

対象環境のSB3 2.9.2では、`OnPolicyAlgorithm._maybe_recommend_cpu()` がデバイスがCPU以外、かつpolicyクラス名が `ActorCriticPolicy` の場合に UserWarning を出す。カーネル利用率や実行速度を調べる処理はない。

```text
Notebook GPU実行 → preflight または train → runner25.setup
  → runner23.make('V23-D') → v22 experiment.model_for('V22-D')
  → single_pickplace.training.make_model
  → stable_baselines3.ppo.ppo.PPO('MlpPolicy')
  → OnPolicyAlgorithm._setup_model → _maybe_recommend_cpu
```

実際の初期化経路をCPUで通し、警告述語の中だけデバイスをCUDAと仮定して再現した。暫定の `PPO / ActorCriticPolicy` は1件、暫定の `MultiPPO / HeadPolicy` と実学習の `StablePPO / StablePolicy` は0件。標準PPOは初期重みとgSDE分散校正の参照であり、このインスタンスではv25のrollout更新を行わない。警告の抑制や本学習の変更はしていない。

[SB3公式ソース](https://stable-baselines3.readthedocs.io/en/master/_modules/stable_baselines3/common/on_policy_algorithm.html)

## 実行済みGPUログ

確認時点でAとBは65,536遷移、Cは32,768遷移。DのGPU実行ログは未確認。A〜Cに4 Headの損失・誤差、PopArtの更新回数とスケール、Head別正規化・希少Headの信頼度、PCGrad前後の集計を確認した。最新rolloutのPCGradによる勾配変更はA 191、B 192、C 192ミニバッチ。保存済みCのCheckpointは `StablePPO` と4出力の方策としてCPUで読み込み、既存の更新処理で計測した。

## CPU計測と過去GPUの参考値

V25-C、GPU側の `checkpoint_0.zip` とRNGファイル、seed 42、64並列、CPU intra-op 1 / inter-op 4を使用。短時間計測は8 step（512遷移）、Actor 3 epoch、Critic 5 epoch、同じバッチ・報酬・観測。Checkpointの初期環境をリセットして実行し、保存済み本学習のファイルは更新していない。評価とCheckpoint保存は時間から除外した。

| 指標 | CPU・新規8 step | 過去CUDA・初回64 step |
|---|---:|---:|
| rolloutと更新の合計 | 36.00 s | 66.06 s |
| 総処理速度 | 14.22遷移/s | 62.00遷移/s |
| 環境ステップ | 35.27 s | 61.0378 s |
| 追加観測計算 | 0.504 s | 3.9694 s |
| 方策forward（値出力を含む） | 0.0057 s | 0.0602 s |
| PPO更新全体 | 0.295 s | 4.0994 s |
| Actor更新＋PPO共通処理の残差 | 0.155 s | 未記録 |
| Critic更新 | 0.0596 s | 未記録 |
| GPUピーク割当メモリ | 該当なし | 約13.7 MiB |

Actor・Critic内訳は同じCheckpointから別に計測したため、表の更新全体とは実行回が異なる。観測計算は環境時間に含まれる。CPUのH2D/D2Hは0。過去GPUログにはデバイス全体の利用率、明示転送時間、メモリ総使用量が残っていない。ローカルで `torch.cuda.is_available()` はFalse、`nvidia-smi` はドライバに接続できなかった。GPUログは稼働時の別計測で、rollout長・初回コスト・実行時負荷の差を残す。

同じCheckpointと保存済みGPU初回ステップの固定入力で、最大絶対差はActor平均 4.66e-9、標準偏差 2.38e-7、4 Headの値 3.65e-7、保存行動のlog-prob 1.91e-6。収集軌跡や更新後パラメータの一致は確認していない。CPU/CUDAのgSDE乱数列はシードが同じでも一致を前提にしない。

## 対象PCでの比較

本学習とは別のCUDA対応Kernelで、アイドル時に以下を実行する。短い8 stepの比較後、必要なら同じCheckpointで `--steps 64` を用いて通常のrollout長を1回比較する。転送の内訳は同期計測の影響を避けるため、主速度とは別の実行で採取する。利用率はnvidia-smiによるデバイス全体のサンプル、メモリにはPyTorchのピーク割当・予約を記録する。測定対象はPython境界で確認できる明示H2D/D2Hの同期経過時間であり、すべてのGPUコピーを網羅する値ではない。

```python
%run benchmark_device25.py --condition V25-C --steps 8 --threads 1 --output device_benchmark_paired.json
```

ノイズや温度の影響を見る場合は同条件を繰り返し、中央値を使う。CPU優位が再現した場合は次回の独立した実験で、初期化時に `train(..., device="cpu")` を指定するCPU専用の入口を用意し、新規出力先で開始する。現行のGPU NotebookのCUDAガードと進行中の試行は維持する。
