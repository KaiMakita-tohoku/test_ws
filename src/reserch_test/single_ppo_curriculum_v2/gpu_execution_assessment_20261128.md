# 実行結果確認: 20261128_192115_ea7c6002

GPU: NVIDIA RTX A5000（Profiler traceのdevicePropertiesから確認）。CUDA driver/runtime raw version=13020。Torch/SB3バージョンは未記録。

|項目|結果|
|---|---:|
|短時間学習|64並列、256遷移、2 smoke Phase完了|
|モデル初期化 / Optimizer置換|1 / 0|
|実遷移 A / B / C|256 / 0 / 0|
|v2 rollout収集|1.424秒、89.86遷移/秒|
|v2 PPO更新|0.01162秒|
|v2 独立評価2seed|0.256秒|
|GPU peak allocation（PyTorch）|10,863,104 bytes、約10.36 MiB|
|CPU peak RSS（非Profiler）|2,430,280 KiB、同プロセス累積high-water|
|Profiler内host同期待ち|22.44ms / 4制御step|
|host memcpy API合計|13.86ms / 4制御step|
|device HtoD+DtoH活動時間合計|0.34022ms / 4制御step|

短時間テストは0.2秒環境・epoch=1という既存の配線確認仕様です。全episode timeoutは成功率低下の指標ではなく、通常の把持・搬送学習成功率を測っていません。approx_klは4.45e-5→1.73e-5、clip_fractionは両更新0でした。この2更新だけから通常PPOの安定性は判断できません。

before rollout=20.673秒との差は初回CUDA準備やcache条件に左右されるため、14.5倍の定常高速化とは主張しません。profileの172.27遷移/秒は固定行動かつProfiler付きの別workloadで、PPO収集の89.86とは直接比較しません。

RUN_V2_TESTSが未実行なのでCUDA個別合否、CPU/GPU状態・観測・報酬の最大誤差は未取得。B/Cは初期状態生成benchmarkの3例だけで、学習遷移は0です。B/Cのfallback率や初期残り時間分布は判断できません。

実行データにexecution_assessment.jsonを追加し、元ファイルを保持したまま同ディレクトリ名+_review.zipへまとめました。報酬係数・PPO設定・カリキュラム・ネットワークは変更していません。次は新NotebookでRUN_V2_TESTS=True、他の実験フラグFalseとしてCUDA比較の不足データを取得できます。
