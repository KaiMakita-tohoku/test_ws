# v25 車体形状とLiDAR観測

既存のローカルJupyter Kernelで `planar_grasp_single_ppo_reward_redesign_v25.ipynb` を開く。ワークスペース内のv21〜v24ランタイムとV23-Dの実行設定を参照する。CLIは不要。

A は147次元のV23-D対照。B は静的クリアランス22成分を追加。C は現在運動・前回指令・9候補の動的リスク28成分を追加。D は統合。ActorとCriticは同じ観測を使う。共通の新規初期入力重みをコピーし、拡張列はゼロ初期化する。V23-DのClipped Gaussian、gSDE 4 step、報酬、コントローラ、学習則を使用する。

距離は0.5 mで除算し±1にクリップ。反射のない部位・方向は距離0と無効フラグで表す。予測は0.2、0.5、1.0秒。候補ブロックは0.5秒の車体最小値9個を使う。診断では部位別の値と推定初回接触も出力する。既存の接触条件、成功条件、速度上限は使い続ける。

RUN_OBSERVATION_* / RUN_LIDAR_* / RUN_DYNAMIC_* は観測・幾何・分類の診断、RUN_V23_* / RUN_COUNTERFACTUAL_* は既存方策のCPU再評価、RUN_CPU_* は回帰・短縮学習。Optunaは任意アラームキャリブレーション用で、今回未実行。GPU比較と延長には各実行フラグと承認フラグが必要で、CUDAが使用できない場合は停止する。初期条件、評価seed、学習予算はNotebook冒頭。RESUMEでは重み・Optimizer・乱数を復元し、物理エピソードはリセットする。

RUN_PLOT_EXPORT と RUN_VIDEO_EXPORT は図と動画。RUN_RESULT_ARCHIVE は保存状態から本文を更新し、summary、full_logs、models_videosの指定ZIPを生成。学習済みモデルは本学習の初期化に流用しない。

## 固定GPU比較の運用

1. 「初期設定」でGPU Kernelと DEVICE（通常 cuda:0）を確認する。V25-A〜D、64並列、64 step、各65,536遷移、seed 42、共通20 seedを維持する。
2. RUN_GPU_COMPARISON と APPROVE_GPU_COMPARISON を True にして「初期設定」と「GPU実行」を実行する。初回は RESUME=False、延長フラグは両方 False。学習前の初期出力、ゼロ列、設定、Optimizerの照合に失敗すると停止する。
3. runs/gpu/V25-{A,B,C,D}/ に条件別のファイルが出力される。決定論的評価は0、16,384、32,768、49,152、65,536、確率的評価は49,152と65,536。中間Checkpointはrolloutごとに保存する。
4. 「評価と生成物」で RUN_RESULT_ARCHIVE=True、ARCHIVE_KIND='all' とすると3種を出力する。動画も必要なら RUN_VIDEO_EXPORT=True。観測利用、Advantage、勾配、計算時間の集計はSummary、エピソード軌跡と生rolloutはFull Logsに収録する。

既存CPU検証で観測の一致と追加入力の更新を確認済み。初回のGPU実測は未取得。CPUの4条件を各1 rollout実行した合計約1,059秒を16倍すると約4.7時間だが、GPU所要時間の推定に直接使用できない。実行中の環境、観測、推論、PPO更新、評価時間を条件別に保存する。
