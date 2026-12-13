# v25 車体形状とLiDAR観測

既存のローカルJupyter Kernelで `planar_grasp_single_ppo_reward_redesign_v25.ipynb` を開く。ワークスペース内のv21〜v24ランタイムとV23-Dの実行設定を参照する。CLIは不要。

A は147次元のV23-D対照。B は静的クリアランス22成分を追加。C は現在運動・前回指令・9候補の動的リスク28成分を追加。D は統合。ActorとCriticは同じ観測を使う。共通の新規初期入力重みをコピーし、拡張列はゼロ初期化する。V23-DのClipped Gaussian、gSDE 4 step、報酬、コントローラ、学習則を使用する。

距離は0.5 mで除算し±1にクリップ。反射のない部位・方向は距離0と無効フラグで表す。予測は0.2、0.5、1.0秒。候補ブロックは0.5秒の車体最小値9個を使う。診断では部位別の値と推定初回接触も出力する。既存の接触条件、成功条件、速度上限は使い続ける。

RUN_OBSERVATION_* / RUN_LIDAR_* / RUN_DYNAMIC_* は観測・幾何・分類の診断、RUN_V23_* / RUN_COUNTERFACTUAL_* は既存方策のCPU再評価、RUN_CPU_* は回帰・短縮学習。Optunaは任意アラームキャリブレーション用で、今回未実行。GPU比較と延長には各実行フラグと承認フラグが必要で、CUDAが使用できない場合は停止する。初期条件、評価seed、学習予算はNotebook冒頭。RESUMEでは重み・Optimizer・乱数を復元し、物理エピソードはリセットする。

RUN_PLOT_EXPORT と RUN_VIDEO_EXPORT は図と動画。RUN_RESULT_ARCHIVE は保存状態から本文を更新し、summary、full_logs、models_videosの指定ZIPを生成。学習済みモデルは本学習の初期化に流用しない。
