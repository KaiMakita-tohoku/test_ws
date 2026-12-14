# v29 EE速度行動空間のCPU比較

ローカルJupyterで [実験Notebook](planar_grasp_single_ppo_reward_redesign_v29.ipynb) を開く。初期状態ではすべての実行フラグがFalse。results にCPU実測を保存済み。診断・学習・図・動画・アーカイブはセルごとに有効にできる。CPU学習フラグは既存の完了結果を検出してスキップする。

- Aは関節目標角。Bは台車相対EE速度。Cは世界軸の絶対EE速度。Dは台車方位軸の絶対EE速度。
- B/C/Dは同一v16-D系QPと基準C2で比較。C/Dは台車の角運動を含めて補償する。
- 過去の成功軌跡と人工初期状態の診断は学習データから分離。PPOには生行動と元のlog-probを保存する。
- CPU性能は実行が一部重なった単発値。GPU比較なし。将来CUDA比較を実施する場合は独立した承認、条件指定、2つのフラグが必要。

検証結果は [CPU検証報告](reports/cpu_validation.md) と [GPU実施判断](reports/gpu_recommendation.md) を参照。
