# v25 CPU環境性能の予備計測

Use: runtime performance
Status: provisional

## EVD-V25-PERF-001

V25-C、64レーン、2制御ステップ、seed42、保存行動。排他時間が大きかった順にC2制約検証4.910秒、区間境界0.969秒、多項式評価0.512秒。詳細ステップ総時間7.208秒の約89%。CPUパスの予備計測で、CUDAの認証パスや通常の長時間分布へ一般化していない。CPU/GPUの対照は未計測。

Source: git efd18901:src/reserch_test/v25_performance/results/performance_summary.json
Source: git efd18901:src/reserch_test/v25_performance/results/environment_profile.csv

## EVD-PERF-V25-C2

V25-CのC2多項式計算の独立CPU比較。既存ランタイムをP0として固定し、暖機後の区間境界、候補単体、環境全体、PPO込みを個別に記録する。区間境界のレーン並列測定を環境全体の改善率に外挿しない。測定と未検証範囲は結果JSONを参照する。

Source: git efd18901:src/reserch_test/performance_v25_c2/results/optimization_summary.json

64環境×2制御ステップ、各5反復の中央値でP2はP0の2.29倍。64候補の暖機後区間境界は5.83倍、候補140件を認証する5反復では認証全体が1.48倍。測定時には他のCPU検証も走っていたため、絶対時間はアイドル時に再測定する。通常の45秒タスク設定、4レーン×450ステップでは車体衝突9件、範囲外終了10件、時間切れ1件がP0、P1、P2で一致し、認証済み軌道継続1,147ステップも一致した。指貫通、正常進入、把持、把持喪失、搬送成功は未検証。

最終単体検証で10,000候補すべてを連続区間認証した。P0の受理は4,878候補で、P1/P2とも採否・区間分割数の不一致は0件。係数、軌道サンプル、区間境界の最大絶対差も0。重根・端点近傍の追加12多項式も一致した。

同じV25-C初期Checkpoint、seed 42、64環境×64ステップのPPO一巡は、P0 206.68秒、P2 112.21秒で1.84倍。比較したrolloutの観測、行動、報酬および更新後のモデルテンソルに差はなかった。各条件1回のため速度の分散とCUDAでの効果は未確認。

v26のインスタンス別P2バックエンドで新たに10,000候補を認証し、受理4,878候補、基準との採否・分割数および連続量の不一致0を確認した。CUDAとアイドル条件の反復計測は分けて扱う。

Source: git efd18901:src/reserch_test/reward_redesign_v26/results/c2_backend/c2_backend_equivalence.json

v26追加回帰では人工的なイベント直前状態から、指貫通、正常進入、移動把持、保持喪失、搬送成功を再現し、referenceとnumbaが一致した。搬送成功は把持後に台車を既存目標へ移した診断で、通常初期条件の学習成功を示すものではない。

Source: git efd18901:src/reserch_test/reward_redesign_v26/results/c2_backend/additional_event_regression.json

v26統合版のV25-C同一初期Checkpoint・CPU・64×64の1対照で、PPO込み243.52→117.56秒（2.07倍）、環境241.15→115.19秒、アーム226.76→101.74秒。rolloutと更新後パラメータに差はなかった。新規プロセスのJIT暖機は3.21秒。並行検証の負荷があり、アイドル時の3反復とCUDAは未確認。統合後もアームが環境時間の約88%を占める。

Source: git efd18901:src/reserch_test/reward_redesign_v26/results/c2_backend/backend_benchmark.csv
Source: git efd18901:src/reserch_test/reward_redesign_v26/results/c2_backend/ppo_equivalence.json

## 既存論文再現Notebookのハイブリッド試験

A・B・CのCPUスモークは各2レーン×4ステップでPPO更新を実行。固定ミニバッチでSB3と比較した勾配・Optimizer更新後重みの最大差はいずれも0。CUDAはデバイス未利用のため未計測。CPU速度は1・4レーンの4ステップ×3反復で、他の検証プロセスが動作した予備値。元研究のP2の速度結果とは直接比較しない。出典は src/reserch_test/paper_reproduction_gpu/validation/。

## EVD-PERF-AB-GRAPH

A-I・B-IのCUDA Graph化。RTX A5000、他のGPUプロセスが共存した状態で測定し、各条件とも短い計測1回。

- 元A-I学習runの中央値：19.53秒/rollout（収集14.41秒、更新5.11秒）、約210 TPS。env.stepのカーネル起動は約16,400回/step、ホスト同期72回。
- 元eagerとの比較は全てビット一致：A 64環境×150 step、B 48環境×150 step、STANDARD 2 rollout（保存値、GAE、指標、パラメータ、Adam状態）、評価の決定論的・確率的各2話、逐次判定の単体試験40万レーン。
- 速度：A 226〜242 → 1,268〜1,280 TPS、B 221 → 1,342 TPS。A評価の1話は約57秒 → 6.7秒。
- 残る主要コストはcuBLASのfp64小行列積で、1 stepのGPU時間約45 msのうち約22 ms。
- 限界：把持以降の分岐は単体試験と段階強制試験だけで確認した。長時間学習とアイドル時の反復計測は未実施。

Source: src/reserch_test/paper_reproduction_ab_fast/README.md

