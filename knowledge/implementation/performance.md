# v25環境性能の計測

Use: runtime performance
Status: current

環境は単一プロセスでバッチテンソル演算とレーン別アーム処理を併用する。環境ステップの軽量ラップとcProfileは別実行。排他時間は計装対象の子区間を差し引く。CUDAの区間同期は別にラベル付けする。性能Notebookは既存v25を参照し、学習を行うカーネルとは分ける。真の変更検証は固定seed・同一行動で接触、終了、時刻を含めて行う。

Source: git efd18901:src/reserch_test/v25_performance/profile_environment.py
Source: git efd18901:src/reserch_test/v25_performance/benchmark_environment_v25.ipynb

## C2高速化の独立試験

V25-CのQuinticの多項式評価と区間境界計算を、性能検証用のコンテキスト内だけで差し替える。P2は区間係数テンソルの積和もNumbaで処理する。P3のprangeは区間境界の独立バッチに限定する。連続時間の制約、根の計算、候補選択、時間離散化、認証済み継続軌道は基準実装に委ねる。

Source: git efd18901:src/reserch_test/performance_v25_c2/optimized/kernels.py
Source: git efd18901:src/reserch_test/performance_v25_c2/benchmark_c2_optimization_v25.ipynb

## v26のP2選択

v26は環境ごとにreferenceまたはnumbaを選ぶ。P2ではQuinticを継承し、基準の再計画・制動候補コードへ軌道型を個別に注入する。係数と時間は生成後に不変とし、複製・再構成時はキャッシュを再生成する。CUDAの基準環境では既存CUDA認証が選ばれ得る。P2を比較するCUDA診断ではCPU認証を両方式に指定する。

Source: git efd18901:src/reserch_test/reward_redesign_v26/c2_backend.py


## 独立した論文再現系列

TorchのDLSとPPOを追加し、連続時間の軌道認証は元NotebookのCPU処理を維持した。GPU向け既存Bernstein認証は、極値に基づくCPU版と比べ安全側の追加棄却があり得る。C2の点評価やSAT演算の単体照合は、環境全体のイベント同値性とは区別する。結果は src/reserch_test/paper_reproduction_gpu/validation/。

## A-I・B-IのCUDA Graph実行（2026-12-17）

生成Notebook：reproduction_A_jung_inequality_fast_gpu.ipynb、reproduction_B_fastgrasp_inequality_fast_gpu.ipynb。生成元は paper_reproduction_ab_fast/build.py で、元Notebookは書き換えない。

- 定数テンソルのキャッシュとデバイス添字で、ホスト同期をなくした。
- FingerSweepの逐次判定を512項目の状態遷移表にした。
- env.step全体、PPOミニバッチ、評価stepをCUDA Graphにした。Adamとrandpermはeagerのまま。
- 元eagerとのビット一致を、step・rollout・更新・評価・Checkpoint再開で確認した。起動時にもeager対Graphの一致検証を必須にしている。
- 速度はA 5.3〜5.6倍、B 6.1倍。
- fp64小行列積の要素積化（丸め変化あり）と環境数の変更は採用していない。

Source: src/reserch_test/paper_reproduction_ab_fast/README.md

