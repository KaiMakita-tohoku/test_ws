# v3 移動把持カリキュラム

上位ディレクトリの `planar_grasp_colab_single_ppo_curriculum_v3.ipynb` をColabで開きます。展開済みの追加モジュールと、変更したv2由来モジュールは src/ にあります。配布Notebookには実行モジュールと検証済みバンクを格納しています。

- 既定ですべての実行フラグはFalse。GPUを選び、初回は追加セルの `RUN_PICKUP_BANK_VALIDATION=True` でCPU・GPU両方の復元と正常把持再生を確認します。A0～A2は元の観測と比較します。A3は通常resetです。
- `RUN_PICKUP_CURRICULUM_SMOKE=True` は64×64の2 rolloutを各段階で実行します（計32768遷移）。学習を伴わない確認はバンク検証を使用します。
- `RUN_PICKUP_CURRICULUM_COMPARISON=True` はControl 97 rollout、Curriculum 24/24/24/25 rolloutです。双方397312遷移、同seed、同一通常A評価seed。固定予算到達で進行し、成功閾値の達成とは区別します。
- `RUN_PICKUP_CURRICULUM_TRAINING=True` は1a〜1dを評価で判定してから既存Phase 2〜4へ進みます。20試行と100試行の両方を要求し、1dの対象はA3です。最大予算で未達ならそこで停止します。
- PICKUP_MIXTURESで混合を設定できます。PPOはgentle、target KLなし。各単独実験は新規モデルで始まり、Phase境界ではv2の継続処理を使います。

別途バンク生成するには `RUN_PICKUP_BANK_GENERATION=True` と、完了したv2比較フォルダの `PICKUP_STUDY` を指定。v2の保存モデルとその成功評価seedをv2由来の環境で再生します。CPU CLIは `python tools/generate_bank.py <ppo_update_stability> <new_output_dir>`。出力の pickup_bank.json を PICKUP_BANK_PATH に指定するか、このディレクトリに配置して `python tools/build_notebook.py` で埋め込みます。通常の実行には旧checkpointが不要です。保存した行動は検証でだけ読みます。

A0は各軌道で速度条件を満たす進入前の最接近点。A1はそれ以前の外側サンプルの後半。A2は前半と開始分布の違いによる範囲拡大です。現バンクは実軌道の範囲から採取しており、A1から状態を人工摂動してさらなる開始分布を生成する機能は未実装です。台車・関節・アーム計画・グリッパ履歴を独立に変更すると不整合が起きるため、追加する場合は初期resetを摂動し、成功する軌道を前向き再生してから採取・検証します。

保存軌道が5本のため評価A0は2軌道です。20/100評価は別seedで再サンプルしますが、テンプレートは繰り返し選ばれます。通常Aの評価はテンプレートを使いません。分布の妥当性は bank_difficulty.png を参照してください。
