# planar_grasp 成功実験の保存・再現

このディレクトリだけを別の場所へコピーして利用できます。元のプロジェクトを import せず、同梱コード・URDF・メッシュ・モデルで動作します。元ファイルはコピーしただけで、変更・移動・削除していません。

## 保存した実験

単一のPPO Actorが台車とアームを同時制御します。行動は `[v, omega, Shoulder_Revolve, Shoulder_Bend, Elbow_Twist]` の5次元、観測は86次元です。Elbow_Bendは手先高さ0.795 mを維持する従属関節、Wrist_Twistは0固定です。肘高さ・関節速度・加速度制限、カメラ観測、指先側からの正常進入判定を維持しています。

40×40×90 mmの物体が指先側から正常進入すると即時に幾何学的捕捉し、捕捉時の台車速度が0.2 m/s以上なら成功です。物体をグリッパーへ固定します。閉鎖完了待ち・追加挿入深さ・8頂点包含を要求しません。側面・根元からの不正進入と台車・机衝突は失敗です。接触力・摩擦・物理的な把持は再現しません。

| 評価 | seed | 成功率 | 平均捕捉速度 | 平均捕捉時刻 | 最低捕捉速度 |
|---|---|---:|---:|---:|---:|
| 比較20回 | 1000〜1019 | 100% | 0.5379479611 m/s | 1.119 s | CSVから再集計可能 |
| 独立100回 | 10000〜10099 | 100% | 0.5291121196 m/s | 1.1112 s | 0.4251986277 m/s |

数値は元の `summary.json` と `episodes.csv` をコピーして保存しています。NotebookでCSVから再集計します。独立100回の元データは保存していますが、作成時に100回の再シミュレーションは行いません。

## ファイル構成

```text
reproduce.ipynb              保存モデル評価／明示的な新規学習
src/reproduction.py          Notebook用の実行・照合補助
src/planar_snapshot/         成功環境・PPO学習／評価・動画生成コード
src/urdf_zentai/             URDFとメッシュ
configs/success_config.json 実際に使われた完全な環境・PPO設定
models/                     best_model.zip、同設定、正規化情報、元system_info
results/comparison20/       元の比較20回のJSON／CSV／軌道
results/independent100/     元の独立100回のJSON／CSV／軌道
results/training/           初期化情報、モデル選択、成功率推移、学習ログ
videos/                     元の代表成功動画と再現確認動画
provenance/                 実測バージョン、seed、モデル情報、コピー対応表
tools/run_notebook.py       Jupyterカーネルによるセルの順次実行
tools/manifest.py           SHA-256照合
validation/                分離環境での実行記録と固定20回の再評価結果
requirements.txt            実際に導入されていた依存バージョンの固定
manifest.json               ファイルのサイズとSHA-256
```

## 実行環境

元モデルのアーカイブには Python 3.12.3、Windows 11、PyTorch 2.15.0+cpu、Stable-Baselines3 2.9.2、Gymnasium 1.4.0、NumPy 2.4.4 が記録されています。`provenance/environment.json` に実測した導入済み配布パッケージ一覧、`models/system_info.txt` に学習モデル内の記録を保持しています。requirementsの版は導入環境から取得しており、推測値ではありません。

Windows・Python 3.12.3の環境で、このディレクトリを作業ディレクトリにしてください。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tools/manifest.py
```

requirementsは計算・描画・Jupyterカーネルの依存閉包を固定しています。配布wheelやパッケージ索引そのものは同梱していないため、別PCへの新規インストールは索引から同じ版を取得できることが前提です。PyTorchの配布メタデータは2.15.0、実行時表記は2.15.0+cpuです。元実験はCPU実行です。GPU・OS・ライブラリの差や非決定的処理により、再学習結果が完全一致する保証はありません。

## Notebookの起動と安全な既定動作

元の成功環境にはブラウザ版の `notebook` / `jupyterlab` が導入されていませんでした。固定依存だけで実行できる経路は、実際のipykernelを使う次のコマンドです。

```powershell
python tools/run_notebook.py
```

実行結果付きNotebook・評価・動画は実行ごとに新規作成される `outputs/<日時_識別子>/` に保存されます。配布時の実行結果付きNotebookは `validation/reproduce.executed.ipynb` に保存しています。20回評価と代表動画生成を実行します。長時間学習と100回の再シミュレーションは既定では実行しません。

対話操作にはVS Code等の既存Jupyter対応エディタで `reproduce.ipynb` を開き、上記環境のPythonを選択できます。ブラウザUIが必要な場合は、追加UIとして別途導入してください。このUIの版は元成功環境に存在しないため固定していません。

```powershell
python -m pip install -c requirements.txt notebook
python -m notebook reproduce.ipynb
```

Notebookの上から順に実行してください。既定の設定は以下です。

- `RUN_TRAINING=False`：学習しません。新規PPOの構築だけ確認します。
- `USE_RETRAINED_MODEL=False`：同梱best_modelを評価します。
- `RUN_INDEPENDENT_100=False`：独立100回は保存済みCSVを再集計します。
- `RUN_VIDEO=True`：固定20回評価で保存した軌道から代表動画を生成します。

明示的に `RUN_TRAINING=True` にした場合だけseed=42で200,000ステップを要求して新規学習します。元CLIと同じ処理が新しいモデルを構築し、既存モデルを読み込みません。実際の実行ステップ数はロールアウト単位で200,704です。学習後のbest_modelを使う場合は `USE_RETRAINED_MODEL=True` も指定してください。新しい学習結果が元の結果と同一になることは保証しません。

## 同梱CLIを直接使う場合

このディレクトリで実行します。出力先は存在しない名前にしてください。

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path

# 保存モデル、固定20回
python -m planar_snapshot.rl.planar_grasp.evaluate --config configs/success_config.json --model models/best_model.zip --episodes 20 --seed 1000 --output outputs/manual_eval20 --representative-videos

# 独立100回（ユーザーが必要な場合のみ実行）
python -m planar_snapshot.rl.planar_grasp.evaluate --config configs/success_config.json --model models/best_model.zip --episodes 100 --seed 10000 --output outputs/manual_eval100 --representative-videos

# ゼロからの長時間学習（自動実行しない）
python -m planar_snapshot.rl.planar_grasp.train --config configs/success_config.json --output outputs/manual_fresh_training --timesteps 200000 --selection-seed 2000 --device cpu
```

学習seed=42、モデル選択seed=2000〜2004、評価間隔10,000ステップです。`MlpPolicy`、Actor/Criticそれぞれ64×64、learning_rate=0.0003、n_steps=1024、batch_size=64、n_epochs=10、gamma=0.99、clip_range=0.2です。その他の実際の値と環境初期分布は `configs/success_config.json`、モデルに保存された全引数は `provenance/model_archive_data.json` を参照してください。最良モデルは成功率、同率の場合は最終EE距離で選択されます。

VecNormalizeは使っていません。観測は同梱 `env.py` に実装された固定スケーリングです。追加の正規化統計ファイルは不要です。

## 軌道・動画

元の成功動画は `videos/comparison20_representative_success.mp4` と `videos/independent100_representative_success.mp4`。いずれも対応する元評価のepisode_000です。`videos/verified_reproduction_success.mp4` は分離環境で再評価したepisode_000を描画したものです。上面図に車体、机、物体、アーム、指、カメラ画角、終了理由を表示し、終了状態を2秒保持します。動画はQt/PySide6のH.264エンコーダを利用するため、別OSではエンコーダが利用できない場合があります。

各評価に `episode_NNN_base.csv`、`_arm.csv`、`_reference.csv`、`_trace.json` があります。車体CSVは `t,x,y,yaw,v,omega`、単位は秒・m・radです。各行の速度は次の時刻まで保持され、最終行はv=omega=0です。アームCSVのq1〜q5はURDFの5関節角でrad、速度はm/s・rad/s、EE位置は世界座標mです。詳細な独立／従属関節の記録はreference.csvにあります。

## 独立性・来歴・整合性

独立namespace `planar_snapshot` にコピーし、相対importとURDFの相対配置を維持しました。`view.py` の動画エンコーダimportだけを、旧Stage 1への余分な依存を避ける同梱モジュールに変更しています。エンコーダ関数の本体は元からそのまま抽出しました。学習・運動学・把持・報酬・観測のアルゴリズムは変更していません。変更点は `provenance/packaging_adaptations.json` に記録しています。

成功実験のplanに残る主要7ファイルの過去SHA-256を現在のコピー元と照合しました。他の依存コードには成功時の過去ハッシュが残っていないため、現存するコードをコピーして固定し、同じモデルによる20回評価で一致を検証しています。過去の記録がない情報を復元したとは扱いません。

`provenance/copy_map.json` の元パス、および元JSONに残るモデルパスは来歴の記録です。実行時の参照先ではありません。コピー先は一部を除きバイト単位で同一です。モデルSHA-256、seed一覧、コードハッシュ、実測環境を保存しています。分離した一時ディレクトリに全体をコピーし、元プロジェクトと元URDFへのファイルアクセスを禁止してNotebookを実行しています。

`validation/` に再評価とセル実行の記録を保存します。計算結果は許容誤差1e-12で照合し、実時間計測であるplanning_secondsや保存先パス、動画メタデータは一致の対象外です。独立100回は元CSVの集計一致を確認します。

```powershell
python tools/manifest.py
```

manifestは自身を除く保存ファイルを列挙します。`outputs/`、Pythonキャッシュ、ローカル仮想環境 `.venv/` は対象外です。通常の実行では配布時の資産を更新しません。研究用に保存ファイルを変更した後に明示的に再スナップショットする場合だけ `python tools/manifest.py --build` を使ってください。
