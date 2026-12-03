# 即時把持・5次元PPOの新規学習準備

## 確認結果

現行の即時把持環境をそのまま使用する。環境・報酬・関節制限・カメラ・PPOハイパーパラメータは変更していない。
新設定`rl/experiments/planar_grasp_instant_fresh.json`は既存`planar_grasp_twist.json`と値が完全一致するコピー。

- 行動5次元: v、omega、Shoulder_Revolve、Shoulder_Bend、Elbow_Twist。
- Elbow_Bendは高さ795 mmを維持する従属関節、Wrist_Twist=0。
- 観測86次元、単一Actor MLP [64,64]、Critic [64,64]。
- 指先から正常進入したら即時捕捉し、速度0.2 m/s以上なら成功。
- 側面・根元からの不正進入は失敗。
- 旧設定のclose_seconds等は互換性のため残るが、現行の即時把持では待たない。

PPO設定は従来どおりlearning_rate=3e-4、n_steps=1024、batch_size=64、n_epochs=10、gamma=.99、clip_range=.2。
学習seedは42。モデル作成は`make_fresh_ppo`のPPO(...)だけで、学習CLIにはモデル読込・再開オプションがない。
既存ZIP、チェックポイント、教師データ、旧方策の重みは使用しない。

## seedと出力先

|用途|seed|エピソード数|
|---|---|---:|
|学習環境・PPO初期化|42|学習中の乱数ストリーム|
|学習中の固定モデル選択|2000〜2004|毎回5|
|既存55%との比較|1000〜1019|20|
|独立した最終評価|10000〜10099|100|

モデル選択は初期状態（0ステップ）と10000ステップごと、終了時に行う。
比較用20 seedと独立100 seedは新しい学習・モデル選択に使用しない。
100回評価はユーザーが実行する。今回Codexは実行していない。

準備済みの親ディレクトリ: `../runs/planar_grasp_instant_fresh_experiment/`。
そこにplan.json、設定コピー、smoke.jsonを保存した。
**学習出力の子ディレクトリtrainは作成していない**ので、下記コマンドが新規作成できる。
train/eval20/eval100が既にあれば既存の保護機能で拒否する。再実験では新しい出力先を使う。

実験計画のリポジトリ内コピーは`rl/experiments/planar_grasp_instant_fresh_plan.json`。
設定、seed一覧、保存先、ソースSHA-256、旧55%結果のSHA-256を記録している。

## 実行コマンド

作業ディレクトリ: `C:\Users\m-kai\OneDrive\Documents\python`。

学習（新規初期化、200000ステップ指定）:

```powershell
python -m reserch_test.rl.planar_grasp.train --config reserch_test/rl/experiments/planar_grasp_instant_fresh.json --output runs/planar_grasp_instant_fresh_experiment/train --timesteps 200000 --selection-seed 2000 --device auto
```

SB3はrollout単位で終了するため、n_steps=1024を維持すると実ステップ数は通常200704となる。
200000に厳密に合わせるためのPPO設定変更はしていない。指定値と予想実ステップ数を計画に明記した。

終了後、best_modelで比較用20回と成功・失敗代表動画:

```powershell
python -m reserch_test.rl.planar_grasp.evaluate --model runs/planar_grasp_instant_fresh_experiment/train/best_model.zip --episodes 20 --seed 1000 --output runs/planar_grasp_instant_fresh_experiment/eval20 --representative-videos
```

独立100回:

```powershell
python -m reserch_test.rl.planar_grasp.evaluate --model runs/planar_grasp_instant_fresh_experiment/train/best_model.zip --episodes 100 --seed 10000 --output runs/planar_grasp_instant_fresh_experiment/eval100 --representative-videos
```

各評価セットで成功・失敗を最大1本ずつ保存する。動画不要なら`--representative-videos`を省略できる。
評価はデフォルトで決定的方策。旧55%結果も決定的・同じ20 seedなので比較できる。
汎化性能は別の独立100 seedで判断する。

## 保存内容

train:

- `initialization.json`: fresh_random、source_model=null、resume=false、初期学習カウンタ0、学習/選択seed、設定と空間次元。
- `config.json`: 実際に使った設定。
- `success_curve.csv/png`, `evaluation_history.jsonl`: ステップ数に対する固定評価結果。
- `monitor.csv`, `tensorboard/`: 学習ログ、報酬成分、参照制限量、PPO標準指標。
- `checkpoint_*.zip`, `best_model.zip`, `final_model.zip`: チェックポイント、最良、最終を区別。
- `best_selection.json`: 最良モデルを選んだステップ・評価値・seed。

選択基準の第一は非停止成功率。同率時の補助は従来どおり最終EE距離。
評価ログにsuccess_rate、normal_entry_rate、stopped_grasp_rate（速度不足）、finger_penetration_rate（不正進入）、
collision_rate、mean_grasp_speed_m_s、mean_grasp_time_sを記録する。
終了理由別件数はJSONLへ保存し、CSVはスカラー列で保存する。

eval20/eval100:

- `summary.json`: 各率、成功時平均速度・時間、終了理由別`termination_counts`、実行したseed一覧。
- `episodes.csv`: 各回の終了理由・捕捉・速度・時間。
- 車体/アーム/参照CSV、trace JSON、代表図。
- `representative_success.mp4`, `representative_failure.mp4`: オプション指定時、最初の成功・失敗を各1件。

動画は**既に評価した軌道**から作り、追加の方策実行は行わない。
選んだエピソード、seed、終了理由、期待/実測再生時間をsummary.jsonへ保存する。
成功または失敗が1件もなければ、その動画は生成せずnullとして記録する。存在しない例は作らない。
従来の`--video`（先頭1回の動画）もそのまま使える。

## 今回実行した短時間確認

PPO.loadとPPO.learnを例外に置き換えて、新規モデル作成と予測だけが動くことを確認した。
3制御ステップ（0.3秒）実行し、学習カウンタ0、最適化更新0、重み不変を確認。
同じseedで作った2つの新規モデルの重みも一致した。
即時把持の状態遷移、5次元行動・86次元観測、設定値不変、seed分離、指標、代表動画選択を含め15テスト成功。
構文チェックとCLIオプション確認も成功した。

200000ステップ学習、20/100回の学習後評価、学習後代表動画は今回実行していない。
モデルはまだ学習されておらず、best_model.zip等は学習コマンド実行後に生成される。

```powershell
python -m unittest reserch_test.test_instant_fresh_training reserch_test.test_instant_entry_grasp -q
```

## 変更・保持

- 新規: 学習設定、実験計画JSON、`test_instant_fresh_training.py`、本書。
- 更新: `train.py`（新規生成関数、選択seed引数、初期化/選択監査ログ）、`evaluate.py`（終了件数、seed一覧、代表動画）。
- 不変: 環境、報酬、正常進入/即時把持、アーム生成器、関節制限、カメラ、PPOハイパーパラメータ。

変更前バックアップ: `../project_backups/before_instant_fresh_training_20261118_180413/`。
210ファイル、13,227,106 bytesを保存し、全コピーのSHA-256を照合した。
既存モデル・学習ログ・評価結果は変更・上書きしていない。Git操作・追加学習は行っていない。
