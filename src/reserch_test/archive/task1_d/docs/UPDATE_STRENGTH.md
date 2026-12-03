# R30 U0～U3：更新強度と退行

対象は実在する `runs/task1_d_yaw/R30_run/checkpoints/ppo_170000_steps.zip` のみ。
R60には適用しない。既存モデル・報酬・環境・初期分布を変更しない。
R30の環境とPPO設定を継承し、新しい設定JSON4件を追加。

|条件|learning_rate|clip_range|
|---|---:|---:|
|U0|0.0003|0.2|
|U1|0.0001|0.2|
|U2|0.0003|0.1|
|U3|0.0001|0.1|

他のPPOアルゴリズム係数は同じ。計測目的でeval_freq/checkpoint_freqを全条件共通5000にする。
n_steps1024、batch64、n_epochs10、seed42も維持。勾配更新の強さ以外は揃える。
同じ追加学習ステップ予算をCLIラッパーが検査する。

## ローカルSB3 2.9.2の再開仕様

ローカルソースを確認：

- `common/on_policy_algorithm.py::_get_torch_save_params` はpolicyとpolicy.optimizerを保存対象にする。
- `common/base_class.py::load` は設定を復元・指定kwargsで上書き、_setup_model後にset_parametersを実行。
- optimizerのAdam moments/stepが復元される。4条件で元モデルとの一致を実測確認。
- PPOのtrainは最初に_update_learning_rateを呼び、lr_schedule(progress_remaining)をoptimizerへ適用。
- 読込直後のoptimizer param-group lrは保存値0.0003のままでも、最初の更新でU1/U3は0.0001へ変わる。
- clip_rangeもロード時に指定値で定数scheduleを作り直す。
- sourceモデルにはschedule進捗が保存されるが、今のLR/clipは定数なので進捗による変化はない。

`--continue-timesteps`はlearn(reset_num_timesteps=False)に対応。
追加30000なら開始170000、内部目標総数200000。n_steps単位のため実際には30720追加、終了200720。
追加50000なら50176追加、終了220176。追加40000なら40960追加、終了210960。
追加学習の横軸はすべてnum_timesteps−170000。
既存CLIの既定動作reset_num_timesteps=Trueは保持。continueを使わなければカウンタとepisode番号等が0へ戻る。
Falseでも、指定するlearn(total_timesteps=...)は「追加分」で、内部で元カウンタが加算される。
線形等の非定数scheduleを将来使う場合、この総数変更は進捗を変える。元scheduleの完全継続を保証しない。

### 完全再開ではない

SB3のPPO zipは環境・途中rollout buffer・Python/NumPy/Torch RNGの完全な状態保存ではない。
170000はロールアウト途中で保存されたチェックポイントなので、途中の経験バッファは復元できない。
ロード時seed42を再設定し、環境は新しくresetする。4条件ではこの手順を統一するが、
U0も元の170000→最終への経路をビット単位で再現する実験ではない。
optimizer状態・更新回数は引き継ぎ、seed・新環境を揃えた継続比較である。
古いepisode統計バッファがFalse指定で残る場合があるため、rollout平均報酬と固定評価を区別する。
現コードはVecNormalizeを使用せず、44次元生SI観測。外部正規化統計は存在しない。
将来VecNormalizeを追加した場合はwrapperを別途save/loadして評価時training=falseにする必要があり、
PPO zipだけの復元では不足する。本実験は正規化付きモデルを対象としない。

## 準備（実行済み、学習なし）

```powershell
python -m reserch_test.rl.update_strength prepare --output-dir runs/task1_d_update_experiment_new
```

今回生成済みの `runs/task1_d_update_experiment` を以後使用。
resume_audit.jsonにSB3版・元モデルhash・4条件の重み/optimizer一致・scheduleを保存。
fixed20.jsonは元の監視状態seed4000～4019。heldout32.jsonは独立seed900000～900031。
両方の開始/目標姿勢と44D観測を保存し、毎回同じセットを使う。
heldout32はパラメータ更新へ入れず、成功率優先選択に使用する検証集合。
最良モデル選択に繰り返し使うため、独立な最終テスト集合と混同しない。

## 学習コマンド（自動実行しない）

```powershell
python -m reserch_test.rl.update_strength train --condition U0 --experiment-dir runs/task1_d_update_experiment --output runs/task1_d_update/U0_run --total-timesteps 30000
python -m reserch_test.rl.update_strength train --condition U1 --experiment-dir runs/task1_d_update_experiment --output runs/task1_d_update/U1_run --total-timesteps 30000
python -m reserch_test.rl.update_strength train --condition U2 --experiment-dir runs/task1_d_update_experiment --output runs/task1_d_update/U2_run --total-timesteps 30000
python -m reserch_test.rl.update_strength train --condition U3 --experiment-dir runs/task1_d_update_experiment --output runs/task1_d_update/U3_run --total-timesteps 30000
```

50000等へ変更する場合は4条件全部同じ値を使用。新しい予算比較は新しいprepare先と出力先を使う。
ラッパーは元モデルのSHA256を検査し、既存train_ppoをwarm-start/continueで呼ぶ。
学習前・追加5000刻み・終了時のfixed_probe_metrics.csvとsuccess_selection/evaluations.csvに
成功率、位置条件達成率、Yaw条件達成率・終端Yaw条件率、最終誤差、実並進ゼロ時間率、
固定観測での生mean/std/飽和率を保存。元の学習コードはYaw条件指標を追加しただけ。
`initial_model.zip`は170000のカウンタを保つ。中間チェックポイントも175000等の絶対カウンタ名。
PPOロールアウト途中にある5000刻みの評価も含む（直前の完了したPPO更新の方策を評価）。

既存--selection-states機能を使用。成功率→位置条件達成率→小さいYaw誤差→小さい位置誤差。
`success_selection/best.json`から最良の別名zipを参照。初期状態より悪化した場合は学習前モデルが最良になり得る。
final_model.zipと明確に区別する。既存runが空でなければ学習CLIは拒否し、元モデルも上書きしない。

## 評価・可視化コマンド（学習後）

```powershell
python -m reserch_test.rl.update_strength evaluate --experiment-dir runs/task1_d_update_experiment --runs-dir runs/task1_d_update --output-dir runs/task1_d_update_evaluation
```

U0～U3のinitial/final/success-bestを同じfixed20/heldout32で評価。
comparison.csv/summary.json、各エピソードCSV・軌道・誤差グラフを出力。
training_comparison.pngは追加ステップ対成功率/停止側飽和率、KL、clip fraction、policy/value loss。
training_losses.csvにpolicy_gradient_loss、value_loss、approx_kl、clip_fraction、entropy_lossをタグ付きで保存。
best_final_success.pngは条件別のbest/final比較、各U*_best_final_path.pngは同じ初期状態の軌道比較。
固定観測の停止側飽和率と実ロールアウトのゼロ速度時間割合は異なる指標。
KL等はTensorBoardの実記録点を用い、固定評価時刻への欠測補間はしない。

## 検証と課題

新規3件を含む計23単体テストと構文チェック成功。PPO.learnは実行していない。
実ソースモデルで重み/Adam状態一致、変更LRの最初の更新時の反映、clip schedule、
reset_num_timestepsのTrue/Falseによる総数の違い、共通予算と呼出し経路を検証。
学習率・clip削減で退行が抑えられるかは未確認。単一seed比較であり再現性確認が必要。
clip_rangeは実際のKLや更新量への厳密な上限ではない。
R60への適用は今回行わず、R30の結果を見て判断する。
