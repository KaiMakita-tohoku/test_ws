# v5 移動把持カリキュラム

上位の v5 Notebook を開き、GPU runtimeを選ぶ。すべての実験フラグは既定False。以下のフラグは追加セルにある。

|実験|設定|
|---|---|
|公開smoke|RUN_V5_SMOKE=True。8 rollout、評価2 seed。設定はV5_SMOKE_SETTINGS。|
|v4通常設定|RUN_V4_STANDARD_COMPARISON=True。元バンク、4 rollout最低滞在・2連続・4 rollout評価。v4高速切替の保存実験とは別。|
|v5細分化・元バンク・長さ補正|RUN_V5_COMPARISON=True、V5_BANK_PATH=None、V5_ALLOCATION='length'。|
|v5細分化・元バンク・lane割当|RUN_V5_COMPARISON=True、V5_BANK_PATH=None、V5_ALLOCATION='lanes'。|
|拡張バンク|RUN_V5_COMPARISON=True、V5_BANK_PATHに検証済みfine_bank.json。局所生成グループが跨がないことを検証。|
|v4モデル診断|RUN_V5_POLICY_DIAGNOSTICS=True、V5_DIAGNOSTIC_CHECKPOINTSに保存済みbest／latestのパス。各ZIPと同じディレクトリにprotocol.jsonが必要。|

本比較はseed42、97 rollout＝397312遷移、64×64。比較設定はV5_COMPARISON_SETTINGSに独立して定義。既定より短い滞在・連続判定・評価間隔はALLOW_FAST_COMPARISON=Trueが必要。実行前に設定、予算、バンクSHAと件数、評価seedを表示し、launch JSONへ保存。PPOはgentleで新規初期化。既定smokeの8 rolloutは公開環境での確認用。

目標区分は4 rollout、習得済みと通常Aは8、全区分は16。最終rolloutは通常Aを必ず評価する。同一checkpointでは区分の和集合を一度だけ評価する。細分バンクは固定snapshotを重複再生せず最大20件、通常Aは20 seed。バンク全体に2本しか評価軌道がないため、fine binの率はそのバンクに対する結果。終了時は通常Aの100 seedを使用し、習得判定には使わない。同じ重みが成功率版と衝突・貫通tie-break版で選ばれた場合は独立確認を共有する。

既定lane割当は習得済み8、目標40、次8、通常A8。習得済み・次が無い分は目標へ。習得済みの保持率が連続して低下した場合、次の8 laneを復習へ振り替える。現在の失敗だけでは降格しない。設定反映は各laneの次回reset。長さ補正条件では同じ遷移目標からreset確率を求める。比較は一要因ずつ変える。

## バンクの作り方
元の5成功軌道から動作を再生して採取した123状態を同梱。GPUで新規軌道を集めるには、Python環境から次を実行する。

```bash
python tools/extend_bank.py --base /path/to/v3/pickup_bank.json \
  --protocol /path/to/v4/adaptive_run/protocol.json \
  --checkpoint /path/to/v2/best_pickup_probe_single_ppo.zip \
  --checkpoint /path/to/v4/latest_single_ppo.zip \
  --trials 400 --device cuda --output expanded
```

決定論・確率的評価・既存軌道の開始姿勢近傍・さらに狭い姿勢分布を順に試す。近傍と狭い分布は基準軌道と同じ分割に固定。通常分布の新seedはseedグループで分割。すべての成功候補を元行動で再検証し、状態を個別編集しない。追加軌道が少なくても収集結果と本数を保存する。元のtrain3／eval2を含めて30／10を目標とする。全体成功率を5%と仮定した場合、3:1の分割で40成功を得る期待試行数は約800。実測成功率が0の小標本から必要数は推定できない。

`tools/compare_policies.py` はcheckpointごとに同じ状態と再現可能な方策乱数seedを使い、確率的と決定論的な結果を分ける。既定はA1と通常Aの2 seed。接近距離、検出、進入、幾何把持、終端理由を記録。回数を増やす場合は --repeats を指定する。

`python tools/build_notebook.py` で再生成。展開ソースは src/runtime/。配布Notebookに実装と元fineバンクを同梱。追加の実験出力は既存ZIP回収セルと新セルのfinallyで回収する。
