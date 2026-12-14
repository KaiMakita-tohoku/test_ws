# C2 P2バックエンド統合検証

NumbaPlanは基準Quinticを継承する。再計画と制動の元実装を、候補軌道の生成型だけを指定した専用名前空間で使用する。別環境のクラスや名前空間には作用しない。
係数は読み取り専用、durationは不変。再構成・deepcopyではキャッシュを再作成する。
P2の倍精度カーネル、元の根計算、外向き丸め、区間認証、制約とfallbackを維持する。

候補比較は10000件、認証不一致は0件、連続量の最大絶対差は0.0。

## 人工イベント直前状態

- finger_penetrationの再現イベント finger_penetration。比較一致 True。
- normal_entry_or_moving_graspの再現イベント normal_entry, moving_grasp。比較一致 True。
- holding_failureの再現イベント normal_entry, holding_failure。比較一致 True。
- successの再現イベント normal_entry, success。比較一致 True。

## PPO込み計測

- reference (cpu) 243.52秒、16.82遷移/秒。
- numba (cpu) 117.56秒、34.84遷移/秒。

アイドル条件での3反復およびCUDAは未計測。Notebookで再計測できる。CUDAの既存実装が使用するネイティブ認証と、CPU認証に揃えたP2対照は別の比較。
