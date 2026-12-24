# v25独立性能調査

Use: runtime performance
Status: C2 prototype and CPU equivalence validated

v25本学習の設定、コード、成果物には手を加えない。予備CPUプロファイルと3反復の小規模環境スイープを完了。アイドル時に全レーン・スレッド候補を環境計測し、上位のみPPO込みで検証する。CPU/CUDAの64×64対照は別カーネルで実行する。v25 GPU比較のタスクとは独立。

Source: git efd18901:src/reserch_test/v25_performance/results/performance_report.md

## C2高速化

P1、P2および区間境界に限定したP3を独立実装した。採用判断は、単体、環境回帰、PPO込みの測定範囲と未検証イベントを区別して行う。v25本体への統合は別途承認が必要。

Source: git efd18901:src/reserch_test/performance_v25_c2/README.md

v26で選択できる明示的P2バックエンドを追加検証する。既存v25への変更はない。CUDA既定はreference。

Source: git efd18901:src/reserch_test/reward_redesign_v26/c2_validation26.py
