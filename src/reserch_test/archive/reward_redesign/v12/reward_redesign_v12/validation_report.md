# v12検証結果

- v11の同一履歴6分岐を共通20 seedで再走し、20組すべてでprefixハッシュが一致した。全seedと実動作の両方を報告した。Reward Bは継続対長期離脱指令が14勝／5同点／1負、実際に離脱した内訳は12/12勝。範囲外方向の実範囲外は2/20。 [選定再分析](v11_selection_analysis.md)
- 4条件すべてCPUで512遷移・1更新を完了。ガウスA/CとgSDE B/Dの各完全重みハッシュが一致し、4条件の共通部分はすべて一致。gSDEで再サンプリングをstep 0、4に観測した。 [探索分析](exploration_analysis.md)
- 回帰48件に合格。v11からの衝突、指貫通、センサ・成功判定、距離報酬とC2認証の回帰を維持。保存seed 90016の診断を報酬A/B両方で再走した。把持・搬送成功は7.02秒で真値とセンサが一致し、把持前停止は45秒の時間切れ、衝突診断は1.66秒で車体衝突。後者2経路はセンサ・真値とも把持・搬送成功なし。両報酬で終了種類と時刻が一致。
- 最小記録を更新しない反復では共通の移動中ボーナスは再付与されない。乖離項は非正で、把持後は無効。既存センサ入力と既知座標を維持し、物理真値を使う新しい観測・報酬は追加していない。
- Notebookだけを空ディレクトリにコピーして、依存導入済み環境で全フラグFalseの展開とV12-Dの512遷移・1更新を確認。全フラグ既定False。
- GPU学習と長時間学習は未実行。固定軌道の候補順位から学習時の安全性・把持獲得・速度維持は判断できない。512遷移の短縮学習では代表的な学習成功を観測していないため、その保存機能は実際に成功イベントが出たときに使用する。

開発検証は `python -m unittest discover -s tests`、`python tools/smoke_v12.py V12-A`（B/C/Dも同じ）、`python tools/check_standalone_v12.py`、`python tools/verify_witness_v12.py`。分岐の再走は `python tools/replay_branches_v12.py branch_continue` 等6条件、集計は `python tools/analyze_v12.py`、描画は `python tools/plot_v12.py`。

別のCPU確認では制限時間を0.3秒にした通常Aで代表的な時間切れを記録した。実バッファに保存された90次元観測・行動・GAEを末尾まで対応付け、返却報酬と成分合計の一致を確認した。 `validation/representative_timeout_excerpt.json`。
