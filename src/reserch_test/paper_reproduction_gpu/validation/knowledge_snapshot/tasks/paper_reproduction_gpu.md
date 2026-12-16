# 既存論文再現環境のTensor化

Updated: 2026-12-14
Status: hybrid prototype, full CUDA environment pending
Use: paper reproduction performance

翻案した既存Notebook A・B・Cを固定し、3手法が同じ平面シミュレータを使う。既存のカリキュラム、候補選択、グリッパ指令と報酬を維持する。この系列の比較条件は移動把持研究のv31とは独立。

TorchでPPO更新とrollout bufferを実装し、Cの相対位置DLSをバッチ化。アームモデルを既存実装とCPUで照合。連続軌道認証、イベント判定、センサ、環境リセットは参照CPU実装。CUDAの実機動作・速度、完全GPU化は未確認。長時間GPU学習は実施していない。

実装と検証は src/reserch_test/paper_reproduction_gpu/validation/implementation_report.md。
