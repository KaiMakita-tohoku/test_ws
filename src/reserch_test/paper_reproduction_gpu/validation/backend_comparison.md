# バックエンド比較

| 名前 | シミュレータ | アダプタのTorch演算 | PPO |
|---|---|---|---|
| reference | CPU逐次 | なし | Torch、指定デバイス |
| grouped_cpu | 元のCPUマルチプロセス | なし | Torch、指定デバイス |
| torch_cpu | CPU逐次 | Cの有限差分JacobianとDLSのみCPU Tensor | Torch CPU |
| hybrid | CPU逐次 | Cの有限差分JacobianとDLSのみ指定デバイス | Torch、指定デバイス |
| torch_cuda | 起動不可 | 完全なGPUシミュレータと軌道認証の等価性が未成立 | 未計測 |

GPU選択時も行動・観測は毎制御ステップにホスト境界を通過する。軌道認証、衝突、センサ、リセットを含むTensor状態管理の達成状況は実装報告を参照。
