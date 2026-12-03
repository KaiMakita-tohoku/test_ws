# CHANGELOG

## v2 — 2026-11-28

- 元Notebookを保存し、全埋め込みソースを独立したPythonパッケージへ展開。別名v2 Notebookを自動生成。
- 共通stepを行動・台車・アーム・指監査・把持・配置・終了・報酬・info・resetへ分割。
- 把持喪失を現在サブステップで判定。子クラスでのreset後の報酬/episode return修正を廃止し、reset前hookへ統合。
- 保持喪失の二重罰則とPBRS再補正を除去。終了優先順位、terminated/truncatedを明記。
- 絶対時刻・軌道を保存したB/C初期状態の必要時間チェックを追加。Phase1の残り時間特徴も15秒の実際の期限に一致させ、全Phase共通の分母config.durationで正規化。
- seed単位のRNG、独立した固定評価バンク、初期状態メタデータ/hashを追加。
- reset/captureのCPU・Tensor同期を専用メソッドへ集約。車輪位相もTensorで積分。
- 評価を必要環境数（最大64）にし、終了済み環境の更新と自動resetを停止。
- A/B/C別の実遷移数・開始/終了・生成失敗/fallbackをrollout/Phaseごとに記録。
- 固定バンク＋Reservoir履歴＋FIFO最近へ変更。設定可能な容量/選択確率、deep copyを維持。
- 学習時の初期状態生成は別テンプレートで再試行し、上限後Aへfallback。評価は禁止。異常継続時checkpoint保存停止を追加。
- 通常評価達成後のみ別100seedで確認評価。Wilson区間、移行理由、stepを保存。
- 設定バリデーションと学習予算の明示的な丸め記録を追加。
- 生成用環境を再利用し、終了infoのTensorスカラーごとの転送をまとめる。
- 単体実行・短時間学習・既存checkpoint/Optuna/動画/安定性比較の回帰テストとCPU前後計測を追加。

報酬係数・通常PPO設定・ネットワーク・97/5インターフェース・混合確率・C2/区間認証・厳密指判定は変更していません。
