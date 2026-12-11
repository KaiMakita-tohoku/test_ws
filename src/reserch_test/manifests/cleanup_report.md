# 移動把持・搬送研究の整理

移動前は `src/reserch_test/` の直下に、v1〜v10配布Notebookと日時付きの学習ディレクトリ・ZIPが並んでいた。移動後は過去版Notebookを `archive/reward_redesign/v01/` 〜 `v10/`、日時付きの報酬再設計・単一PPOカリキュラムの実験を `archive/experiment_results/` に格納。旧パスの相対シンボリックリンクから既存のコマンドと資料を参照できる。既存の `archive/task1_d/` と `archive/historical_notes/` は保持。

移動前に83個のトップレベル項目の下の1,691ファイル、合計1,633,093,403 bytesについて、元パス、移動先、サイズ、SHA-256を `archive_manifest.json` に記録した。移動直後と再検査で1,691件を照合した。 `experiment_index.json` は実験IDから評価曲線、protocol、報告、ZIPへの索引。展開結果とZIPの両方を保存した。同一ハッシュの保存物も用途が異なる可能性があるため保持した。

現行配布Notebookと研究記録はルート、現行ソース・試験・分析は `reward_redesign_v11/`、研究記録の再生成スクリプトは `shared/tools/`、台帳は `manifests/`。旧ソースフォルダと初期系のNotebookは相互参照や再生成時のパスを維持するため、元の場所に分類のみ付けた。既存 `rl/` と共有ロボットモデル、他用途を排除できない資料は移動しなかった。URDFは既存のzentai3を解析し53 link・52 jointを確認。v11の平面幾何環境は埋め込み実装で動作し、この外部URDFに実行時依存しない。

このワークスペースでは `git status --short` が「not a git repository」を返し、Git管理・未コミットの状態やgit mvは確認できなかった。既存内容を再保存せずファイル移動で整理した。キャッシュ候補は `deletion_candidates.json` の832,486 bytes（調査時点）。物理削除は0件。依存が確定しないファイルは `file_inventory.json` のUncertain。候補の削除は承認後に別途行う。

## 復元

`python manifests/check_archive.py` で照合する。元へ戻す場合は、台帳の各トップレベル項目を対象に旧パスが対応するシンボリックリンクであることを確認し、そのリンクだけを外してアーカイブ側を元の名前へ移す。アーカイブ先と旧パスの双方を上書きしない。SHA-256は内容の確認に使用する。

既存URDFの53個の固有メッシュ参照は、隣接するmeshesディレクトリで全件解決した。同一SHA-256のアーカイブ内部グループは147組。依存と実験単位の整合性を優先し同一内容でも保持した。

整理後に旧互換パスからv10のバンドルを再生成用ローダーで読み、既存checkpoint3本の再生で60試行を完了。研究記録を一つだけコピーした空ディレクトリで全セルを実行した。v11はアーカイブを参照しない埋め込みコードで、空ディレクトリから128遷移のCPU短縮学習を実行した。

## v12更新

v12の単体CPU起動と48件の回帰が成功してから、v11の配布Notebookと開発・検証フォルダを `archive/reward_redesign/v11/` へ移動した。旧パスはシンボリックリンク。v11の169ファイル、148,022,646 bytesのSHA-256を照合し、総照合件数は1,860件。物理削除なし。実験索引にv11 CPU検証とv12の4条件CPU短縮を追加。研究記録は既存セルを維持してv12のセルを追加した。 `history_v12_append.json` に旧セルのハッシュを保存。

## v13移行

12件のルート、518ファイル、234,514,868 bytesを移動。移動前のSHA-256を全件照合。物理削除なし。

学習Notebookとソースは archive/reward_redesign/v12、日時付き実験は archive/experiment_results。元パスとの対応は archive_v12_plan.json と archive_manifest.json。復元時は台帳のルート単位で archive から original に移す。ノートブックは単体実行可能。

## v14移行

4件のルート、119ファイル、39,367,536 bytesを移動。移動前のSHA-256を全件照合。物理削除なし。

学習Notebookとソースは archive/reward_redesign/v13、日時付き実験は archive/experiment_results。元パスとの対応は archive_v13_plan.json と archive_manifest.json。復元時は台帳のルート単位で archive から original に移す。ノートブックは単体実行可能。

## v15移行

2件のルート、47ファイル、3,574,628 bytesを移動。移動前のSHA-256を全件照合。物理削除なし。

学習Notebookとソースは archive/reward_redesign/v14、日時付き実験は archive/experiment_results。元パスとの対応は archive_v14_plan.json と archive_manifest.json。復元時は台帳のルート単位で archive から original に移す。ノートブックは単体実行可能。

## v16移行

4件のルート、151ファイル、86,122,815 bytesを移動。移動前のSHA-256を全件照合。物理削除なし。

学習Notebookとソースは archive/reward_redesign/v15、日時付き実験は archive/experiment_results。元パスとの対応は archive_v15_plan.json と archive_manifest.json。復元時は台帳のルート単位で archive から original に移す。ノートブックは単体実行可能。

## v17移行

4件のルート、133ファイル、78,140,763 bytesを移動。移動前のSHA-256を全件照合。物理削除なし。

学習Notebookとソースは archive/reward_redesign/v16、日時付き実験は archive/experiment_results。元パスとの対応は archive_v16_plan.json と archive_manifest.json。復元時は台帳のルート単位で archive から original に移す。ノートブックは単体実行可能。

## v18移行

4件のルート、127ファイル、1,746,704,324 bytesを移動。移動前のSHA-256を全件照合。物理削除なし。

学習Notebookとソースは archive/reward_redesign/v17、日時付き実験は archive/experiment_results。元パスとの対応は archive_v17_plan.json と archive_manifest.json。復元時は台帳のルート単位で archive から original に移す。ノートブックは単体実行可能。
