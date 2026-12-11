# 成果物の検証

v21の実装前にハッシュ化した主要605ファイルを再計算し、すべてSHA-256が一致した。対象一覧と照合結果は `v21_sha256_before.json` と `v21_integrity.json` に保存した。

V22-AのCPU短縮モデルから代表軌跡のMP4を生成した。正常進入・移動把持・搬送成功が未発生のカテゴリは動画manifestに記録した。動画本体はSummary ZIPの容量方針に従い、ローカルの `runs/videos/cpu_smoke_v22_a/` に保存した。
