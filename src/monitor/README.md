# PCモニタの使い方

PC全体の状態（CPU・メモリ・温度・ディスク・ネットワーク・GPU・全ユーザーのプロセス）と、学習・検証の進み具合（`src` 以下の学習run、Optuna、検証ログ）をブラウザで見るページ。2026-12-24 に `src/reserch_test/monitor` から `src/monitor` へ移した。
Python標準ライブラリだけで動き、Claudeや外部APIは使わない（トークンを消費しない）。ファイルを読むだけで、実行中のrunには影響しない。

## 1. モニタを起動する（ワークステーション susuki で）

```bash
cd ~/test_ws
nohup .venv/bin/python src/monitor/server.py --port 8765 > /tmp/monitor.log 2>&1 &
```

- 動いているか確認：`curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8765/` → `200`
- 止める：`pkill -f "monitor/server.py"`
- 再起動するとモニタも止まる。そのときは上のコマンドをもう一度実行する。

## 2. 見る

### 研究室の中から
```bash
ssh -N -L 8765:localhost:8765 makita@10.240.16.129
```
このターミナルは開いたままにして、ブラウザで http://localhost:8765/ を開く。

### 家から（Tailscale）
大学のVPN・中継サーバーが使えないため、Tailscale を使う。**研究室・大学のネットワーク規程で使えることを確認してから導入する。**

初回だけ：
1. ワークステーションで導入してログインする（sudoが必要）。
   ```bash
   curl -fsSL https://tailscale.com/install.sh | sh
   sudo tailscale up          # 表示されたURLをブラウザで開き、Google等でログイン
   tailscale ip -4            # 100.x.x.x が表示される。これをメモする
   ```
2. 家のPCに Tailscale のアプリを入れ、**同じアカウント**でログインする。

毎回：
```bash
ssh -N -L 8765:localhost:8765 makita@<100.x.x.x>
```
ブラウザで http://localhost:8765/ を開く。

### スマホから（Tailscale）
スマホにも Tailscale アプリを入れて同じアカウントでログインする。ワークステーションではモニタを次のように起動し直す（1. の代わり）。
```bash
pkill -f "monitor/server.py"
cd ~/test_ws
nohup .venv/bin/python src/monitor/server.py --host <100.x.x.x> --port 8765 --token <自分で決めた文字列> > /tmp/monitor.log 2>&1 &
```
スマホのブラウザで `http://<100.x.x.x>:8765/?token=<文字列>` を開く（ブックマーク推奨）。
127.0.0.1 以外で待ち受けるときはトークンが必須（ないと起動しない）。

### Tailscale をやめる
`sudo tailscale down`（切断）、`sudo apt remove tailscale`（削除）。

## 3. 画面の見方（5秒ごとに自動更新）

- **PC全体**：CPU使用率（全体とスレッドごとの棒）、負荷平均、メモリ・スワップ、温度（センサごとの最高値）、起動からの時間、ログイン中のユーザー。
- **GPU**：使用率、メモリ、温度、電力／上限、ファン、そのGPUを使っているプロセス。
- **ディスク**：マウントごとの使用量と空き（90%超は赤）、ディスクごとの読み書き速度、ネットワークの送受信速度。
- **プロセス**：全ユーザーのうちCPU使用率の上位30件と、GPU・ワークスペースのPythonプロセス。コマンドにカーソルを合わせると全文と作業ディレクトリ。下にメモリ使用量の上位10件。
- **学習run**：直近48時間に更新された `src` 以下（同じリポジトリの他のworktree、例 `~/test_ws-ee-fast/src` も含む。名前の先頭にworktree名が付く）のすべての `learning.jsonl`（`reserch_test`、`ee_trajectory_generator`）と `log.jsonl`（`ee_trajectory_rl`、`ee_trajectory_isaac`、`ee_trajectory_far`。項目名の違いは `server.py` の `ALIASES` で吸収）。状態、遷移数／目標（`settings.json` の budget、`config.json` の stages の合計か total_transitions、`run.json` の `--transitions`）、遷移/秒、残り時間、学習中の成功率または把持率、最新の評価。行をクリックすると学習曲線。
  - 実行中：15分以内にログが更新された。
  - 停止/中断：15分以上更新がない（エラー停止か手動停止）。
  - 完了：`final.pt`、`evaluation_final_det.json`、`summary.json` のどれかがある（`log.jsonl` のrunは `stages.json`、`ee_trajectory_far` は予算まで進んだとき）。
- **Optuna・検証**：`reserch_test/*_runs/optuna/*/study.db` の試行と、`reserch_test/*_validation/*/execution.json` のエラー。

CPU・ディスク・ネットワーク・プロセスの速度は前回の更新との差から求めるため、起動直後の1回目は「…」になる。他ユーザーのプロセスは作業ディレクトリが読めないことがある。

## 4. 困ったとき

| 症状 | 対処 |
|---|---|
| ブラウザで開けない | SSHトンネルのターミナルが開いているか。ワークステーションで 1. の確認コマンドが `200` か。 |
| 「接続できません」と赤字 | モニタが止まった（再起動など）。1. で起動し直す。 |
| `bind: Address already in use` | 家のPCで既に8765を使っている。`-L 8766:localhost:8765` として http://localhost:8766/ を開く。 |
| 家から ssh がつながらない | 両方の機器で Tailscale がログイン済みか（`tailscale status`）。 |
| runが表示されない | 48時間以上更新がないrunは出ない。 |
