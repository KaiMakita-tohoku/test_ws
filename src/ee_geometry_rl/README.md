# ee_geometry_rl：幾何条件と強化学習だけのEE軌道生成

評価器・Flow・Yawの最適化・候補の選択を使わず、全身で動かしやすい高速・非停止のEE軌道を強化学習で直接獲得する。設計・基準・結果は `knowledge/tasks/ee_geometry_rl.md`。

| ファイル | 内容 |
|---|---|
| `config.py` | 全ての数値（幾何の重みと距離は暫定）、切り替え（`LEAVING`、`EXIT`） |
| `trajectory.py` | 行動→1本の軌道。Yawは並進方向＋相対角、出発の直進なし、把持の節点の番号を軌道ごとに持つ |
| `geometry.py` | 机との関係：後端の向き、過剰進入、後退、机上横断 |
| `reward.py` | 物理の結果と幾何費用の合計 |
| `train.py` | 軌道単位PPO。`check`（最大2回の更新）、`main RUN G`（承認後） |
| `event.py` `event_train.py` | 方法C：保持の確定時に離脱を決める（2回の意思決定）。`tests/test_event.py`、設計は `knowledge/tasks/ee_event.md` |
| `evaluate.py` | 保存済みデータでの検証、時間、並列数、図、動画 |
| `leaving.py` | 離脱の検証：スプラインの結合、離脱先、把持状態との関係、学習信号（学習・物理なし） |
| `main3.sh` `tests/test_pitch.py` | g3（`PITCH=1`）：学習と標準評価を続けて実行（要承認）、Pitchの単体試験。`knowledge/tasks/ee_pitch.md` |
| `reach.py` | 到達可能性の評価関数（姿勢・速度・連続走行）。検証で不合格のため報酬には未使用。`knowledge/tasks/ee_forward.md` 5章 |
| `tests/test_all.py` `tests/test_reach.py` | 単体試験 |

`src/` から `python -m ee_geometry_rl.train check` の形で実行する（シミュレータ側に同じ名前のモジュールがあるため、パッケージにした）。スプライン、物理、把持の判定、観測、PPOは `src/ee_motion` のものを使う。学習済みの重みは使わない。

Git管理外：`cache/`（重み、軌道）、`results/videos/`。開始条件は `src/ee_motion/cache/main_starts_*.pt`（`python main5.py starts G` で作り直せる）、保存済みの全身探索は `src/ee_motion/cache/{cand,phys,whole}_*.pt`（この端末の `/home/makita/test_ws-ee-fast`）。
