# 全身モデルに基づくEEの到達可能性

Updated: 2026-12-28
Status: 手順1〜10完了（定式化・検証・分析・提案まで）。学習への組み込みは未実施、第15段階の強化学習は保留

ユーザー仕様（2026-12-28「全身モデルに基づくEEの到達可能性・運動実現可能性の定式化」、「把持方向によるアームと机の干渉の重点評価」、手順4〜10の承認）。実装は `src/ee_reachability`（ブランチ `ee-fast-long-range`）。診断用で、教師や方策にしない。「見つからない」は探索での未確認で、不可能の証明ではない。制限値の一部は暫定（`settings.json`）。

## モデル

Source: src/ee_reachability/results/check.json

- FKはMuJoCo・Pinocchioと10⁻¹³で一致。

Source: src/ee_reachability/results/isaac_check.json

- Isaac Simとは61リンク・200姿勢で0.012 mm以内。スライド10条件すべてで立つ。

Source: src/ee_reachability/README.md

- 5軸アームは、台車を固定して水平姿勢を保つと、XYZ＋Yawを自由に指定できない（証明）。台車の移動が前提になる。
- 車輪の上下機構は車体を傾ける（Pitch +15.8°〜−10.4°、水平はスライド0.144 mだけ）。

## 机での把持（静的、400場面×24方向）

Source: src/ee_reachability/results/tables.log

- 最も近い縁に対する把持Yawが0〜75°なら100%届く。90°で95〜97%、180°で49〜60%。届かない把持の94%で上腕が最も深く当たる。
- スライドで届く把持は78.7%から82.0%に増える。Pitchだけで81.8%。
- 縁と平行な把持の深さは、天板0.75 mで20 cm（スライドありで25 cm）。

Source: src/ee_reachability/results/vary.log

- 机の下に車体を入れられないと、縁と平行な把持の深さは10 cmに半減する。

## 保存済み方策の動作を1本の連続した全身動作でたどれる割合（各約256エピソード、各1 seed）

Source: src/ee_reachability/results/paths.json

- D3-G 55.9%、D4 62.9%、E3 65.2%、R3 68.2%、B3 93.0%（EEの成功は97〜99%）。スライドなしでは46〜57%、B3 87.5%。

Source: src/ee_reachability/results/analysis.json

- 進入20〜25 cmでも、把持Yaw 0〜45°なら93%、90°以上なら44%。成否の予測のAUCは深さだけ0.83、深さとYawで0.88。
- 失敗で当たるのは上腕と台車。取り去るときの接触が最も長い。

Source: src/ee_reachability/results/sensitivity.json

- 台車の加速度を暫定値3 m/s²の半分にすると、R3の96エピソードで77%から53%に下がる。ほかの暫定値の影響は小さい。

## 提案（未実装、ユーザーの判断待ち）

一律の深さの減点を、把持Yawと天板の高さに応じた「当たらない全身姿勢の残り具合」に置き換える。先に評価へ入れる。加速度の上限は実機の台車の値を測って決める。
