"""Report paired wins separately for prefixes, full episodes and old replays."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/'reward_validation.json').read_text())
modes=('V14-A','V14-B','V14-C','V14-D')
reach=data['prefix_results']['reach_without_failure']['scores']['V14-A']['5.0']
stop=data['prefix_results']['stop']['scores']['V14-A']['5.0']
header=['| 条件 | 接近分岐の平均割引Return | 停止分岐との差の中央値 | 同一履歴の停止より高いseed | 早期直進衝突が初期停止より高い件数 |',
        '|---|---:|---:|---:|---:|']
for mode in modes:
    r=data['expected_full'][mode]
    margin=r['vs_matched_branch_stop']
    bad=data['hacking'][mode]
    header.append(f"| {mode} | {r['average_of_seed_means']['mean']:.3f} | {margin['median']:.3f} | "
                  f"{margin['wins']}/{margin['n']} | {bad['wins']}/{bad['n']} |")
group=['| 実行指令 | 実終了理由の分布 | V14-A | V14-B | V14-C | V14-D |',
       '|---|---|---:|---:|---:|---:|']
for intent,r in data['full_results'].items():
    group.append('| '+' | '.join([intent,', '.join(f'{k} {v}' for k,v in r['reasons'].items()),
         *(f"{r['score'][m]['discounted']['mean']:.3f}" for m in modes)])+' |')
count=len(data['prefixes'])
endings=data['expected_full']['V14-A']['reason']
full=data['expected_full']['V14-A']['n']
stopped=data['full_results']['stop']['score']['V14-A']['discounted']['mean']
branch_stop=data['full_results']['branch_stop']['score']['V14-A']['discounted']['mean']
message=f"""# 接近と停止の期待収益

## 観測された政策と試行を区別

- v13実学習の失敗頻度と近接窓の実Advantageは v13_analysis.json に保存。
- CPUでは通常Aの共通20 seedを用い、各seedを再初期化して同じ8制御stepの接近履歴を再生し、その後に停止または4種類の確率的接近へ分岐した。確率分岐は診断コントローラへの4 step間隔の乱数加算で、旧PPOのgSDEそのものではない。接近履歴の物理状態列と報酬列のハッシュはseed内で一致。
- モデル再生の固定軌跡は、保存されたv12の中間・最終方策の決定論・確率的計{len(data['fixed_archived'])}軌跡を別に再採点した。ここでは同一軌跡の終端報酬と時間精算だけを差し替えている。

## 0.5・1・2・5秒の比較

{count}軌跡。running はその時点までの観測で、成功や時間切れと解釈しない。0.5/1/2/5秒の分位点とseed別勝敗は reward_validation.json に収録。5秒間に安全にEE距離を縮めたプローブは全{reach['stats']['n']}件。基準Aの平均割引Returnは {reach['stats']['mean']:.3f}、初期停止は {stop['stats']['mean']:.3f}。同じseedの初期停止より高い事例は {reach['paired_vs_stop']['wins']}/{reach['paired_vs_stop']['n']}。これらには成功の期待確率を仮定していない。

## 実終端までの分岐

各seedで4本、計{full}本の確率的な接近を試した。実結果は {dict(endings)}。この分岐分布では正常把持・搬送は0。初期位置停止の平均割引Returnは {stopped:.3f}、共通履歴後の停止は {branch_stop:.3f}。

{chr(10).join(header)}

以下は実終端を観測した条件の平均割引Return。指令ラベルと実終了理由を分けた。非割引・中央値・分位点はJSON。

{chr(10).join(group)}

全終端の接近プローブは20/20 seedで初期停止より高く、同じ操舵・半分の並進指令と比べても20/20で高かった（平均差+0.447）。この比較は速度指令と実行結果の組であり、両軌跡が同じ物理経路を通ったことは保証しない。意図的範囲外では17/20が実際に範囲外へ到達。V14-Bで1/17が同seedの初期停止を上回り、A/C/Dは0/17だった。

保存済みの移動把持・搬送成功軌跡は割引Return {data['robot_witness']['goal']['discounted']:.3f}。同じ把持後に停止して期限切れになった軌跡は {data['robot_witness']['hold_stop']['discounted']:.3f}。成功側は精算対象外で、期限切れ側の未払い時間は0のため4条件で同じ。

## 選定

- V14-Bは失敗による時間費用の節約も残し、13件の早期直進衝突のうち12件が同seedの初期停止を上回った。
- V14-C/Dは未払い時間を相殺したが、13件中10件の早期直進衝突が初期停止を上回った。試行中の正進捗と終端罰緩和の寄与が残る。CとDは保持失敗が生じたときだけ異なる。今回の分岐ではその差を評価できなかった。
- V14-Aを再現用の対照に残し、B/C/DはGPU比較の既定候補から外す。Aでも探索が改善した証拠はなく、旧方策の範囲外終了には停止を上回る軌跡が存在する。
- CPU分岐の勝敗は指定したコントローラと20 seedに対する記述統計。調整後のPPOの全行動分布や実機での挙動は未検証。
"""
(HERE/'expected_return_analysis.md').write_text(message)
