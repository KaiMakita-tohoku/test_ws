"""Record the Stage 2 preparation evidence in the report and research notebook."""
import json

from common import CONFIG, HERE, read
from stage2_diagnostics import assess, short_horizon_correction

directory=HERE/'runs/stage2_diagnostics'
data=assess(directory)
if data is None:
    raise SystemExit('45 s trajectories have not all been collected')
corrected=short_horizon_correction(directory)
queue=read(CONFIG/'stage2_initial.json')
def combined(condition,kind):
    entries=[corrected[a][condition]['optimization'][kind] for a in ('initial','final')]
    return sum(m['mean']*m['n'] for m in entries)/sum(m['n'] for m in entries)
reference=read(directory/'near_dwell.json')
table=['| 条件 | 距離 | 方向 | 進入 | κ | 停止リターン 平均 / P10 | 初期探索−停止 平均 / P10 | 最終探索−停止 平均 / P10 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
def formatted(metrics):
    return f"{metrics['mean']:+.2f} / {metrics['p10']:+.2f}"
for config in queue:
    name=config['label']
    w=config['weights']
    ranks=[data[x]['weights'][name]['delta_vs_stop' if x!='stop' else 'returns']
           for x in ('stop','initial','final')]
    table.append(f"| {name} | {w['distance']:.3f} | {w['direction']:.3f} | {w['entry']:.3f} | "
                 f"{w['safety']:.2f} | "+' | '.join(map(formatted,ranks))+' |')
reasons='\n'.join(f"- {name}の安全違反率 {result['safety_rate']:.0%}。終了理由 {result['reasons']}。"
                  for name,result in data.items())
geometry=['| 条件 | 近接停止 | 正常進入から搬送 | 把持後の衝突 |','|---|---:|---:|---:|']
for row in queue:
    name=row['label']
    scores=[reference['matched_prefix'][k]['scores'][name] for k in ('stop','entry','collision')]
    geometry.append('| '+name+' | '+' | '.join(f'{v:.2f}' for v in scores)+' |')
lines='\n'.join(table)
dwell='\n'.join(geometry)
text=f"""# v21 Stage 2 開始前の準備

W0〜W7をSQLiteの「v21_stage2_fixed8」に指定順で登録。学習は未開始。W0〜W6の表にない重みはR20-1から継承し、W7はStage 1のTrial 2876の全重みを使用する。固定比較は学習seed 42、共通評価seed 31000〜31019、V20-Dと同じ通常PPO・環境、各65,536遷移。評価時点は0／16,384／32,768／65,536。初期8条件はNopPrunerで完走し、条件間の初期モデルハッシュを照合する。全8条件の完了後に追加探索へ切り替え、既定では追加16 Trialで段階的Pruningを使う。

## 45秒制限の探索診断

通常Aの共通seed 21000〜21019で、停止、初期ActorのgSDE探索、保存済みV20-D最終ActorのgSDE探索を比較した。各20本。共通seedで台車姿勢・独立関節角・観測のresetハッシュを別途照合した。早期終端を含め、45秒制限を持つ全エピソードをγ=0.995で再採点した。P10は各seed差の10パーセンタイル。停止との差を先に求め、それから集計した。軌跡固定の比較なので、違反率自体は重みで変化しない。

{lines}

{reasons}

平均の高さだけで既定比較から外す処理は行わない。学習後の方策の改善を示す値としては使わない。生リターン、順位、seed別の差は `runs/stage2_diagnostics/exploration_45s.json` に保存した。

## Stage 1の停止対照に関する訂正

前進専用設定で旧収集スクリプトの正規化台車指令0は中速前進だった。実速度で確認し、v21の停止指令を−1に修正した。旧Stage 1の「探索−停止」は、台車が物理的に停止した対照との差としては解釈できない。今回は保存済みの5秒探索を、真正な停止軌跡の最初50ステップでも再採点した。初期Actor・最適化seedの平均差はW0で {corrected['initial']['W0']['optimization']['legacy']['mean']:+.2f} から {corrected['initial']['W0']['optimization']['corrected']['mean']:+.2f}、W7で {corrected['initial']['W7']['optimization']['legacy']['mean']:+.2f} から {corrected['initial']['W7']['optimization']['corrected']['mean']:+.2f} に変わった。両Actorを合わせた従来集計に対応する平均差も、W0で {combined('W0','legacy'):+.2f} から {combined('W0','corrected'):+.2f}、W7で {combined('W7','legacy'):+.2f} から {combined('W7','corrected'):+.2f} となった。旧Studyは再最適化せず、比較条件W7のパラメータはそのまま保存した。訂正後の集計を `runs/stage2_diagnostics/stage1_short_horizon_correction.json` に保存した。

## 近接滞在と衝突の診断

保存済み同一状態の分岐ハッシュが一致することを照合した。停止枝は把持前EE距離0.20 m以内で前方30°の向きを42.5秒維持し、エピソード時刻45秒で終了した。比較値は共通分岐時点からの割引学習リターン。

{dwell}

この分岐ではW2・W6・W7の近接停止は正常搬送を下回った。別の45秒診断でも、今回の未把持滞在・把持後停止は同じwitnessの搬送成功を上回らなかった。W7の差は分岐で約10.9、密報酬の理論上限は220.52で、他の姿勢・初期状態で滞在が有利になる可能性は残る。W7は比較条件であり、Stage 1の順位だけで最終候補へ進めない。

W3は同一分岐で、移動把持後に衝突させる行動が近接停止を上回った。安全費用を下げた際の報酬ハッキングの兆候として、W3は固定8条件で学習する診断専用条件とし、Stage 3への自動選定から除外した。衝突時の物理終了・制約は共通。

## 実行と検証

Notebook第2節で `STAGE2_PHASE="initial"`、CUDAデバイスを指定し、`RUN_PPO_OPTUNA=True` と `APPROVE_PPO_OPTUNA=True` を設定して第11節を実行する。全8条件終了後のみ `STAGE2_PHASE="additional"` を選べる。診断を取り直す場合は `RUN_STAGE2_45S_DIAGNOSTICS=True`。これらの実行・承認フラグは既定False。CUDA未検出時は学習を開始しない。

全rolloutに観測、生行動、旧log-prob、報酬成分、終端観測、Critic値、生Advantage、実ミニバッチ正規化値を圧縮保存。時間、速度、近接と違反前の要約も記録する。勾配の入力を再構成する資料として、0遷移と各rollout後のモデルを保存する。成分別の勾配自体は今回計算していない。

CPU統合試験で固定キュー、初期Pruning無効、CUDAガード、0遷移評価、圧縮ログの報酬再合成と正規化値を確認した。以前の通常PPOのCPU実測17.7遷移/秒では8条件の学習約8.2時間に評価・保存時間が加わる。新ログ込みのGPU所要時間、GPUでの初期重み一致の実測、長時間安定性は未検証。長時間GPU本探索は開始していない。
"""
(HERE/'reports/stage2_readiness.md').write_text(text)
history=HERE.parent/'planar_grasp_research_history.ipynb'
book=read(history)
book['cells']=[c for c in book['cells'] if c.get('id')!='v21-stage2-readiness']
book['cells'].append(dict(cell_type='markdown',id='v21-stage2-readiness',metadata={},source=text.splitlines(True)))
history.write_text(json.dumps(book,ensure_ascii=False))
print(lines)
print(reasons)
