from pathlib import Path
import csv
import json
from experiment import HERE,W2,CONDITIONS,POINTS,SEEDS,hardware,read,write
from export22 import aggregate,archive

root=HERE/'runs'
reports=HERE/'reports'
audit=read(root/'v21_w2_audit.json')
valid=read(root/'validation.json')
short=read(root/'cpu_selected/results.json')
selected=read(root/'optuna/selected_reward.json')
spec=selected['spec']
mixing=dict(alpha=[1,1,1,1],floor=.25,clip=5.,mode='confidence')
cpu_full=root/'cpu_full/V22-B/complete.json'
full=read(cpu_full) if cpu_full.exists() else None
for condition in CONDITIONS:
    write(root/'configs'/f'{condition}.json',dict(condition=condition,weights=W2,
        critic='single' if condition=='V22-A' else 'four heads',
        actor_advantage='standard PPO' if condition=='V22-A' else 'sum' if condition=='V22-B' else mixing,
        reward=spec if condition=='V22-D' else {'form':'baseline'},
        seed=42,envs=64,n_steps=64,lr=.0001,batch=64,epochs=3,gamma=.995,gae_lambda=.95,
        clip=.2,sde_frequency=4,episode_seconds=45,gpu_budget=65536,evaluation_points=POINTS,
        evaluation_seeds=SEEDS))
write(root/'optuna/selected_mixing.json',dict(C=mixing,D=mixing,
   rationale='Equal coefficient reference; retain but attenuate no-event rare head; rollout fixed; no second normalization'))
w2=audit['conditions']['W2']
lines=['| 学習遷移 | レーン | エピソード番号 | 終了理由 | 旧→更新直後→最終 log-prob | Phase 2の記録時間 s |',
       '|---:|---:|---:|---|---|---:|']
for e in audit['grasp_reward_events']:
    by={p['steps']:p for p in e['checkpoint_reassessment']}
    probs=' → '.join(f"{by[step]['log_prob']:.3f}" for step in (e['rollout']-4096,e['rollout'],65536))
    lines.append(f"| {e['step']} | {e['lane']} | {e['episode']} | {e['episode_terminal_reason'] or e['reason']} | {probs} | {e['logged_post_grasp_phase2_s']:.2f} |")
summary='\n'.join(lines)
(reports/'v21_w2_analysis.md').write_text(f"""# v21 W2 原ログ再集計

把持報酬3回、Phase 2 285遷移を再現。うち遷移32,001は車体衝突と同時。安全違反ステップを除く把持前のrollout正規化Advantageは15 cm以内+0.180906（25遷移）、10 cm以内+0.485385（13遷移）。45,056までのrolloutには搬送経験があり、その後は0。最終評価は決定論・確率的とも正常移動把持と搬送0。決定論的平均台車速度0 m/s、確率的0.15548 m/s。全8条件の決定論的平均は0〜0.00138 m/s。

{summary}

3件とも固定観測・行動の対数確率は当該更新の直後に上昇し、最終時点には直後より低下。最初の2件は更新前も下回った。最終モデルの前進出力平均は3件の観測で−1.26〜−1.35。停止方向への平均の移動と探索継続は両立している。実ミニバッチの3 epochで、報酬イベント自身のAdvantageは全3件で正だった。同時衝突の例は安全な把持成功として数えない。勾配競合が原因だったか、PPO clippingがどの更新を止めたかは、この単一Criticの原ログから断定できない。

NPZに保存済みの生観測・行動、距離、速度、各成分、Critic値、TDとミニバッチAdvantageは機械可読監査に収録。真値保持、明示的なグリッパ相対位置、EE世界位置、角速度と完全なRNG・物理状態は取得不能。Phase 2の時間は連続保持の代理であり、真値保持時間とは扱わない。36,864と65,536モデルの20 seed確率的再評価では正常進入・把持・搬送0。元のイベントの再現動画は作っていない。
""")
(reports/'validation_report.md').write_text(f"""# CPU検証

旧回帰48件とv21追加4件を通過。W2保存{valid['archived_transitions']:,}遷移の再合成誤差は最大{valid['max_reward_error']:.3g}、終端までのエピソード誤差は最大{valid['max_episode_error']:.3g}。同一の停止入力によるv21とAの観測・報酬・物理終端はビット一致。前進指令−1の速度・角速度は0。人工系列で成分GAEの和、期限と外部truncationの分離、rollout境界、PBRSのテレスコーピングを確認した。

4条件を64環境で128遷移、保存・復元後に追加128遷移。初期Actor SHA-256は全条件 {short['V22-A']['initial_actor']}。B〜DのHead更新とActor変更、正規化、log-prob、独立Optimizerを確認した。短縮試験は0.4秒エピソードで、タスク性能の検証には使わない。通常45秒環境・4096遷移の追加試験は {str(full['seconds'])+'秒でB完了' if full else '同梱時点では完了データなし'}。

Notebookの全セルを、フラグ既定Falseの状態で2つのインプロセスKernelから実行した。Jupyter GUI、実CUDA、複数GPUは未検証。
""")
(reports/'reward_optuna_report.md').write_text(f"""# Study R

基準、広域密、符号付き進捗、最短距離更新、混合、PBRSをCPUで比較。距離関数は指数・逆数・線形を試し、Study Rは20件の動作段階を含め計220 Trial。比較要因を絞るため安全性費用、時間、方向・進入、把持、搬送重みはW2に固定した。既存の最短更新方式は固定軌跡では良い指標もあったが、既往版で学習が止まった構造の再実装を初回条件には採らなかった。

Dの暫定候補はTrial {selected['trial']}。距離の上限距離 {spec['scale']:.6f} m、密報酬倍率 {spec['dense']:.6f}、符号付き進捗係数 {spec['progress']:.6f}。同一分岐の搬送−近接停止はW2の39.50に対し45.57。20本の早期衝突・範囲外の回避順位を維持。接近反復の20本のうち正の差が残る例があり、無条件のハッキング不在は確認していない。W2再生45秒の差は、中間でW2 −19.52／候補−19.52、最終で−12.44／−12.66。P10は改善したが探索平均の一貫した改善は確認していない。正しい停止対照を使い、成功分岐は1件。アーカイブの初回距離は初回観測を使うため、最初の1ステップの進捗を0として再生した。オンライン環境ではreset時の観測から計算する。
""")
(reports/'mixing_diagnostics.md').write_text("""# Study M

M0〜M5と常時使用・信頼度・下限/クリップ方式を実CPU rolloutで20 Trial比較。保存された勾配は更新前の固定観測・行動の一次近似。実PPOの各epochのパラメータ変化とは区別する。実rolloutに把持が乏しいためM4の安全勾配との高い類似度だけで採用を決めない。

初回C/Dは共通M0、標準偏差下限0.25、正規化後クリップ±5、全体の再正規化なし。Grasp/Transportは報酬無しでも0.2の寄与を残し、イベント頻度とAdvantage分散で増やす。Critic損失にこの因子を掛けない。この選択は停止改善や安全性向上の結論ではない。成分別、合成、Actor出力の前進・アーム重み行の勾配ノルムとコサインを保存した。
""")
(reports/'design_specification.md').write_text("""# v22構成

AはW2/通常PPO、BはW2/4Head加算、CはW2/4Head Mixing、Dは距離報酬構造変更/同じMixing。単一Actor、147観測、5行動、関節目標角。gSDE周期4、64×64、γ .995、λ .95、学習率1e-4、clip .2、3 epoch、batch 64。特徴抽出はパラメータを持たないFlatten、Actor/CriticのMLPは別。Criticの内部MLPを4出力で共有し、損失はHead MSE平均。既存のセンサ観測と物理終了を使い、診断用真値はActorやタスク報酬へ入力しない。初期Actorへのコピー元は当該条件内で新規生成したseed 42の参照Actorで、過去の学習済みモデルは使用しない。

安全性が同時発生した把持報酬はA〜Cの報酬互換のため維持し、評価上の正常把持とは区別する。Dは距離項のみ変更し、他の安全判定と報酬は同じ。方策の再開ではOptimizerと乱数を復元するが物理環境はresetする。
""")
(reports/'gpu_training_report.md').write_text("""# GPU学習

未実行。CUDAがなければハードエラー。学習の各フラグと別の承認フラグは既定False。各65,536遷移、seed 42、Pruningなし、計262,144遷移。共通20 seedの決定論評価を0/16,384/32,768/49,152/65,536で実施し、最終は確率的評価も追加する。初期Actorハッシュを条件間で照合する。v21のCPU実測17.7遷移/秒では約4.1時間＋評価・保存という計画基準。実GPU性能、追加ログのオーバーヘッドは未測定。
""")
(reports/'final_evaluation_report.md').write_text("""# 評価

本学習の最終評価は未実行。短縮CPU更新のスナップショット評価は載せたが、短い期限の物理タスク性能と解釈しない。各イベントの発生数と独立エピソード数を別々に記録する。正常移動把持と衝突同時把持を分ける。未発生シーンの動画は出力しない。
""")
(reports/'limitations.md').write_text("""# 制約と未検証

GPU・実機・複数学習seedの性能、Advantage Mixingの安全向上、Dの停止回避、希少把持発生時のC/D比較、成功分岐の一般化は未検証。Rは距離構造と密/進捗の探索に絞った。方向・進入・安全・時間・把持重みの追加探索、1,000 Trial、全条件4096遷移CPU、ミニバッチ更新ごとのHead別clipped寄与は今回の結果に含めない。W2の保存データにない物理状態は補完していない。外部truncationの計算は数値テストで確認したが、現行45秒期限は既存の真の終端扱い。稀少Headの有用性を短縮試験から断定しない。
""")
(reports/'executive_summary.md').write_text("""# v22 CPU段階

v21 W2の把持報酬3件（1件は衝突同時）、搬送285遷移、15/10 cmの平均正規化Advantage +0.181/+0.485を原ログで再確認した。A〜Dの64並列PPOを保存・復元し、共通Actor初期化と報酬同値、学習更新を実証した。長時間GPU学習は未実行。

Dは線形距離密と符号付き進捗の混合を暫定候補とする。近接滞在に対する搬送の差は改善したが、W2の探索−停止差は保留軌跡で一貫して改善しなかった。C/Dは同じM0とrollout固定正規化を使用。既存の停止への収束を克服したか、Multi-head・Mixingの学習性能と安全性に効果があるかは本比較待ち。初回の4条件で切り分ける。
""")
data=aggregate(root)
# Machine-readable episode table complements complete per-episode JSON.
with (root/'evaluation_comparison.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['run','steps','mode','seed','success','moving_grasp','entry','ee_min',
                                      'mean_base_speed','stop_fraction','unsafe','reason'])
    writer.writeheader()
    for name,record in data.items():
        for step,modes in record['evaluations'].items():
            for mode,episodes in modes.items():
                for e in episodes:
                    writer.writerow({k:e.get(k) for k in writer.fieldnames[3:]}|dict(
                        run=name,steps=step,mode=mode,moving_grasp=e.get('valid_moving_grasp',e.get('grasp'))))
print(archive(root))
