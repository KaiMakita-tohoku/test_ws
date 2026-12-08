"""Write v15 comparison and grasp review using only saved observations."""
from collections import Counter
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

HERE=Path(__file__).resolve().parent
runs=json.loads((HERE/'v15_gpu_analysis.json').read_text())
keys=('minimum_ee_m_mean','minimum_grasp_distance_m_mean','region_reached_mean','ever_normal_entry_mean',
      'ir_detected_ever_mean','normal_pickup_rate','sensor_success_rate','mean_drive_m_s_mean',
      'stop_fraction_mean','body_collision_rate','finger_penetration_rate','projection_step_fraction_mean')
table=['| 条件 | 遷移 | EE最小 m | 把持範囲最小 m | 到達半径 | 進入 | IR | 把持 | 搬送 | 台車 m/s | 停止 | 衝突 | 貫通 | C2投影 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
train=[]
for mode,r in runs.items():
    for t,e in r['evaluation'].items():
        m=e['metrics']
        matching=[c for c in r['constraint'] if c['transitions']<=int(t)]
        if matching:
            c=matching[-1]
            train.append(f"- {mode} {t} 直前更新λ {c['multiplier_next']:.3f}、評価停止 {m['stop_fraction_mean']:.1%}、"
                         f"速度 {m['mean_drive_m_s_mean']:.3f} m/s、EE最小 {m['minimum_ee_m_mean']:.3f} m。")
        table.append('| '+' | '.join([mode,t,*(f'{m[k]:.4f}' for k in keys)])+' |')
        train.append(f"- {mode} 評価 {t} 終了理由 {m['termination_counts']}")
    mean=lambda key:np.mean([row['mean'][key] for row in r['action']])
    train.append(f"- {mode} 学習 {r['transitions']}遷移、完了 {sum(r['termination_counts'].values())}話 "
                 f"{r['termination_counts']}。実EE並進平均 {mean('ee_m_s'):.3f} m/s。"
                 + (f"DLS速度指令飽和 {mean('dls_speed_saturation'):.1%}、限界クリップ {mean('dls_limit_saturation'):.1%}。"
                    if mode!='V15-B' else 'DLSは未使用。'))
    if r['constraint']:
        c=r['constraint'][-1]
        p=sum(sum(row['cost_events'].values()) for row in r['constraint'])/sum(row['completed_count'] for row in r['constraint'])
        train.append(f"- {mode} 学習安全違反率 {p:.1%}。λは5から{c['multiplier_next']:.3f}。"
                     f"最終Reward/Cost/Combined Advantageの標準偏差 "
                     f"{[round(c[k]['std'],3) for k in ('reward_advantage','cost_advantage','combined_advantage')]}。")
    updates=r['ppo']
    ppo=('approx_kl','clip_fraction','value_loss','explained_variance')
    train.append(f"- {mode} PPO更新 {len(updates)}回。"
                 f"平均KL/clip/value loss/EV "
                 f"{[round(np.mean([x['metrics']['train/'+k] for x in updates]),4) for k in ppo]}。")
text='# v15 GPU評価\n\n通常Aの共通20 seed、決定論的評価。3条件の初期重みハッシュは一致。以下は率を0–1で表示。\n\n'
assert len({r['initial'] for r in runs.values()})==1
text+='\n'.join(table)+'\n\n## 学習と終了理由\n\n'+'\n'.join(train)
text+='\n\n各更新、Advantage分位点、λの時系列は v15_gpu_analysis.json。決定論的な衝突率だけで、学習中の安全性違反率は説明できない。\n'
for deterministic in (True,False):
    p=HERE/f'v15_b_replay_{deterministic}.json'
    if p.is_file():
        rows=[r['full'] for r in json.loads(p.read_text())['results']]
        endings=Counter(r['reason'] for r in rows)
        text+=f"\n- V15-Bの別CPU再生（{'決定論' if deterministic else '確率的gSDE'}） {len(rows)}試行、終端 {dict(endings)}。"
        for key,label in [('ee_min','EE最小 m'),('mean_base_speed','台車 m/s'),('stop_fraction','停止率'),
                          ('orbit_turns','物体回りの正味周回'),('departure_m','最近接後の離脱 m'),
                          ('base_path_m','台車移動距離 m'),('ee_motion_m','EE台車相対移動距離 m')]:
            text+=f"{label} 平均{np.mean([r[key] for r in rows]):.3f}。"
        text+=f"最近接時の物体正面率 {np.mean([r['front_at_minimum'] for r in rows]):.1%}、到達半径 {sum(r['reached'] for r in rows)}/{len(rows)}。"
if (HERE/'v15_b_replay_True.json').is_file():
    text+='\n\n周回は対象物に対する方位の正味変化の絶対値で、往復による正味ゼロの部分は含まない。再生は元の学習イベントとは区別する。\n'
(HERE/'v15_gpu_analysis.md').write_text(text+'\n')

events=[(mode,e) for mode,r in runs.items() for e in r['events']]
table=['| 条件と学習step | 実遷移 | 保存前後秒 | 発火時速度 m/s | 発火報酬 | Cost | Reward / Cost / Combined GAE | 保持観測秒 / 距離 m | 窓内終端 |',
       '|---|---:|---|---:|---:|---:|---|---|---|']
fig,axes=plt.subplots(4,3,figsize=(13,13),layout='constrained')
for (mode,e),axs in zip(events,axes):
    c=e['center'];info=c['info'];t=info['duration_s'];trace=e['rows'];elapsed=[r['info']['duration_s']-t for r in trace]
    fmt=lambda x:f'{x:.3f}' if x is not None else 'N/A'
    raw=e['grasp_log']
    gae=' / '.join(fmt(c.get(k)) for k in ('actual_gae','actual_cost_gae','actual_combined_gae'))
    table.append(f"| {mode} {raw['steps']} | {c['transition']} | {elapsed[0]:+.2f} / {elapsed[-1]:+.2f} | "
                 f"{info['base_speed']:.3f} | {c['reward']:.3f} | {info['safety_cost']:.0f} | {gae} | "
                 f"{fmt(e['held_observed_seconds'])} / {fmt(e['held_observed_distance_m'])} | {e['final_observed'] or 'N/A'} |")
    ax=axs[0]
    ax.add_patch(Rectangle((-.35,-.3),1,.6,facecolor='gray',alpha=.2))
    for name,label in [('exploration_state','Base'),('ee_xyz','EE'),('object_sensor_xy','Object')]:
        positions=np.asarray([r['info'][name][:2] for r in trace])
        ax.plot(*positions.T,label=label)
    ax.quiver(*info['ee_xyz'][:2],np.cos(info['ee_yaw_rad']),np.sin(info['ee_yaw_rad']),scale=7,color='black')
    ax.set(title=f'{mode} / {raw["steps"]}',aspect='equal')
    ax.legend()
    rel=np.asarray([r['info']['grasp_relative_xy'] for r in trace])
    axs[1].plot(*rel.T,marker='o',ms=2)
    axs[1].scatter(*info['grasp_relative_xy'],color='red',s=20)
    axs[1].set(xlabel='Gripper x (m)',ylabel='Gripper y (m)',aspect='equal')
    for key,label in [('reward','Reward'),('actual_gae','Reward GAE'),('actual_cost_gae','Cost GAE'),
                      ('actual_combined_gae','Combined GAE')]:
        if any(key in r for r in trace):
            axs[2].plot(elapsed,[r.get(key) for r in trace],label=label)
    axs[2].axvline(0,color='gray',ls='--')
    axs[2].legend(fontsize=7)
    axs[2].set(xlabel='Seconds from sensor grasp')
fig.savefig(HERE/'v15_grasp_trajectories.png',dpi=135)
plt.close(fig)
fig,axes=plt.subplots(4,2,figsize=(11,10),layout='constrained')
for (mode,e),axs in zip(events,axes):
    t=e['center']['info']['duration_s']
    trace=e['rows']
    elapsed=[r['info']['duration_s']-t for r in trace]
    axs[0].plot(elapsed,[r['raw_action'] for r in trace])
    axs[1].plot(elapsed,[r['info']['action_adapter']['requested'] for r in trace],ls='--')
    axs[1].plot(elapsed,[r['info']['action_adapter']['actual_ee'] for r in trace])
    axs[0].set(title=mode+' '+str(e['grasp_log']['steps'])+' / raw Actor')
    axs[1].set(title='Requested (dashed) and actual EE twist')
    for a in axs:a.axvline(0,color='gray',ls=':')
fig.savefig(HERE/'v15_grasp_actions.png',dpi=135)
plt.close(fig)
text="""# v15 把持4件の実イベント
学習ログのstepsは64レーン単位のグローバル計数。イベント窓のtransitionはレーン別の通番。両者を同一ラン、同一レーン、同じ64遷移の範囲で照合した。GAEは実バッファの保存値。V15-CにはCost CriticがないのでCost/CombinedはN/A。

"""+"\n".join(table)+"""

V15-Dの9,536は同stepで車体衝突。元のレシートはtruth/sensor両方が成立し把持報酬30を記録していたが、運搬につながる安全な把持として数えない。13,824も窓内に車体衝突がある。V15-Cの窓に終端は含まれず、表の秒数・距離は観測区間の下限。希望の2秒前〜5秒後を満たす原軌跡は保存されていない。

v15_gpu_analysis.jsonに各窓の台車姿勢、相対座標、EE/関節速度、正規化行動、DLS前後、C2認証内訳、IR・開口・貫通、報酬成分とGAEを保持。連続する保存行に限り、前stepの参照角＋1.8×DLS後のplannedから認証前の目標角を再構成した。直接ログのC2投影後目標とは別欄。物理的な前後軌跡は当時の保存行のみであり、再生で欠測を補っていない。
"""
(HERE/'v15_grasp_event_analysis.md').write_text(text)
fig,axes=plt.subplots(2,3,figsize=(12,6),layout='constrained')
for ax,key in zip(axes.flat,('body_collision_rate','stop_fraction_mean','mean_drive_m_s_mean',
                            'minimum_ee_m_mean','ever_normal_entry_mean','sensor_success_rate')):
    for mode,r in runs.items():
        ax.plot(list(map(int,r['evaluation'])),[e['metrics'][key] for e in r['evaluation'].values()],marker='o',label=mode)
    ax.set(title=key)
axes[0,0].legend(fontsize=8)
fig.savefig(HERE/'v15_gpu_comparison.png',dpi=140)
plt.close(fig)
