"""Produce reproducible plots and append a self-contained history section."""
import base64
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
FIG=HERE/'figures'
FIG.mkdir(exist_ok=True)


def read(path):
    return json.loads(path.read_text())


def save(fig,name):
    fig.tight_layout()
    fig.savefig(FIG/f'{name}.png',dpi=130)
    plt.close(fig)


def historical():
    raw=read(HERE/'v16_gpu_analysis.json')
    previous=ROOT/'reward_redesign_v16'
    if not previous.exists():
        previous=ROOT/'archive/reward_redesign/v16/reward_redesign_v16'
    old=read(previous/'v15_gpu_analysis.json')
    keys=('minimum_ee_m_mean','minimum_grasp_distance_m_mean','mean_drive_m_s_mean',
          'stop_fraction_mean','body_collision_rate','finger_penetration_rate','region_reached_mean',
          'ever_normal_entry_mean','ir_detected_ever_mean','normal_pickup_rate','transport_arrival_rate',
          'projection_step_fraction_mean','termination_counts')
    rows=[]
    for name in ('V16-A','V16-B','V16-C','V16-D'):
        source={'V16-A':'V15-B','V16-C':'V15-D'}.get(name,name)
        for step in (32768,65536):
            if name in raw:
                record=next(r for r in raw[name]['learning_curve.json'] if r['training_timesteps']==step)
                data=record['independent_evaluation']['original_start']['metrics']
                training=record['training_mixture']['all']
                logs=raw[name]['constraint_updates.jsonl']
                actuator=raw[name]['workspace_updates.jsonl']
                velocity=raw[name]['velocity_updates.jsonl']
            else:
                data=old[source]['evaluation'][str(step)]['metrics']
                training={}
                logs=old[source]['constraint']
                actuator=old[source]['action']
                velocity=[]
            logs=[r for r in logs if r['transitions']<=step]
            completed=sum(r['completed_count'] for r in logs)
            end=Counter()
            for row in logs:
                end.update(row['cost_events'])
            last=logs[-1]
            ctrl=next((a['mean'] for a in actuator if a['steps']==step),{})
            velocity_row=next((a['projected_fallback_accepted_rates']
                               for a in velocity if a['steps']==step),[])
            meta=dict(completed=completed,training_success=training.get('normal_pickup_count'),
                training_unsafe=sum(end.values())/completed if completed else None,
                multiplier_next=last['multiplier_next'],cost_events=dict(end),
                training_reference_last_rollout=velocity_row,training_action_last_rollout=ctrl,
                advantages_last_rollout={kind:last[f'{kind}_advantage'] for kind in ('reward','cost','combined')})
            rows.append(dict(condition=name,source=source,steps=step,
                             **{k:data.get(k) for k in keys},**meta))
    (HERE/'v16_comparison.json').write_text(json.dumps(rows,indent=2))
    fig,ax=plt.subplots(1,3,figsize=(11,3))
    for label in ('V16-A','V16-B','V16-C','V16-D'):
        selected=[r for r in rows if r['condition']==label]
        for axis,key,title in zip(ax,('minimum_ee_m_mean','mean_drive_m_s_mean','body_collision_rate'),
                                  ('Min. EE distance (m)','Base speed (m/s)','Body collision rate')):
            axis.plot([r['steps'] for r in selected],[r[key] for r in selected],marker='o',label=label)
            axis.set_title(title)
    ax[-1].legend()
    save(fig,'v16_evaluation')
    return rows


def event_plot():
    data=read(HERE/'v16_grasp_event.json')
    rows=data['window']['rows']
    infos=[r['info'] for r in rows]
    xy=np.array([i['exploration_state'][:2] for i in infos])
    ee=np.array([i['ee_xyz'][:2] for i in infos])
    obj=np.array([i['object_sensor_xy'] for i in infos])
    times=[i['duration_s'] for i in infos]
    grasp=data['center']['info']['grasp_time_s']
    relative=np.array([i['grasp_relative_xy'] for i in infos])
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    ax=axes[0,0]
    for arr,label in ((xy,'Base'),(ee,'EE'),(obj,'Object')):
        ax.plot(*arr.T,marker='.',label=label)
    ax.scatter(*xy[-1],marker='x',label='Collision')
    ax.axis('equal');ax.legend();ax.set_title('Original training event')
    ax=axes[0,1];ax.plot(*relative.T,'.-');ax.axis('equal')
    ax.set(xlabel='Gripper x (m)',ylabel='Gripper y (m)')
    ax=axes[1,0]
    ax.plot(times,[i['base_speed'] for i in infos],label='Base speed (m/s)')
    ax.plot(times,[i['lidar_clearance_m'] for i in infos],label='LiDAR clearance (m)')
    ax.plot(times,[r['action'][1] for r in rows],label='Yaw action')
    ax=axes[1,1]
    for key,label in [('actual_gae','Reward GAE'),('actual_cost_gae','Cost GAE'),
                      ('actual_combined_gae','Combined'),('reward','Step reward')]:
        ax.plot(times,[r.get(key) for r in rows],label=label)
    for ax in axes[1]:
        ax.axvline(grasp,color='grey',linestyle='--')
        ax.set_xlabel('Episode time (s)');ax.legend(fontsize=8)
    save(fig,'v16_grasp_window')
    return data


def cpu():
    raw=[r for f in sorted(HERE.glob('explore_*.json')) for r in read(f)]
    (HERE/'exploration_validation.json').write_text(json.dumps(raw))
    by={}
    for mode in sorted({r['exploration'] for r in raw}):
        runs=[r for r in raw if r['exploration']==mode]
        summaries=[]
        for run in runs:
            summaries.extend(ep['full'] for ep in run['episodes'])
        by[mode]=dict(n=len(summaries),**{key:float(np.mean([r[key] for r in summaries]))
             for key in ('speed','ee_speed','ee_min','projection','fallback','grasp','entry','ee30','ee15','ee10','collision')})
    fig,axes=plt.subplots(1,3,figsize=(12,3))
    for ax,key,label in zip(axes,('ee_speed','projection','fallback'),
                            ('EE speed (m/s)','C2 projection','Fallback')):
        ax.bar(list(by),[r[key] for r in by.values()]);ax.set_title(label);ax.tick_params(axis='x',rotation=30)
    save(fig,'initial_exploration')
    fig,ax=plt.subplots()
    for run in raw:
        if run['trial']!=0:
            continue
        trace=np.array([r['ee_world'][:2] for r in run['trace']])
        ax.plot(*trace.T,label=run['exploration'])
    ax.axis('equal');ax.set_title('Representative EE trajectories')
    if raw: ax.legend()
    save(fig,'exploration_trajectories')
    utd=read(HERE/'utd_benchmark.json')
    fig,ax=plt.subplots()
    ax.plot(list(utd),[row['times']['update_s'] for row in utd.values()],'.-')
    ax.set(xlabel='UTD',ylabel='CPU update time (s)')
    save(fig,'utd')
    rare=read(HERE/'rare_event_benchmark.json')
    fig,axes=plt.subplots(1,2,figsize=(8,3))
    for label,rows in rare.items():
        axes[0].plot([r['transitions'] for r in rows],[r['success'] for r in rows],label=label)
        if 'success_samples' in rows[-1]:
            axes[1].plot([r['transitions'] for r in rows],[r['success_samples'] for r in rows],label=label)
    for ax,title in zip(axes,('Toy successes discovered','Toy success replay draws')):
        ax.set(xlabel='Transitions',title=title);ax.legend(fontsize=7)
    save(fig,'rare_events')
    return by,utd,rare


def history(rows,by,utd,rare):
    path=ROOT/'planar_grasp_research_history.ipynb'
    nb=read(path)
    nb['cells']=[cell for cell in nb['cells'] if cell.get('id') not in
                 ('v17-findings','v17-figures')]
    def fmt(v):
        return 'N/A' if v is None else f'{v:.3f}'
    table='| 条件 | 評価遷移 | EE最小距離 m | 把持範囲最小距離 m | 台車速度 m/s | 停止割合 | 車体衝突率 |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for row in rows:
        table+='| '+ ' | '.join((row['condition']+'（'+row['source']+'）',str(row['steps']),
            *(fmt(row[k]) for k in ('minimum_ee_m_mean','minimum_grasp_distance_m_mean','mean_drive_m_s_mean',
                                     'stop_fraction_mean','body_collision_rate'))))+' |\n'
    cpu_rows='| 探索 | 試行数 | EE速度 m/s | C2投影率 | フォールバック率 | 10 cm以内 | 移動把持 |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for name,row in by.items():
        cpu_rows+=f"| {name} | {row['n']} | {row['ee_speed']:.3f} | {row['projection']:.3f} | {row['fallback']:.3f} | {row['ee10']:.3f} | {row['grasp']:.3f} |\n"
    prose=f'''# v16 GPUとv17の経験再利用

通常Aの共通20 seedによる決定論的評価。A・Cはそれぞれv15のB・Dを再掲した。B・Dはv16 ZIPの \x60independent_evaluation.original_start\x60 から取得した。

{table}

V16-Dの学習中の移動把持はlane 41、episode 3、遷移24298。グローバルのバッチ記録は24320。4.20秒で把持し、4.74秒で左車輪が衝突した。把持遷移のReward Advantageは29.549、Cost Advantageは−0.0458、Combined Advantageは30.098。把持の次の4制御ステップで旋回指令は正、衝突直前に負へ変わった。更新前後の行動分布は当時のバッファと重みの対が揃わないためN/A。

v17ではV16-Dの制御・タスク報酬・90次元観測を継承する。Bは通常SACと安全性コストの固定係数20、Cは独立したコストQとλ、DはCにReward TD誤差によるPERを追加する。3条件ともActorは単一で、gSDEを用いるV17-AはV16-D相当。SACでは双子の報酬Qの最小値によるsoft Bellman targetを使う。コストQは2本の平均、割引率1、エントロピー項なし。λは4096遷移ごとの完了エピソードで更新する。

観測には距離記録と残り時間を含む。認証済みC2参照の残り区間とセンサの内部状態には観測から特定できない情報があり、部分観測性が残る。Replayは取得時のタスク報酬、コスト、終端観測を保存する。過去版のエピソードは診断に使用した。

{cpu_rows}

B・C・Dの短縮CPU試験で各24更新。C・Dでλ更新を確認した。λ=0のActor・Reward Critic更新はCPUで通常SACと完全一致した。一遷移の制約診断では決定論的評価で安全な成功を選択し、Cost Qの格子平均絶対誤差は0.073だった。希少報酬診断では終端成功が全方式で未観測であり、制約付きUniformからPERへ変えると中間報酬・危険経験の抽出がともに増えた。UTDは0.125〜1.0を短縮計測し、主比較は0.25のままとした。希少報酬環境の結果は探索による発見とバッファからの抽出を別に集計した。

GPUは未実行。Colabでは \x60RUN_GPU_COMPARISON\x60 と \x60APPROVE_GPU_COMPARISON\x60 を有効化する。B・C・Dを各65,536遷移で比較し、32,768・65,536で共通20 seedを評価する。実タスクで把持の再現と搬送が改善するかは未検証。

元データは reward_redesign_v16_20261207_195807_42cc35a0_results.zip、v15 GPU分析、および reward_redesign_v17 のCPU検証JSON。
'''
    replay='| チェックポイント | 評価 | EE最小距離 m | 平均周回 | 最近接後の離脱 m | C2投影率 | フォールバック率 | 車体衝突 |\n|---:|---|---:|---:|---:|---:|---:|---:|\n'
    for file in sorted(HERE.glob('replay_*single_ppo_*.json')):
        data=read(file); episodes=[e['full'] for e in data['results']]
        metrics=[np.mean([row[key] for row in episodes]) for key in
                 ('ee_min','orbit_turns','departure_m','projection_rate','fallback_rate')]
        replay+='| '+' | '.join((str(data['checkpoint_steps']),
            '決定論' if data['deterministic'] else '確率的',*(fmt(v) for v in metrics),
            f"{sum(row['reason']=='body_collision' for row in episodes)}/{len(episodes)}"))+' |\n'
    prose+='\n## V16-Dのチェックポイント再生\n\n'+replay+'\n学習中の記録とは別の共通20 seed再生。\n'
    nb['cells'].append(dict(cell_type='markdown',metadata={},id='v17-findings',source=prose.splitlines(True)))
    images=[(file.stem,base64.b64encode(file.read_bytes()).decode()) for file in sorted(FIG.glob('*.png'))]
    source='from IPython.display import Image, display\nimport base64\nfor title,data in '+repr(images)+':\n    print(title)\n    display(Image(data=base64.b64decode(data)))\n'
    nb['cells'].append(dict(cell_type='code',metadata={},id='v17-figures',execution_count=None,
        source=source.splitlines(True),outputs=[dict(output_type='display_data',metadata={},
            data={'image/png':encoded,'text/plain':[title]}) for title,encoded in images]))
    path.write_text(json.dumps(nb,ensure_ascii=False))


if __name__=='__main__':
    rows=historical()
    event_plot()
    history(rows,*cpu())
