"""Read immutable V12 experiment ZIPs, preserving the original rollout GAE."""
from collections import Counter
import gzip
import json
import math
from pathlib import Path
from statistics import mean
import zipfile

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

from .distance import DistanceMetric


def analyze(run_path, output, cfg, replay_files=()):
    run_path=Path(run_path)
    output=Path(output)
    RUN=run_path.name
    metrics={mode:DistanceMetric(cfg,mode) for mode in ('D0','D1','D2')}
    def recompute(relative,speed,held,components):
        """Control-step approximation with a common local best at the first row."""
        xy=torch.tensor(relative,dtype=torch.float64)
        pre=~np.asarray(held,dtype=bool)
        result={}
        for mode,metric in metrics.items():
            distance=metric(xy).numpy()
            previous=np.r_[distance[0],np.minimum.accumulate(distance)[:-1]]
            gain=np.maximum(previous-distance,0)
            positive=6*gain*pre
            deviation=-.5*np.maximum(distance-np.minimum(previous,distance)-.20,0)*cfg.dt*pre
            dynamic=2*np.minimum(abs(np.asarray(speed))/cfg.max_speed,1)*gain*pre
            original=np.asarray([sum(c.values()) for c in components])
            other=original-np.asarray([c['ee']+c['velocity'] for c in components])
            total=other+positive+deviation+dynamic
            result[mode]=dict(distance=distance.tolist(),positive=positive.tolist(),deviation=deviation.tolist(),
                              dynamic=dynamic.tolist(),total=total.tolist(),raw=float(total.sum()),
                              discounted=float(.995**np.arange(len(total))@total))
        return result


    with zipfile.ZipFile(run_path) as z:
        def load(name):
            return json.loads(z.read('training/'+name))
        def lines(name):
            payload=z.read('training/'+name)
            if name.endswith('.gz'):
                payload=gzip.decompress(payload)
            return list(map(json.loads,payload.splitlines()))
        checkpoints=[65536,98304,131072,163840,196608,229376,262144]
        evaluations={step:load(f'evaluation_{step}.json')['metrics'] for step in checkpoints}
        continuity={step:load(f'continuity_{step}.json') for step in checkpoints}
        updates=lines('ppo_updates.jsonl')
        endings=Counter()
        for row in lines('rollout_mixture.jsonl'):
            endings.update(row['mixture_accounting']['by_initial_state']['A']['termination_counts'])
        events=lines('approach_events.jsonl')
        totals=dict(zip(events[0]['labels'],map(sum,zip(*(r['rising_counts'] for r in events)))))
        windows=lines('event_windows.jsonl.gz')

    cases=[]
    window_types=Counter()
    for window in windows:
        rows=window['rows']
        center=[row for row in rows if row['step']==window['center']]
        assert len(center)==1
        center=center[0]
        assert all((row['lane'],row['episode'])==(center['lane'],center['episode']) for row in rows)
        for event in window['events']:
            window_types[event]+=1
        if 'ee_010' not in window['events']:
            continue
        closest=min(rows,key=lambda row:row['info']['ee_distance_m'])
        summary=[]
        for row in rows:
            info=row['info']
            xy=info['grasp_relative_xy']
            yaw=math.remainder(info['object_shape_yaw_rad']-info['ee_yaw_rad'],2*math.pi)
            summary.append(dict(step=row['step'],transition=row['transition'],ee=info['ee_distance_m'],xy=xy,
                yaw=yaw,speed=info['base_speed'],opening=info['opening_m'],entry=info['current_entry'],
                ir=info['ir_break_detected'],penetration=info['finger_penetration'],reason=info['reason'],
                projection=info['reference_diagnostics'].get('goal_projection_scale'),action=row['action'],
                raw_action=row['raw_action'],reward=row['reward'],components=info['reward_components'],
                gae=row.get('actual_gae'),held=info['sensor_grasp_ever']))
        case = dict(id=[center['lane'],center['episode'],center['step']],center_transition=center['transition'],
                    closest_step=closest['step'],rows=summary)
        case['recomputed']=recompute([r['xy'] for r in summary],[r['speed'] for r in summary],
                                     [r['held'] for r in summary],[r['components'] for r in summary])
        case['ir_overlap']=[candidate['center'] for candidate in windows if 'ir' in candidate['events'] and
                            (candidate['rows'][0]['lane'],candidate['rows'][0]['episode'])==(center['lane'],center['episode'])
                            and {r['transition'] for r in rows}&{r['transition'] for r in candidate['rows']}]
        cases.append(case)

    assert len(windows)==134 and len(cases)==11
    replayed=[]
    for filename in replay_files:
        with gzip.open(filename,'rt') as handle:
            for line in handle:
                row=json.loads(line)
                t=row['steps']
                rv=recompute([r['grasp_relative_xy'] for r in t],[r['base_speed'] for r in t],
                             [r['sensor_grasp_ever'] for r in t],[r['reward_components'] for r in t])
                replayed.append(dict(checkpoint=row['checkpoint_step'],seed=row['seed'],deterministic=row['deterministic'],
                                     reason=t[-1]['reason'],scores={m:{k:r[k] for k in ('raw','discounted')} for m,r in rv.items()},
                                     prefix_5s={m:float(np.dot(.995**np.arange(min(len(t),50)),r['total'][:50]))
                                                for m,r in rv.items()}))
    data=dict(source=RUN,evaluations=evaluations,continuity=continuity,updates=updates,termination_counts=endings,
              rising_counts=totals,window_counts=window_types,near_cases=cases,v12_replay_rescored=replayed)
    (output/'v12_extension_analysis.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))

    keys=('mean_drive_m_s_mean','stop_fraction_mean','body_collision_rate','minimum_ee_m_mean',
          'minimum_grasp_distance_m_mean','normal_pickup_rate','sensor_success_rate','discounted_return_mean')
    table=['| 遷移 | 速度 m/s | 停止割合 | 衝突率 | EE最小 m | 把持範囲最小 m | 把持率 | 搬送率 | 割引Return | Adam step |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for step,m in evaluations.items():
        table.append('| '+' | '.join([str(step),*(f'{m[k]:.6f}' for k in keys),str(continuity[step]['optimizer_step'])])+' |')
    assert all(continuity[step]['optimizer_preserved'] for step in checkpoints)
    ppo=('train/approx_kl','train/clip_fraction','train/entropy_loss','train/value_loss','train/explained_variance')
    updates_table=['| 遷移まで | KL | Clip fraction | Entropy loss | Value loss | Explained variance |',
                   '|---|---:|---:|---:|---:|---:|']
    for left,right in zip(checkpoints,checkpoints[1:]):
        points=[r['metrics'] for r in updates if left<r['training_timesteps']<=right]
        updates_table.append('| '+' | '.join([str(right),*(f'{mean(r[k] for r in points):.5g}' if points and k in points[0] else 'N/A' for k in ppo)])+' |')
    summary = f"""# V12-D追加学習の結果

    対象ZIPは `{RUN}`。通常Aの共通20 seedによる決定論的評価を示す。

    {chr(10).join(table)}

    最終評価は停止割合99.27%、平均速度0.000376 m/s。各時点で把持・搬送は0件。割引累積報酬が改善した区間があってもタスク成功の増加は確認できなかった。Adamは保存時点の状態から更新され、各継続性記録の同一性検査を通過。再開時の物理エピソードと乱数状態は初期化された。

    ## 確率的な学習

    - 接近イベントの立ち上がり（同一エピソード内の再発を含む） {dict(totals)}
    - 終了済みエピソードの理由 {dict(endings)}
    - 保存窓 {len(windows)}件、10 cm以内への立ち上がり {len(cases)}件

    ## PPO更新

    評価間の平均。更新単位の値は `v12_extension_analysis.json` に保持。

    {chr(10).join(updates_table)}

    ## v13の方針

    指間に近い位置と、開口部を通って合法に進入しやすい位置を区別する。D0を保存し、開口経由D1と形状干渉を考慮した距離場D2を比較する。距離メートル尺度の変化が報酬・停止行動に与える影響を、係数と探索方式を固定して確認する。
    """
    (output/'v12_extension_analysis.md').write_text(summary)
    table=['| 環境・話・発火step | 最近接step | EE m | x/y m | 相対Yaw ° | 台車 m/s | 開口 m | GAE | IR重複step | 貫通窓 | C2投影最小 |',
           '|---|---:|---:|---|---:|---:|---:|---:|---|---|---:|']
    for c in cases:
        r=next(r for r in c['rows'] if r['step']==c['closest_step'])
        gae=f"{r['gae']:.3f}" if r['gae'] is not None else 'N/A'
        c2=min((v['projection'] for v in c['rows'] if v['projection'] is not None),default=1.)
        table.append(f"| {c['id']} | {r['step']} | {r['ee']:.4f} | {r['xy'][0]:+.4f}, {r['xy'][1]:+.4f} | "
                     f"{math.degrees(r['yaw']):.2f} | {r['speed']:.3f} | {r['opening']:.3f} | {gae} | "
                     f"{c['ir_overlap']} | {any(v['penetration'] for v in c['rows'])} | {c2:.3f} |")
    episodes=len({tuple(c['id'][:2]) for c in cases})
    penetrated=sum(any(r['penetration'] for r in c['rows']) for c in cases)
    legal=sum(any(r['entry'] for r in c['rows']) for c in cases)
    paired_ir=sum(bool(c['ir_overlap']) for c in cases)
    near = f"""# 近接イベント分析

    11窓は独立した環境・エピソードの組としては{episodes}件。発火位置は `row.step == center` で照合し、最近接は窓内の実測値の最小点。隣接窓とIR窓の重複は環境ID、エピソードID、共有遷移番号で判定した。窓内の指貫通は{penetrated}/{len(cases)}、正常進入は{legal}/{len(cases)}、IRと重複する近接窓は{paired_ir}/{len(cases)}。

    {chr(10).join(table)}

    窓内の全行動・報酬項、対象物の相対姿勢、C2投影、指間進入と終端理由は `v12_extension_analysis.json`。Advantageは保存された実バッファ値を使用。符号は当時の価値推定と将来報酬にも依存するため、単独の報酬項の因果を示さない。

    D0/D1/D2の窓内再計算は共通の記録開始点からベスト距離を初期化し、制御step間の距離差を使用する近似。過去の全最小値と物理サブステップ間の姿勢は窓から復元できない。新しい報酬でGAEを再計算していない。完全な制御step軌跡があるv12再生{len(replayed)}件も同じ近似で集計した。
    """
    (output/'near_contact_analysis.md').write_text(near)

    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for ax,k in zip(axes.flat,('mean_drive_m_s_mean','stop_fraction_mean','body_collision_rate','minimum_ee_m_mean','discounted_return_mean','normal_pickup_rate')):
        ax.plot(checkpoints,[evaluations[t][k] for t in checkpoints],marker='o')
        ax.set(title=k,xlabel='Transitions')
    fig.savefig(output/'extension_trends.png',dpi=140)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(7,5),layout='constrained')
    tip=cfg.finger_length/2
    half=cfg.opening/2
    for y in (half,-half-cfg.finger_thickness):
        ax.add_patch(Rectangle((-tip,y),cfg.finger_length,cfg.finger_thickness,color='gray'))
    ax.add_patch(Rectangle((-tip-cfg.finger_thickness,-half),cfg.finger_thickness,2*half,color='gray'))
    for i,c in enumerate(cases,1):
        pose=np.asarray([r['xy'] for r in c['rows']])
        center=next(r['xy'] for r in c['rows'] if r['step']==c['closest_step'])
        line,=ax.plot(*pose.T,alpha=.45)
        ax.scatter(*center,color=line.get_color())
        ax.annotate(str(i),center)
    ax.set(xlabel='Gripper x (m), front +',ylabel='Gripper y (m)',aspect='equal')
    fig.savefig(output/'near_contact_xy.png',dpi=150)
    plt.close(fig)

    fig,axes=plt.subplots(len(cases),4,figsize=(13,22),layout='constrained')
    for i,(c,axs) in enumerate(zip(cases,axes),1):
        t=[r['step']-c['id'][2] for r in c['rows']]
        for mode,result in c['recomputed'].items():
            axs[0].plot(t,result['distance'],label=mode)
            axs[1].plot(t,result['total'],label=mode)
        axs[2].plot(t,[r['gae'] for r in c['rows']],label='Saved GAE',color='black')
        axs[2].plot(t,[r['reward'] for r in c['rows']],label='Observed reward',color='gray')
        axs[3].plot(t,[r['action'] for r in c['rows']])
        axs[0].set_ylabel(f'Window {i}')
        for ax in axs: ax.axvline(0,ls='--',color='gray',alpha=.4)
    for ax,title in zip(axes[0],('Distance m','Approx. reward','Recorded reward and GAE','Applied actions')):
        ax.set_title(title)
    for ax in axes[0,:3]:ax.legend()
    fig.savefig(output/'near_contact_rewards.png',dpi=130)
    plt.close(fig)
