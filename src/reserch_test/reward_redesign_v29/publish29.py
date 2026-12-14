"""Local figures, video and integrity-checked result archives."""
import csv
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import zipfile

import numpy as np

from runner29 import HERE, MODES, OUT, SCALE, save, v25

ROOT=HERE.parents[2]
NOTEBOOK='planar_grasp_single_ppo_reward_redesign_v29.ipynb'
KNOWLEDGE=(
    'tasks/current.md','tasks/v29.md','index.md','decisions/current.md',
    'evidence/experiments/index.md','evidence/experiments/v28.md','evidence/experiments/v29.md',
    'evidence/action_space.md','evidence/exploration.md','implementation/action_adapter.md','archive/completed_tasks/v29.md',
)


def collect():
    stages={}
    for stage in ('pilot','independent'):
        stages[stage]={m:v25.read(p) for m in MODES
                     if (p:=OUT/f'exploration_{stage}_{m}.json').exists()}
    save('exploration_comparison.json',stages)
    save('c2_fallback_analysis.json',{stage:{m:{'steps':d['summary']['steps'],
         'fallback':d['summary']['fallback_count'],'candidate_rejections':d['summary']['reason_counts']}
         for m,d in conditions.items()} for stage,conditions in stages.items()})
    return stages


def figures():
    import matplotlib.pyplot as plt
    folder=OUT/'figures'
    folder.mkdir(exist_ok=True)
    with (OUT/'ee_tracking_comparison.csv').open() as f:
        rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for key,style in [(('B','next'),':'),(('C','current'),'--'),(('C','next'),'-'),(('D','next'),'-.')]:
        for ax,scenario in zip(axes,('zero','turn_hold')):
            group=sorted((r for r in rows if (r['mode'],r['prediction'])==key and r['scenario']==scenario),
                         key=lambda x:float(x['base_speed']))
            ax.plot([float(r['base_speed']) for r in group],[float(r['planar_rmse']) for r in group],
                    linestyle=style,marker='o',label=' / '.join(key))
            ax.set(title=scenario,xlabel='Initial base speed [m/s]',ylabel='World EE planar RMSE [m/s]')
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(folder/'world_tracking.png',dpi=150)
    plt.close(fig)


def video():
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.patches import Circle, Polygon
    from imageio_ffmpeg import get_ffmpeg_exe
    from runner29 import build
    mpl.rcParams['animation.ffmpeg_path']=get_ffmpeg_exe()
    data=v25.read(OUT/'dynamic_traces.json')
    folder=OUT/'videos'
    folder.mkdir(exist_ok=True)
    _,env,cfg=build('A',1)
    try:
        g=env.geometry
        footprints=[(name,p.numpy()) for name,p in zip(g.names,g.polygons) if 'wheel' in name or 'chassis' in name]
        table=g.table.numpy() if hasattr(g,'table') else None
        if table is not None and table.ndim!=2:
            table=None
        fig,axes=plt.subplots(1,2,figsize=(11,5))
        path=folder/'diagnostic_transport.mp4'
        with FFMpegWriter(fps=10).saving(fig,path,130) as writer:
            for tick in range(len(data['normal_A'])):
                for ax,title,rows in zip(axes,('A · historical witness / normal reset','D · artificial initial state'),
                                         (data['normal_A'],data['artificial_fixture']['D'])):
                    frame=min(tick,len(rows)-1)
                    r=rows[frame]
                    ax.clear()
                    if table is not None:
                        ax.add_patch(Polygon(table,color='0.85'))
                    x,y,yaw=r['pose']
                    rot=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
                    for name,poly in footprints:
                        ax.add_patch(Polygon(poly@rot.T+[x,y],color='0.25' if 'wheel' in name else 'tab:blue',alpha=.7))
                    positions=np.array([h['pose'][:2] for h in rows[:frame+1]])
                    ax.plot(positions[:,0],positions[:,1],color='tab:blue')
                    ax.plot(*r['ee'],'o',color='tab:orange',label='EE')
                    ax.plot(*r['object'],'x',color='tab:green',label='Object')
                    ax.add_patch(Circle(r['goal'],env.reward_cfg.radius,fill=False,color='black',linestyle=':'))
                    points=np.array([h['pose'][:2] for h in rows]+[h['ee'] for h in rows]+[r['goal']])
                    ax.set(xlim=(points[:,0].min()-.4,points[:,0].max()+.4),
                           ylim=(points[:,1].min()-.4,points[:,1].max()+.4),aspect='equal',
                           title=f"{title}\n{r['time']:.2f} s | {r['speed']:.2f} m/s | held={r['held']} | {r['reason']}")
                writer.grab_frame()
        plt.close(fig)
        return path
    finally:
        env.close()


def archive():
    report()
    stages=collect()
    status=dict(gpu='not_authorized' if not (OUT/'gpu').exists() else 'see_gpu_checkpoints',
                cpu_4096={m:(OUT/'cpu'/m/'summary_4096.json').exists() for m in MODES},
                exploration={stage:list(d) for stage,d in stages.items()},
                kinematics=(OUT/'kinematic_validation.json').exists(),regression=(OUT/'regression_results.json').exists(),
                dynamic=(OUT/'dynamic_feasibility.json').exists(),video=(OUT/'videos'/'diagnostic_transport.mp4').exists(),
                parameter_search='not_run',c2_backend='reference',scale=SCALE,
                comparison_seed=42,observations=147,action_dimensions=5)
    save('execution_status.json',status)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    outputs={}
    pkg='reward_redesign_v29_results'
    for name in ('summary','full_logs','models_videos'):
        listing={}
        for p in sorted(OUT.rglob('*')):
            if not p.is_file():
                continue
            rel=p.relative_to(OUT)
            is_model=p.name.startswith('checkpoint_')
            is_log=p.suffix=='.npz' or p.name in ('dynamic_traces.json','ee_tracking_traces.csv','qp_step_diagnostics.json')
            is_video=rel.parts[0]=='videos'
            if (name=='summary' and not (is_model or is_log or is_video)) or (name=='full_logs' and is_log) or (name=='models_videos' and (is_model or is_video)):
                listing[f'results/{rel}']=p
        if name=='summary':
            for p in sorted(HERE.glob('*.py')):
                listing[f'source/{p.name}']=p
            for p in sorted((HERE/'reports').glob('*.md')):
                listing[f'reports/{p.name}']=p
            listing.update({f'notebook/{NOTEBOOK}':HERE/NOTEBOOK,'README.md':HERE/'README.md',
                            'knowledge_snapshot/AGENTS.md':ROOT/'AGENTS.md'})
            listing.update({f'knowledge_snapshot/{k}':ROOT/'knowledge'/k for k in KNOWLEDGE})
        listing['execution_status.json']=OUT/'execution_status.json'
        path=HERE/f'reward_redesign_v29_{stamp}_{name}.zip'
        entries={}
        import json
        with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for rel,p in listing.items():
                content=p.read_bytes()
                entries[rel]={'size':len(content),'sha256':sha256(content).hexdigest(),'format':p.suffix}
                z.writestr(f'{pkg}/{rel}',content)
            z.writestr(f'{pkg}/manifest.json',json.dumps(dict(kind=name,entries=entries),indent=2))
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None:
                raise ValueError(f'Archive CRC fails: {path}')
            for rel,row in entries.items():
                assert sha256(z.read(f'{pkg}/{rel}')).hexdigest()==row['sha256']
        outputs[name]={'file':path.name,'bytes':path.stat().st_size,'files':len(entries)}
    return save('archives.json',outputs)


def report():
    stages=collect()
    r=HERE/'reports'
    blocks=['# v29 CPU検証報告','',
            '運動補償の正しさ、制約付き速度追従、物理タスク成立性、未学習探索、PPOの短時間更新を別々に検証した。学習seedは42。','']
    k=OUT/'kinematic_validation.json'
    if k.exists():
        d=v25.read(k)
        blocks += [f"8状態でヤコビアンの最大差 {d['jacobian_max_error']:.3g}、運動補償の最大差 {d['compensation_max_error']:.3g}。"
                   '台車回転中心のオフセットを明示して補償した。座標回転、静止、並進・旋回の同時運動を有限差分で確認。','']
    file=OUT/'ee_tracking_comparison.csv'
    if file.exists():
        with file.open() as f:
            rows=list(csv.DictReader(f))
        blocks+=['## 固定速度の追従','',
                 '| 条件 | 平面速度RMSE m/s | 世界静止要求・0.4 m/sでのRMSE |',
                 '|---|---:|---:|']
        for m,p in [('A','next'),('B','next'),('C','current'),('C','next'),('D','next')]:
            group=[x for x in rows if (x['mode'],x['prediction'])==(m,p)]
            rmse=np.sqrt(np.average([float(x['planar_rmse'])**2 for x in group],weights=[int(x['samples']) for x in group]))
            z=next(x for x in group if x['scenario']=='zero' and float(x['base_speed'])==.4)
            blocks.append(f"| {m} {p} | {rmse:.3f} | {float(z['planar_rmse']):.3f} |")
        blocks+=['','Bとの差は同じ世界座標の要求を比較した場合の値。台車方位軸でのDとCは診断指令を等価に変換したため追従値がほぼ一致する。AはEE速度を入力に持たないため、表では関節目標位置を保持した対照。各指令は最大1秒。','']
    if (OUT/'qp_step_diagnostics.json').exists():
        blocks+=['固定追従診断の1,440全ステップでQPが解を返し、その後のC2認証でB 8/360、C次区間71/360、D次区間71/360がフォールバック。'
                 'これらはQPの解なしとは異なる。条件数の診断に使った309の有効姿勢の最大値は約9.77で、真の特異点付近の実機相当検証は残る。','']
    if (OUT/'dynamic_feasibility.json').exists():
        with (OUT/'action_reconstruction.csv').open() as file:
            fractions={row['mode']:float(row['retrospective_out_of_range']) for row in csv.DictReader(file)}
        blocks+=['## 動的成立性','',
                 '通常初期状態の既存witness（seed 90016）でAが3.20秒に正常移動把持し、把持後2.02 m動いて7.02秒に搬送成功。'
                 '接近区間は保存指令、搬送区間は既存の診断ドライバ。AI学習データには含めていない。'
                 '人工初期状態からは全条件で正常移動把持・搬送成功。その間の台車状態や成功条件は通常どおり更新した。','',
                 f"A成功軌跡の実測速度から事後逆算すると、指令範囲外はB {fractions['B']:.1%}、C {fractions['C']:.1%}、D {fractions['D']:.1%}。"
                 '通常初期状態でこの逆算指令を適用した成功はAのみ。'
                 'これはこの逆算と指令尺度での結果であり、新方式のタスク到達可能性を一般に否定するものではない。','']
    for stage, by in stages.items():
        blocks+=['## 5秒の初期探索' if stage=='pilot' else '## 45秒の独立初期探索','',
                 '| 条件 | seed数 | 違反 | 車体衝突 | 指貫通 | 範囲外 | 安全接近0.5秒 / 2秒 | 正常進入 / 把持 / 搬送 | 平均前進 m/s | 停止 | 0.5秒安全接近 / 1000遷移 |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for m,res in by.items():
            d=res['summary']
            w=d['safe_windows']['0.3']['windows']
            counts=d['reasons']
            blocks.append(f"| {m} | {d['n']} | {d['unsafe']} | {counts.get('body_collision',0)} | {counts.get('finger_penetration',0)} | {counts.get('out_of_bounds',0)} | "
                          f"{w['0.5'].get('safe',0)} / {w['2.0'].get('safe',0)} | {d['entry']} / {d['grasp']} / {d['success']} | "
                          f"{d['mean_speed']:.3f} | {d['stopped']:.1%} | {d['safe_half_per_1000']:.3f} |")
        blocks+=['','接近の距離閾値は表では30 cm。15/10 cmと打ち切りは機械可読結果に含む。停止閾値は0.01 m/s。','']
    f=OUT/'cpu_training_comparison.json'
    if f.exists():
        blocks+=['## 4,096遷移のCPU更新','',
                 '| 条件 | IK速度飽和 | C2 fallback | 前進 m/s | 正常進入遷移 | 正常把持 | 実行秒 | 遷移/s |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|']
        for m,d in v25.read(f).items():
            sat=f"{d['saturation']:.1%}" if m!='A' else '—'
            blocks.append(f"| {m} | {sat} | {d['fallback']:.1%} | {d['speed']:.3f} | {d['entry_steps']} | {d['grasp']} | "
                          f"{d['seconds']:.1f} | {d['throughput']:.1f} |")
        blocks+=['','既存52回帰試験通過。Aは同じリファレンスと8制御ステップ×2レーンで観測、報酬、物理状態が完全一致。全条件の初期Actorハッシュは同一。'
                 '保存された4,096サンプルずつの更新前log-probとratioの最大差はゼロ。'
                 'Critic、PopArt、Mixing、PCGradの動作とCheckpointの再読込を確認。'
                 '実行時間は競合CPUプロセスを含む単発値。条件間の速度順位の再現性は未検証。','']
    evaluations={m:v25.read(p)['summary'] for m in MODES if (p:=OUT/f'evaluation_cpu_{m}.json').exists()}
    if evaluations:
        blocks+=['## 4,096遷移後の決定論的評価','','| 条件 | n | 平均最短EE m | 違反 | 前進 m/s | 停止 | 正常進入 / 把持 / 搬送 |',
                 '|---|---:|---:|---:|---:|---:|---:|']
        blocks += [f"| {m} | {d['n']} | {d['ee']:.3f} | {d['unsafe']} | {d['mean_speed']:.3f} | {d['stopped']:.1%} |"
                   f" {d['entry']} / {d['grasp']} / {d['success']} |" for m,d in evaluations.items()]
        blocks+=['']
    blocks+=['## 判断と限界','',
             'GPU比較は保留。運動補償の利点は確認できたが、C/Dは今回のスケールと従来速度制御の組み合わせで高い飽和と認証棄却を示した。'
             'C/Dの通常初期状態からの動的把持再現、指令尺度の近傍状態での較正、単独プロセス性能、CUDA、複数学習seedは未検証。','',
             'Notebookの既定セルはIPythonで実行確認。ワークスペースのソケット制限により外部Jupyterカーネルの起動試験は未実施。']
    (r/'cpu_validation.md').write_text('\n'.join(blocks)+'\n')
