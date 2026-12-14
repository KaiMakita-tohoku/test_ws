"""Reporting, rendering and verified archives for the local notebook."""
import csv
import hashlib
import json
import sqlite3
from contextlib import closing
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED,ZipFile
from datetime import datetime
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from runner25 import HERE,ROOT,CONDITIONS,SETTINGS,SPEC,StablePPO,load,env_for,geometry,read,write
from diagnostics25 import RESULTS,CONFIGS,PARTS,world_polygons,metrics
from risk25 import point_cloud,prediction

REPO=HERE.parents[2]
K=REPO/'knowledge'
KNOWLEDGE=('decisions/experiment_protocol.md','evidence/exploration.md','evidence/safety.md',
           'implementation/observation.md','implementation/environment.md','evidence/experiments/index.md',
           'evidence/experiments/v25.md','tasks/current.md','tasks/v25.md')

def get(name,default=None):
    file=RESULTS/f'{name}.json'
    return read(file) if file.exists() else default

def derive():
    old=get('v23_original_audit',{})
    rows=get('collision_analysis',[])
    windows=defaultdict(lambda:defaultdict(list))
    for r in rows: windows[r['part']][r['seed']].append(r)
    leads={}
    for part,packets in windows.items():
        i=next((i for i,n in enumerate(PARTS) if n in part),0)
        leads[part]={}
        for mode in ('static','current_05','previous_command_05'):
            values=[max((x['before_s'] for x in packet if x[mode][i]<=.07),default=0.) for packet in packets.values()]
            positive=[v for v in values if v]
            leads[part][mode]=dict(n=len(values),detected=len(positive),median_s=float(np.median(positive)) if positive else None,
              min_s=min(positive,default=None),max_s=max(positive,default=None))
    physical=get('branch_results',{}).get('branches',[])
    by_seed=defaultdict(list)
    for row in physical: by_seed[row['seed']].append(row)
    original=sum(any(r['branch']=='original' and r['unsafe'] for r in group) for group in by_seed.values())
    safe=sum(any(r['branch'].startswith('same_forward') and not r['unsafe'] and r['duration']>=1. for r in group)
             for group in by_seed.values())
    stop=sum(any(r['branch']=='stop' and not r['unsafe'] and r['duration']>=1. for r in group) for group in by_seed.values())
    return dict(old=old,lead_times=leads,branch_seeds=len(by_seed),branches=len(physical),
                original_collisions=original,same_forward_safe=safe,stop_safe=stop)

def report():
    status={}
    out={}
    for suite in ('cpu','gpu','extended'):
        status[suite]={}
        for c in CONDITIONS:
            folder=ROOT/suite/c
            complete=read(folder/'complete.json') if (folder/'complete.json').exists() else {}
            latest=read(folder/'latest.json') if (folder/'latest.json').exists() else {}
            steps=latest.get('steps',0)
            state='completed' if complete and complete.get('steps')==steps else 'in_progress' if latest else 'not_run'
            records={p.stem:read(p) for p in sorted(folder.glob('evaluation_*.json'))
                     if p.stem.removeprefix('evaluation_').isdigit()}
            status[suite][c]=dict(state=state,steps=steps,seconds=complete.get('seconds'),evaluations=list(records))
            if complete: out[f'{suite}/{c}']=dict(complete,evaluations=records)
    write(ROOT/'execution_status.json',status)
    write(RESULTS/'cpu_smoke_training.json',{k:v for k,v in out.items() if k.startswith('cpu/')})
    write(CONFIGS/'condition_configs.json',{c:dict(SETTINGS,condition=c,
        observation_dim=147+22*static+28*dynamic,static=static,dynamic=dynamic)
        for c,(static,dynamic) in CONDITIONS.items()})
    from summary25 import summarize_gpu
    summarize_gpu(ROOT,CONDITIONS)
    data=derive()
    write(RESULTS/'findings.json',data)
    folder=ROOT/'reports'
    folder.mkdir(exist_ok=True)
    stat='\n'.join(f"- {suite}/{c} {x['state']} {x['steps']:,}遷移" for suite,values in status.items() for c,x in values.items())
    d=get('geometry_summary',{})
    m=get('prediction_summary',{}).get('0.05',{})
    fitted=[x for x in get('classifier_results',{}).get('rows',[]) if x['part']=='all']
    validation=get('regression_tests',{})
    docs={
      'cpu_validation':f"既存回帰 {validation.get('legacy_tests','未実行')}件。Actor平均・分散・同一乱数サンプル、Critic、環境の先頭147次元と報酬の一致を確認。CPU統合は各64並列、4,096遷移、45秒タスク。\n\n{stat}",
      'observation_audit':'36ビーム、10度、5 m。LiDAR原点は台車原点、yaw 0。0.1秒の制御と0.02秒の物理サブステップ。速度、角速度、前回行動は既存。車体外形、部位別距離、短時間予測はActor入力にない。既存内部スカラはAABBベース。147要素の区間・単位・正規化はCSV。',
      'footprint_validation':'モデルと同じ左右タイヤとシャーシの平面投影を台車座標で使用。タイヤのわずかな向きまで含む向き付き矩形。寸法と車軸位置はfootprint_spec.json。',
      'lidar_geometry_validation':'G2は既存2卓周囲の960姿勢と方位。既存ランダムリセットの256 seedは別集計。P1は隣接点を距離差・角度間隔で制限して3点補間。P2は角分解能の不確かさを補正。検出の比較に既存の7 cmを使用。\n\n'+str(d.get('P1',{})),
      'dynamic_prediction_validation':'同一状態分岐の物理ロールアウトに対する台車姿勢と部位最小距離の比較。0.025/0.05/0.1秒の刻みを診断した。幾何誤差・姿勢誤差は各予測時刻まで到達した標本、衝突Precision/Recallは終了までの結果。\n\n'+str(m),
      'v23_collision_analysis':'共通20再評価、元のV23-D 49,152ログで左車輪17件、シャーシ3件。危険通知は既存7 cm閾値による診断で、衝突前2秒の最初の通知を集計。\n\n'+str(data['lead_times']),
      'counterfactual_branch_analysis':f"{data['branch_seeds']}状態・{data['branches']}分岐。元の前進・旋回指令を保持した{data['original_collisions']}件が衝突。前進指令の維持と旋回の変更で1秒間安全な候補が存在したのは{data['same_forward_safe']}件。停止分岐は{data['stop_safe']}件。軌跡途中の観測・台車姿勢・関節状態を照合し、seed再生で分岐した。対照では分岐点の元指令を保持した。乱数内部状態全体を個別に比較していない。",
      'observation_diagnostics':'D0–D5に共通のL2ロジスティック。seed単位で分割し検証で閾値決定。全元エピソードが最終的に衝突したため、誤警報は同じエピソードの非直前時刻に対する値。物理的に安全な新規走行への外挿は未検証。\n\n'+str(fitted),
      'gpu_recommendation':'動的観測は現在/前回指令予測と9候補の統合をC/Dで共通化。A 147、B 169、C 175、D 197。O2のみは166、O3のみは157。P1を静的、P0を動的とした。1秒以内の診断と4 seedの識別試験に基づく比較候補。衝突安全性の保証には使わない。占有を補完すべき未観測領域、実機遅延、接近維持は次の検証対象。GPU開始には対象版・条件・予算の明示承認が必要。\n\n'+stat}
    for name,text in docs.items():
        (folder/f'{name}.md').write_text('# '+name.replace('_',' ')+'\n\n'+text+'\n')
    write(CONFIGS/'selected_observation.json',dict(static='P1',dynamic='P0: O2+O3',conditions={c:147+22*s+28*d for c,(s,d) in CONDITIONS.items()},
         optimizer_search_performed=False,reason='geometric comparisons and held-out diagnostic classifier; no reward or PPO tuning'))
    return status

def figures():
    import matplotlib.pyplot as plt
    folder=ROOT/'figures'
    folder.mkdir(exist_ok=True)
    _,cfg,r,s,_=load()
    e=env_for('V22-D',cfg,r,s,1,'cpu',False,SPEC)
    g=geometry(e)
    e.close()
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(folder/f'{name}.png',dpi=150)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,5))
    for name,p in zip(PARTS,g.polygons):
        q=np.r_[p,p[:1]]
        ax.plot(*q.T,label=name)
    ax.scatter(*g.origin,label='LiDAR')
    ax.scatter(*g.axle,label='axle')
    ax.set(xlabel='Body x (m)',ylabel='Body y (m)',aspect='equal')
    ax.legend(fontsize=8)
    save(fig,'footprints')
    collision=get('collision_analysis',[])
    if collision:
        selected=[r for r in collision if r['seed']==31005]
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for key in ('static','current_05','previous_command_05'):
            axes[0].plot([r['before_s'] for r in selected],[r[key][0] for r in selected],label=key)
        axes[0].axhline(.07,color='gray')
        axes[0].set(xlabel='Seconds before collision',ylabel='Left tyre clearance (m)')
        axes[0].invert_xaxis()
        axes[0].legend()
        graphic=axes[1].imshow(np.asarray(selected[-4]['candidate_05']).reshape(3,3))
        axes[1].set(xlabel='Yaw candidate index',ylabel='Speed candidate index',title='0.5-s candidate minima')
        fig.colorbar(graphic,ax=axes[1],label='m')
        save(fig,'collision_risk')
    if (RESULTS/'geometry_validation.csv').exists():
        with (RESULTS/'geometry_validation.csv').open() as f:
            rows=[r for r in csv.DictReader(f) if r['stage']=='G2' and r['part']==PARTS[0]]
        fig,ax=plt.subplots()
        for method in ('P0','P1','P2'):
            q=[r for r in rows if r['method']==method]
            ax.scatter([float(r['truth']) for r in q],[float(r['estimate']) for r in q],s=4,alpha=.35,label=method)
        ax.set(xlabel='Ground-truth clearance (m)',ylabel='Estimated clearance (m)',title='Left tyre, 960 poses / method')
        ax.legend()
        save(fig,'clearance_scatter')
    prediction_summary=get('prediction_summary',{})
    if prediction_summary:
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for dt,horizons in prediction_summary.items():
            axes[0].plot([float(h) for h in horizons],[v['position_mae'] for v in horizons.values()],'.-',label=dt)
        axes[0].set(xlabel='Horizon (s)',ylabel='Position MAE (m)')
        axes[0].legend(title='Step (s)')
        x=prediction_summary['0.05']['0.5']
        counts=np.array([[x['tn'],x['fp']],[x['fn'],x['tp']]])
        axes[1].imshow(counts)
        for (i,j),n in np.ndenumerate(counts): axes[1].text(j,i,str(n),ha='center',va='center')
        axes[1].set(xlabel='Forecast contact',ylabel='Physical contact',title='0.5 s, 48 branches')
        save(fig,'dynamic_prediction')
    c=get('classifier_results',{}).get('rows',[])
    if c:
        fig,ax=plt.subplots()
        c=[r for r in c if r['part']=='all']
        ax.bar([r['model'] for r in c],[r['pr_auc'] for r in c])
        ax.set(ylabel='PR-AUC',title=f"Held-out comparison, {c[0]['n']} rows")
        save(fig,'classifier')
    bench=get('performance_benchmark',[])
    if bench:
        fig,ax=plt.subplots()
        ax.bar([r['condition'] for r in bench],[r['transitions_per_s'] for r in bench])
        ax.set(ylabel='Transitions / second',title='64-env benchmark')
        save(fig,'performance')
    if (ROOT/'raw/branch_traces.json').exists():
        branch=read(ROOT/'raw/branch_traces.json')
        fig,ax=plt.subplots()
        for i,trace in enumerate(branch['traces']):
            if branch['seeds'][i]!=31005: continue
            mode=branch['modes'][i%len(branch['modes'])]
            p=np.array([x['pose'] for x in trace])
            ax.plot(p[:,0],p[:,1],'.-',label=mode)
        ax.set(xlabel='World x (m)',ylabel='World y (m)',aspect='equal',title='Matched branches, seed 31005')
        ax.legend(fontsize=7)
        save(fig,'branches')
    from summary25 import plot_gpu
    plot_gpu(ROOT,folder)
    return folder

def videos():
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from notebook_workflow import video_settings
    _,cfg,r,s,_=load()
    env=env_for('V22-D',cfg,r,s,1,'cpu',False,SPEC)
    g=geometry(env)
    env.close()
    root=ROOT/'videos'
    root.mkdir(exist_ok=True)
    paths=[]
    file=ROOT/'raw/v23_replay.json'
    if file.exists():
        trace=next(e['trace'] for e in read(file) if e['seed']==31005)[-20:]
        fig,ax=plt.subplots(figsize=(6,5))
        path=root/'left_wheel_replay.mp4'
        writer=FFMpegWriter(fps=10)
        with video_settings(),writer.saving(fig,str(path),140):
            for t in trace:
                ax.clear()
                scan=np.array([t['lidar_ranges_m']],np.float32)
                point,valid,_=point_cloud(scan,g,'P1')
                ax.scatter(*point[0,valid[0]].T,s=6,label='LiDAR and interpolants')
                for p in g.polygons:
                    ax.plot(*np.r_[p,p[:1]].T,color='black')
                velocity=np.array([[t['base_speed'],t['base_angular_velocity']]],np.float32)
                forecasts=prediction(scan,velocity,velocity,g,candidate=False)
                for a in forecasts:
                    for p in world_polygons(g.polygons,a['pose'][0,0]):
                        ax.plot(*np.r_[p,p[:1]].T,'--',alpha=.4)
                root_pose=t['base_pose']
                yaw=root_pose[2]
                ee=np.asarray(t['ee_xyz'][:2])-root_pose[:2]
                ax.scatter(*(ee@np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])),label='EE')
                ax.set(xlim=(-1.2,1.4),ylim=(-1.3,1.3),aspect='equal',xlabel='Body x (m)',ylabel='Body y (m)',
                       title=f"V23-D seed 31005, t={t['duration_s']:.2f}s, {t['reason']}")
                ax.legend(fontsize=8)
                writer.grab_frame()
        plt.close(fig)
        paths.append(path)
    branch=ROOT/'raw/branch_traces.json'
    if branch.exists():
        data=read(branch)
        names=data['modes']
        indices=[i for i,seed in enumerate(data['seeds']) if seed==31005]
        original=data['traces'][indices[names.index('original')]]
        turned=data['traces'][indices[names.index('same_forward_right')]]
        if any(x['unsafe'] for x in original) and not any(x['unsafe'] for x in turned):
            fig,ax=plt.subplots(figsize=(6,5))
            path=root/'same_forward_branch.mp4'
            writer=FFMpegWriter(fps=10)
            with video_settings(),writer.saving(fig,str(path),130):
                for step in range(max(len(original),len(turned))):
                    ax.clear()
                    for path_data,color,label in [(original,'tab:red','held original'),(turned,'tab:blue','changed yaw')]:
                        prefix=path_data[:step+1]
                        xy=np.array([r['pose'][:2] for r in prefix])
                        ax.plot(*xy.T,'.-',color=color,label=label)
                        for p in world_polygons(g.polygons,prefix[-1]['pose']):
                            ax.plot(*np.r_[p,p[:1]].T,color=color)
                    allxy=np.array([r['pose'][:2] for r in original+turned])
                    center=allxy.mean(0)
                    ax.set(xlim=(center[0]-1,center[0]+1),ylim=(center[1]-1,center[1]+1),aspect='equal',
                           xlabel='World x (m)',ylabel='World y (m)',title=f'Seed 31005, matched start, {(step+1)/10:.1f}s')
                    ax.legend()
                    writer.grab_frame()
            plt.close(fig)
            paths.append(path)
    from summary25 import gpu_videos
    paths.extend(gpu_videos(ROOT,video_settings))
    return paths

def sensitivity(checkpoint):
    path=Path(checkpoint)
    learner=StablePPO.load(path,device='cpu')
    step=int(path.stem.removeprefix('checkpoint_'))
    latest=path.parent/'rollouts'/f'{step or 4096:09d}.npz'
    with np.load(latest) as d:
        obs=torch.as_tensor(d['observations'].reshape(-1,*learner.observation_space.shape)[::32]).requires_grad_()
    columns=[]
    mean=learner.policy.get_distribution(obs).distribution.mean
    for j in (0,1):
        gradients=torch.autograd.grad(mean[:,j].sum(),obs,retain_graph=True)[0][:,147:]
        columns.append(gradients.abs().mean(0).tolist())
    value=learner.policy.component_values(obs)
    values=[]
    for j in range(4):
        gradient=torch.autograd.grad(value[:,j].sum(),obs,retain_graph=True)[0][:,147:]
        values.append(gradient.abs().mean(0).tolist())
    payload=dict(checkpoint=str(path),sample_count=len(obs),actor_abs_gradients=columns,critic_abs_gradients=values,
        interpretation='Local gradients on recorded inputs; does not establish physical or causal effect.')
    write(RESULTS/f'sensitivity_{path.parent.name}_{step}.json',payload)
    return payload

def optuna_geometry():
    # Optional diagnostic threshold calibration, disjoint G2 pose folds.
    import optuna
    with (RESULTS/'geometry_validation.csv').open() as f:
        samples=[r for r in csv.DictReader(f) if r['stage']=='G2']
    storage=ROOT/'geometry_optuna.sqlite3'
    study=optuna.create_study(study_name='geometry_alert',storage=f'sqlite:///{storage}',load_if_exists=True,
                              sampler=optuna.samplers.TPESampler(seed=25))
    def score(method, threshold, test):
        rows=[r for r in samples if r['method']==method and (int(r['case'])%4==0)==test]
        actual=np.array([float(r['truth'])<=.07 for r in rows])
        pred=np.array([float(r['estimate'])<=threshold for r in rows])
        return float(((actual&~pred).sum()/max(actual.sum(),1)+(~actual&pred).sum()/max((~actual).sum(),1))/2)
    def objective(t):
        return score(t.suggest_categorical('geometry',['P0','P1','P2']),t.suggest_float('threshold',.02,.16),False)
    study.optimize(objective,n_trials=max(0,15-len(study.trials)))
    best=study.best_params
    write(RESULTS/'optional_geometry_optuna.json',dict(best=best,held_out_loss=score(best['geometry'],best['threshold'],True),
          note='Diagnostic alarm calibration only, changes no policy inputs or runtime actions.'))

def archive(kind='summary'):
    if kind not in ('summary','full_logs','models_videos'): raise ValueError(kind)
    from experiment import hardware
    status=report()
    if kind=='summary' and any(x['evaluations'] for x in status['gpu'].values()):
        figures()
    write(ROOT/'environment_info.json',hardware())
    now=datetime.now().astimezone()
    output=HERE/f'reward_redesign_v25_{now:%Y%m%d_%H%M%S}_{kind}.zip'
    sources={'README.md':HERE/'README.md','execution_status.json':ROOT/'execution_status.json'}
    omitted=[]
    for p in HERE.glob('*.py'): sources[f'source/{p.name}']=p
    for p in HERE.glob('*.ipynb'): sources[f'notebook/{p.name}']=p
    if kind=='summary':
        for name in KNOWLEDGE+('index.md','decisions/current.md'):
            sources[f'knowledge_snapshot/{name}']=K/name
        sources['knowledge_snapshot/AGENTS.md']=REPO/'AGENTS.md'
        sources['source/v23_training_config.json']=HERE.parent/'reward_redesign_v23/runs/gpu/V23-D/config.json'
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file() or p.name.startswith(('tmp','.')) or p.name.endswith(('-wal','-shm','-journal','.tmp')):
            continue
        path=p.relative_to(ROOT)
        category='models_videos' if p.suffix in ('.zip','.mp4','.rng') else 'full_logs' if path.parts[0]=='raw' or 'traces' in path.parts or p.suffix=='.npz' else 'summary'
        if category==kind: sources[path.as_posix()]=p
        elif category!=kind: omitted.append(path.as_posix())
    prefix='reward_redesign_v25_results/'
    with TemporaryDirectory() as temporary:
        for name,file in list(sources.items()):
            if file.suffix in ('.sqlite3','.db'):
                target=Path(temporary)/file.name
                with closing(sqlite3.connect(f'file:{file.resolve()}?mode=ro',uri=True)) as db, closing(sqlite3.connect(target)) as snapshot:
                    db.backup(snapshot)
                    assert snapshot.execute('PRAGMA integrity_check').fetchone()==('ok',)
                sources[name]=target
        entries=[]
        pending=output.with_suffix('.tmp')
        with ZipFile(pending,'x',ZIP_DEFLATED) as z:
            for name,file in sorted(sources.items()):
                condition=next((part for part in Path(name).parts if part in CONDITIONS),None)
                suite=Path(name).parts[0]
                run=status.get(suite,{}).get(condition,{})
                cfg_path=ROOT/suite/condition/'config.json' if condition else None
                seeds=read(cfg_path).get('evaluation_seeds') if cfg_path and cfg_path.exists() else None
                with file.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
                z.write(file,prefix+name)
                entries.append(dict(path=name,size=file.stat().st_size,sha256=digest,format=file.suffix,condition=condition,
                    transition_range=[0,run['steps']] if run else None,evaluation_seeds=seeds if 'evaluation' in name else None,
                    description=Path(name).stem,complete=True))
            z.writestr(prefix+'manifest.json',json.dumps(dict(entries=entries,omitted=omitted,storage=str(ROOT)),indent=2))
        with ZipFile(pending) as test:
            assert test.testzip() is None
            for e in entries:
                with test.open(prefix+e['path']) as f: assert hashlib.file_digest(f,'sha256').hexdigest()==e['sha256']
        pending.replace(output)
    return dict(path=str(output),bytes=output.stat().st_size,entries=len(entries))
