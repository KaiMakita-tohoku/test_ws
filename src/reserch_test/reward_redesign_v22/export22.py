from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime
import hashlib,json,sqlite3,zipfile
from contextlib import closing
from provenance import HERE,OLD
import numpy as np


def aggregate(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=root/'figures'
    folder.mkdir(parents=True,exist_ok=True)
    out={}
    for log in sorted(root.rglob('rollouts.jsonl')):
        run=log.parent.relative_to(root).as_posix()
        rows=[json.loads(s) for s in log.read_text().splitlines()]
        evals={}
        for f in sorted(log.parent.glob('evaluation_*.json')):
            evals[f.stem.split('_')[-1]]=json.loads(f.read_text())
        out[run]=dict(rollouts=rows,evaluations=evals)
        steps=[r['steps'] for r in rows]
        fig,axes=plt.subplots(2,4,figsize=(15,7))
        for ax,(key,label) in zip(axes.flat,(('mean_forward','Actor forward mean'),('forward_std','Exploration std'),
                         ('stopped_fraction','Stop fraction'),('raw_forward','Raw forward action'),
                         ('forward_saturation','Forward saturation'))):
            ax.plot(steps,[r[key] for r in rows],'.-');ax.set(xlabel='Environment transitions',ylabel=label)
        for ax,key in zip(axes.flat[5:],('success','valid_moving_grasp','ee_min')):
            for mode in ('deterministic','stochastic'):
                points=sorted((int(step),group[mode]) for step,group in evals.items() if mode in group)
                if points:
                    ax.plot([p[0] for p in points],[np.mean([row.get(key,row.get('grasp',0)) for row in group])
                                                     for _,group in points],'.-',label=mode)
            ax.set(xlabel='Environment transitions',ylabel=key)
            if ax.lines:
                ax.legend()
        fig.suptitle(f'{run} | {len(rows)} rollouts')
        fig.tight_layout()
        fig.savefig(folder/(run.replace('/','_')+'.png'))
        plt.close(fig)
        gradients=[r['gradient'] for r in rows if r.get('gradient')]
        if gradients:
            fig,axes=plt.subplots(1,2,figsize=(10,4))
            g=gradients[-1]
            axes[0].bar(g['names'],g['norm'])
            axes[0].tick_params(axis='x',rotation=35)
            im=axes[1].imshow(g['cosine'],vmin=-1,vmax=1,cmap='coolwarm')
            axes[1].set(xticks=np.arange(len(g['names'])),yticks=np.arange(len(g['names'])),
                        xticklabels=g['names'],yticklabels=g['names'])
            axes[1].tick_params(axis='x',rotation=45)
            fig.colorbar(im,ax=axes[1])
            fig.tight_layout()
            fig.savefig(folder/(run.replace('/','_')+'_gradient.png'))
            plt.close(fig)
            fig,axes=plt.subplots(1,2,figsize=(10,4))
            for i,name in enumerate(('approach','grasp','transport','safety_time')):
                axes[0].plot(steps,[r.get('ppo',{}).get(name,np.nan) for r in rows],'.-',label=name)
                axes[1].plot(steps,[(r.get('ppo',{}).get('explained_variance',[None]*4)[i]) for r in rows],'.-',label=name)
            for ax,label in zip(axes,('Critic MSE','Explained variance')):
                ax.set(xlabel='Environment transitions',ylabel=label)
                ax.legend()
            fig.tight_layout()
            fig.savefig(folder/(run.replace('/','_')+'_critic.png'))
            plt.close(fig)
        raw=sorted((log.parent/'rollouts').glob('*.npz'))
        if raw:
            with np.load(raw[-1],allow_pickle=False) as a:
                fig,axes=plt.subplots(1,2,figsize=(9,3))
                adv=a['advantages']
                if adv.ndim==3:
                    for i in range(adv.shape[-1]):
                        axes[0].hist(adv[...,i].ravel(),bins=20,alpha=.4,label=str(i))
                    axes[0].legend()
                else:
                    axes[0].hist(adv.ravel(),bins=20)
                axes[1].hist(a['actor_advantage'].ravel(),bins=20)
                for ax,title in zip(axes,('Raw advantage','Actor advantage')):
                    ax.set(title=title,ylabel='Transitions')
                fig.tight_layout()
                fig.savefig(folder/(run.replace('/','_')+'_advantage.png'))
                plt.close(fig)
    events={}
    for run,group in out.items():
        summary={}
        for row in group['rollouts']:
            for label,info in row['events'].items():
                state=summary.setdefault(label,dict(count=0,episode_ids=set(),steps=[]))
                state['count']+=info['count']
                state['episode_ids'].update((lane,episode) for _,lane,episode in info['samples'])
                state['steps'].extend(step for step,_,_ in info['samples'])
        events[run]={label:dict(count=e['count'],episodes=len(e['episode_ids']),
                          first=min(e['steps']) if e['steps'] else None,last=max(e['steps']) if e['steps'] else None)
                     for label,e in summary.items()}
    (root/'event_summary.json').write_text(json.dumps(events,indent=2))
    db=root/'optuna/studies.sqlite3'
    if db.exists():
        import optuna
        for name in ('R','M'):
            try:
                study=optuna.load_study(study_name=name,storage=f'sqlite:///{db.resolve()}')
            except KeyError:
                continue
            completed=[t for t in study.trials if t.values]
            if not completed:
                continue
            fig,axes=plt.subplots(1,2,figsize=(10,4))
            axes[0].scatter([t.values[0] for t in completed],[t.values[1] for t in completed],s=8)
            axes[0].scatter([t.values[0] for t in study.best_trials],[t.values[1] for t in study.best_trials],s=20,color='red')
            axes[0].set(xlabel='Objective 1',ylabel='Objective 2',title=f'{name}: {len(completed)} trials')
            try:
                values=optuna.importance.get_param_importances(
                    study, evaluator=optuna.importance.PedAnovaImportanceEvaluator(),
                    target=lambda t:-t.values[1])
                axes[1].barh(list(values),list(values.values()))
            except (ValueError,RuntimeError):
                axes[1].text(.1,.5,'Importance unavailable')
            axes[1].set_xlabel('Importance (objective 2)')
            fig.tight_layout()
            fig.savefig(folder/f'optuna_{name}.png')
            plt.close(fig)
    (folder/'source.json').write_text(json.dumps(out,indent=2))
    return out


def archive(root,kind='summary'):
    if kind not in ('summary','full_logs','models_videos','results'):
        raise ValueError(kind)
    from experiment import hardware
    now=datetime.now().astimezone()
    dest=HERE/f'reward_redesign_v22_{now:%Y%m%d_%H%M%S}_{kind}.zip'
    prefix='reward_redesign_v22_results/'
    paths={}
    for p in HERE.glob('*.py'):
        paths[f'source/{p.name}']=p
    for name in ('common.py','runtime.py','reward.py','learning.py','notebook_workflow.py'):
        paths[f'source/v21/{name}']=OLD/name
    paths['source/v21/vendor/v20_runtime.json.gz']=OLD/'vendor/v20_runtime.json.gz'
    for name in ('baseline.json','stage2_initial.json','default.json'):
        paths[f'source/v21/configs/{name}']=OLD/'configs'/name
    for p in HERE.glob('*.ipynb'):
        paths[f'notebook/{p.name}']=p
    if (HERE/'README.md').exists():
        paths['README.md']=HERE/'README.md'
    for p in (HERE/'reports').glob('*'):
        if p.is_file():
            paths[f'reports/{p.name}']=p
    skipped=[]
    database=[]
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.suffix in ('.tmp','.log') or p.name.endswith(('-wal','-shm','-journal')):
            continue
        rel=p.relative_to(root)
        content=('models_videos' if p.suffix in ('.zip','.rng','.mp4') else
                 'full_logs' if p.suffix=='.npz' or 'evaluation_traces' in rel.parts or p.suffix=='.gz' else 'summary')
        if kind!='results' and content!=kind:
            skipped.append(str(rel))
            continue
        if p.suffix in ('.sqlite3','.db'):
            database.append((str(rel),p))
        else:
            paths[str(rel)]=p
    status={c:dict(gpu_status='not_run',runs={}) for c in ('V22-A','V22-B','V22-C','V22-D')}
    for p in root.rglob('complete.json'):
        if p.parent.name in status:
            rel=p.parent.relative_to(root)
            entry=status[p.parent.name]
            values=json.loads(p.read_text())
            entry['runs'][rel.as_posix()]=values
            if 'gpu' in rel.parts:
                entry['gpu_status']='completed'
            entry['steps']=max(entry.get('steps',0),values['steps'])
    from experiment import POINTS,SEEDS,W2
    with TemporaryDirectory(prefix='v22-export-') as tmp:
        for rel,db in database:
            target=Path(tmp)/Path(rel).name
            with closing(sqlite3.connect(f'file:{db.resolve()}?mode=ro',uri=True)) as origin, closing(sqlite3.connect(target)) as copy:
                origin.backup(copy)
            paths[rel]=target
        manifest=[]
        pending=dest.with_suffix('.tmp')
        with zipfile.ZipFile(pending,'x',zipfile.ZIP_DEFLATED,allowZip64=True) as z:
            for name,p in sorted(paths.items()):
                with p.open('rb') as f:
                    digest=hashlib.file_digest(f,'sha256').hexdigest()
                z.write(p,prefix+name)
                condition=next((part for part in Path(name).parts if part in status),None)
                manifest.append(dict(path=name,bytes=p.stat().st_size,sha256=digest,format=p.suffix,
                    condition=condition,description='experiment artifact',evaluation_seeds=SEEDS if 'evaluation' in name else None,
                    transition_range=[0,status[condition].get('steps')] if condition else None))
            extra={
                'execution_status.json':status,
                'experiment_config.json':dict(weights=W2,evaluation_points=POINTS,seeds=SEEDS),
                'environment_info.json':hardware(),
            }
            for name,data in extra.items():
                payload=json.dumps(data,indent=2).encode()
                z.writestr(prefix+name,payload)
                manifest.append(dict(path=name,bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest(),
                                     format='.json',condition=None,description='metadata'))
            z.writestr(prefix+'manifest.json',json.dumps(dict(kind=kind,created=now.isoformat(),entries=manifest,
                        omitted=skipped,omitted_location=str(root),complete_snapshot=True),indent=2))
        with zipfile.ZipFile(pending) as z:
            assert z.testzip() is None
        pending.replace(dest)
    return dict(path=str(dest),bytes=dest.stat().st_size,entries=len(manifest))
