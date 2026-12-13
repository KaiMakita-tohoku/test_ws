"""Regenerate summaries and publish manifest-verified result archives."""
import csv
import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile
import numpy as np
from diagnostics24 import ROOT, summarize
from runner24 import HERE,V23,CONDITIONS,SETTINGS,options,read,write,load

REPO=HERE.parents[2]
K=REPO/'knowledge'
CHANGED=('evidence/exploration.md','evidence/action_space.md','implementation/ppo.md',
         'tasks/v24.md','archive/completed_tasks/v24.md')

def exploration_data():
    staged={}
    raw=ROOT/'exploration.json'
    if raw.exists():
        staged=read(raw)
    common=ROOT/'physical5'
    for p in sorted(common.glob('*.json')):
        staged.setdefault('5.0',{})[p.stem]=read(p)
    for file,mode in (('a','4-clip'),('d','16-tanh'),('e1','8-clip'),('trial22','Optuna 22')):
        p=ROOT/f'physical_{file}.json'
        if p.exists():
            staged.setdefault('45.0',{})[mode]=read(p)
    return staged

def report():
    status={}
    rows=[]
    for suite in ('cpu','gpu','extended'):
        status[suite]={}
        for c in CONDITIONS:
            folder=ROOT/suite/c
            last=read(folder/'latest.json') if (folder/'latest.json').exists() else {}
            done=read(folder/'complete.json') if (folder/'complete.json').exists() else {}
            metrics={}
            for p in sorted(folder.glob('evaluation_*.json')):
                data=read(p)
                metrics[p.stem]={mode:summarize(episodes) for mode,episodes in data.items()}
                for mode,episodes in data.items():
                    rows.extend(dict(ep,condition=c,suite=suite,mode=mode,transitions=int(p.stem.split('_')[-1])) for ep in episodes)
            state='completed' if done and done['steps']==last.get('steps') else 'in_progress' if last else 'not_run'
            status[suite][c]=dict(state=state,steps=last.get('steps',0),seconds=done.get('seconds'),evaluations=metrics)
    write(ROOT/'execution_status.json',status)
    write(ROOT/'experiment_config.json',dict(baseline=SETTINGS,comparison=options()))
    write(ROOT/'evaluation/summary.json',rows)
    if rows:
        with (ROOT/'evaluation'/'comparison.csv').open('w',newline='') as stream:
            fields=('suite','condition','mode','transitions','seed','ee_min','unsafe','stop_fraction','valid_moving_grasp','success')
            csv_writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
            csv_writer.writeheader()
            csv_writer.writerows(rows)
    output=ROOT/'reports'
    output.mkdir(exist_ok=True)
    lines=['# 実行状況','']
    for suite,conds in status.items():
        lines.extend([f'## {suite}','',*[f"- {c} {d['state']} / {d['steps']:,}遷移 / {d['seconds']}秒 / 評価点 {len(d['evaluations'])}"
                         for c,d in conds.items()],''])
    (output/'executive_summary.md').write_text('\n'.join(lines))
    assert all(f"{c} {d['state']} / {d['steps']:,}遷移" in (output/'executive_summary.md').read_text() for c,d in status['gpu'].items())
    state=exploration_data()
    if state:
        data={h:{tag:summarize(r) for tag,r in group.items()} for h,group in state.items()}
        write(ROOT/'exploration_summary.json',data)
        text=['# CPU探索比較','','5秒と45秒は別seed。安全0.5秒および2秒の継続は打ち切りを成功に含めない。','',
              '| 秒 | 条件 | n | EE最短平均 m | 安全違反 | 違反前30 cm | 安全0.5 s | 安全2 s | 正常把持 |',
              '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
        for h,g in data.items():
            for c,row in g.items():
                text.append(f"| {h} | {c} | {row['n']} | {row['mean_ee']:.4f} | {row['unsafe']} | {row['reach']} | {row['safe_05']} | {row['safe_2']} | {row['grasp']} |")
        (output/'exploration.md').write_text('\n'.join(text)+'\n')
    return status

def plots():
    import matplotlib.pyplot as plt
    data=ROOT/'fixed_distribution.npz'
    folder=ROOT/'figures'
    folder.mkdir(exist_ok=True)
    if data.exists():
        with np.load(data) as f:
            fig,ax=plt.subplots(figsize=(8,4))
            for k in ('latent','clip','tanh','matched'):
                ax.hist(f[k][:,0],bins=np.linspace(-2,2,65),density=True,histtype='step',label=k)
            ax.set(xlabel='Forward action',ylabel='Density',title=f'Fixed observations, {len(f["clip"])} paired samples')
            ax.legend()
            fig.tight_layout()
            fig.savefig(folder/'forward_distribution.png')
            plt.close(fig)
    results=exploration_data()
    if results:
        fig,axes=plt.subplots(1,2,figsize=(12,5))
        for ax,(h,g) in zip(axes,results.items()):
            for k,rows in g.items():
                s=summarize(rows)
                xy=s['mean_ee'],s['unsafe']/s['n']
                ax.scatter(*xy)
                ax.annotate(k,xy,fontsize=7)
            ax.set(xlabel='Mean minimum EE distance (m)',ylabel='Unsafe episode fraction',title=f'{h} seconds, {len(rows)} seeds per condition')
        fig.tight_layout()
        fig.savefig(folder/'exploration_pareto.png')
        plt.close(fig)
        write(folder/'exploration_source.json',{h:{k:summarize(r) for k,r in g.items()} for h,g in results.items()})
    for horizon,groups in results.items():
        labels=list(groups)
        if not labels:
            continue
        fig,axes=plt.subplots(2,2,figsize=(12,7))
        for idx,key in enumerate(('zero_command','fallback','max_arm_projection')):
            ax=axes.flat[idx]
            ax.bar(labels,[np.mean([r[key] for r in groups[x]]) for x in labels])
            ax.set(ylabel='Mean fraction',title=key)
            ax.tick_params(axis='x',rotation=25)
        ax=axes[1,1]
        for label,rows in groups.items():
            windows=[r['safe_windows']['0.3'] for r in rows]
            lag=[.5,1.,2.]
            points=[sum(r.get('windows',{}).get(str(w))=='safe' for r in windows) for w in lag]
            ax.plot(lag,points,marker='.',label=label)
        ax.set(xlabel='Safe after reaching 30 cm (s)',ylabel='Confirmed count')
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(folder/f'control_safety_{horizon}.png')
        plt.close(fig)
    trial=ROOT/'optuna'/'trials.json'
    if trial.exists():
        data=read(trial)
        completed=[t for t in data['trials'] if t['values']]
        fig,ax=plt.subplots(figsize=(7,4))
        p=ax.scatter([t['values'][1] for t in completed],[t['values'][2] for t in completed],
                     c=[t['values'][0] for t in completed])
        ax.set(xlabel='Mean minimum EE distance (m)',ylabel='Unsafe episode fraction',
               title=f"Study E, {len(completed)} completed trials, 4 seeds per trial")
        fig.colorbar(p,label='0.5-s safe approach fraction')
        fig.tight_layout()
        fig.savefig(folder/'optuna.png')
        plt.close(fig)
    rollouts={}
    for suite in ('cpu','gpu','extended'):
        for c in CONDITIONS:
            p=ROOT/suite/c/'rollouts.jsonl'
            if p.exists():
                rollouts[f'{suite}/{c}']=[json.loads(line) for line in p.read_text().splitlines()]
    if rollouts:
        write(folder/'rollout_source.json',rollouts)
        fig,axes=plt.subplots(2,2,figsize=(10,6))
        for label,r in rollouts.items():
            for ax,metric in zip(axes.flat,('stop_command','true_stationarity','latent_entropy','c2_projection')):
                ax.plot([v['steps'] for v in r],[v['ppo']['exploration'][metric] for v in r],'.-',label=label)
                ax.set(xlabel='Transitions',title=metric)
        axes[0,0].legend()
        fig.tight_layout()
        fig.savefig(folder/'training_exploration.png')
        plt.close(fig)
    return folder

def video(rows,folder):
    from notebook_workflow import video_settings
    _,cfg,*_=load()
    from single_pickplace.diagnostics_v20 import video as render
    candidates={
      'safe_approach':lambda e:e['safe_windows']['0.3'].get('windows',{}).get('0.5')=='safe',
      'stopped':lambda e:e['stop_fraction']>=.5,
      'entry':lambda e:e['entry'],'grasp':lambda e:e['valid_moving_grasp'],'success':lambda e:e['success'],
    }
    traces={}
    statuses={}
    for name,filter_row in candidates.items():
        ok=[r for r in rows if filter_row(r) and 'trace' in r]
        if ok:
            best=min(ok,key=lambda r:r['ee_min'])
            traces[name]=best['trace']
        statuses[name]=dict(status='selected' if ok else 'not_observed')
    write(folder/'manifest.json',statuses)
    if traces:
        with video_settings(): render({'traces':traces},cfg,folder,label='v24 exploration')
    return sorted(folder.glob('*.mp4'))

def archive(kind='summary'):
    if kind not in ('summary','full_logs','models_videos'):
        raise ValueError(kind)
    from experiment import hardware
    import sys
    sys.path.insert(0,str(K/'tools'))
    from context_report import report as context
    status=report()
    plots()
    write(ROOT/'environment_info.json',hardware())
    output=HERE/f'reward_redesign_v24_{datetime.now():%Y%m%d_%H%M%S}_{kind}.zip'
    sources={f'source/{p.name}':p for p in HERE.glob('*.py')}
    sources.update({f'notebook/{p.name}':p for p in HERE.glob('*.ipynb')})
    sources['README.md']=HERE/'README.md'
    sources['source/v23/config.json']=V23/'runs/gpu/V23-D/config.json'
    for sub,name in [('v23','algorithm23.py'),('v23','runner23.py'),('v22','core.py'),('v22','experiment.py'),
                     ('v22','rewards22.py'),('v21','runtime.py'),('v21','reward.py')]:
        sources[f'source/{sub}/{name}']=HERE.parent/f'reward_redesign_{sub}'/name
    for key in ('execution_status.json','experiment_config.json','environment_info.json'):
        sources[key]=ROOT/key
    omitted=[]
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file() or p.name.endswith(('-wal','-shm','-journal','.tmp')):
            continue
        rel=p.relative_to(ROOT).as_posix()
        scope='models_videos' if p.suffix in ('.zip','.rng','.mp4') else 'full_logs' if p.suffix=='.npz' or 'trace' in rel else 'summary'
        if scope==kind:
            sources[rel]=p
        else:
            omitted.append(rel)
    if kind=='summary':
        sources['knowledge_snapshot/AGENTS.md']=REPO/'AGENTS.md'
        for f in ('index.md','decisions/current.md','tasks/current.md','tasks/v24.md'):
            sources[f'knowledge_snapshot/{f}']=K/f
        for f in CHANGED:
            if (K/f).exists(): sources[f'knowledge_snapshot/changed_files/{f}']=K/f
    with TemporaryDirectory() as t:
        temp=Path(t)
        if kind=='summary':
            cp=temp/'context.json'
            cp.write_text(json.dumps(context(K/'tasks/v24_reference_record.json'),ensure_ascii=False,indent=2))
            sources['knowledge_snapshot/context_report.json']=cp
            change=temp/'changes.json'
            change.write_text(json.dumps(dict(part='v24',changed_files=list(CHANGED))))
            sources['knowledge_snapshot/knowledge_changes.json']=change
        for name,p in list(sources.items()):
            if p.suffix in ('.db','.sqlite3'):
                dest=temp/p.name
                with closing(sqlite3.connect(f'file:{p.resolve()}?mode=ro',uri=True)) as src, closing(sqlite3.connect(dest)) as dst:
                    src.backup(dst)
                    assert dst.execute('pragma integrity_check').fetchone()==('ok',)
                sources[name]=dest
        manifest=[]
        prefix='reward_redesign_v24_results/'
        with ZipFile(output,'x',ZIP_DEFLATED) as z:
            for name,p in sources.items():
                with p.open('rb') as stream: checksum=hashlib.file_digest(stream,'sha256').hexdigest()
                cond=next((x for x in Path(name).parts if x in CONDITIONS),None)
                group=Path(name).parts[0]
                run=status.get(group,{}).get(cond,{})
                cfg_path=ROOT/group/cond/'config.json' if cond else None
                eval_seeds=(read(cfg_path).get('evaluation_seeds') if cfg_path and cfg_path.exists() else None)
                z.write(p,prefix+name)
                manifest.append(dict(path=name,sha256=checksum,size=p.stat().st_size,format=p.suffix,
                                     condition=cond,description=Path(name).stem,complete=True,
                                     transitions=[0,run['steps']] if run else None,
                                     evaluation_seeds=eval_seeds if 'evaluation' in name else None))
            z.writestr(prefix+'manifest.json',json.dumps(dict(entries=manifest,omitted=omitted,storage=str(ROOT)),indent=2))
        with ZipFile(output) as z:
            assert z.testzip() is None
            for entry in manifest:
                with z.open(prefix+entry['path']) as stream:
                    assert hashlib.file_digest(stream,'sha256').hexdigest()==entry['sha256']
    return dict(path=str(output),bytes=output.stat().st_size,files=len(manifest))
