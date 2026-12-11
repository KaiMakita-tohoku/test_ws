"""Notebook-facing operations for v21. Importing this module starts no jobs."""
from collections import Counter
from pathlib import Path
import json
import sys
import time
import zipfile

from common import BASE, CONFIG, HERE, read, write


def regression(output=None):
    import os
    import re
    import subprocess
    archive=HERE.parent/'archive/reward_redesign/v12/reward_redesign_v12'
    counts=0
    logs=[]
    for directory in (archive/'tests',HERE/'tests'):
        # The archived regression suite owns a different single_pickplace package.
        paths=(archive/'src',HERE) if directory.parent==archive else (HERE,)
        env=os.environ|{'PYTHONPATH':os.pathsep.join(map(str,paths))}
        result=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(directory)],
                              cwd=HERE,env=env,capture_output=True,text=True)
        logs.append(result.stdout+result.stderr)
        print(logs[-1])
        if output is not None:
            output.mkdir(parents=True,exist_ok=True)
            (output/'notebook_regression.txt').write_text('\n'.join(logs))
        result.check_returncode()
        counts+=int(re.search(r'Ran (\d+) tests?',logs[-1]).group(1))
    return counts


def gpu_device(device):
    import torch
    if device=='auto' and torch.cuda.is_available():
        device='cuda:0'
    if not device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('この処理には利用可能なCUDAデバイスが必要です。')
    index=torch.device(device).index or 0
    if index>=torch.cuda.device_count():
        raise ValueError(f'CUDA device {index} is not visible')
    return device


class Progress:
    def __init__(self, count):
        from IPython.display import display
        self.output=display('待機中',display_id=True)
        self.start=time.monotonic()
        self.done=0
        self.total=count
        self.last_update=0.

    def show(self, text):
        if self.output is not None:
            self.output.update(text)

    def trial(self, study, trial):
        from optuna.trial import TrialState
        self.done+=1
        now=time.monotonic()
        if self.done<self.total and now-self.last_update<2.:
            return
        self.last_update=now
        counts=Counter(t.state.name for t in study.get_trials(deepcopy=False))
        elapsed=now-self.start
        eta=elapsed/max(self.done,1)*max(0,self.total-self.done)
        complete=study.get_trials(deepcopy=False,states=(TrialState.COMPLETE,))
        best=max(complete,key=lambda t:t.values[0]).number if complete and len(study.directions)==1 else 'Paretoを分析セルで表示'
        self.show(f'Trial {trial.number} | {dict(counts)} | 候補 {best} | score {trial.values} | '
                  f'{elapsed:.0f}秒経過、残り約{eta:.0f}秒 | {trial.params}')

    def rollout(self, trial, weights, steps, goal, score, hardware, elapsed):
        rate=steps/max(elapsed,1e-6)
        self.show(f'Trial {trial.number if trial else "個別学習"} | PPO {steps:,}/{goal:,} | score {score} | '
                  f'{elapsed:.0f}秒経過、残り約{(goal-steps)/rate:.0f}秒 | {weights} | '
                  f'CPU {hardware["cpu_percent"]}% RAM {hardware["ram_used_bytes"]/2**30:.1f} GiB | '
                  f'GPU index/use%/VRAM MiB {hardware.get("nvidia_smi", "N/A")}')


def study_budget(storage,name,target,resume):
    import optuna
    try:
        study=optuna.load_study(study_name=name,storage=storage)
    except KeyError:
        return target
    if not resume:
        raise ValueError('既存Studyがあります。継続を有効化するか、別のStudy名を指定してください。')
    finished=sum(t.state.is_finished() for t in study.get_trials(deepcopy=False))
    return max(0,target-finished)


def benchmark(root,device,counts=(16,32,64,128),steps=15):
    import numpy as np
    from learning import hardware
    from reward import environment
    from runtime import load
    _,config,region,sensors,_=load()
    results=[]
    for n in counts:
        env=environment(config,region,sensors,n,device,BASE,True)
        try:
            env.reset()
            actions=np.random.default_rng(42).uniform(-.35,.35,size=(steps+2,n,5))
            for action in actions[:2]:
                env.step(action)
            before=dict(env.profile)
            begin=time.monotonic()
            for action in actions[2:]:
                env.step(action)
            seconds=time.monotonic()-begin
            results.append(dict(envs=n,seconds=seconds,transitions=n*steps,rate=n*steps/seconds,
                                profile={k:v-before.get(k,0) for k,v in env.profile.items()}))
        finally:
            env.close()
    data=dict(device=device,hardware=hardware(),environment=results)
    write(root/f'benchmark_{device.replace(":","_")}.json',data)
    return data


def ppo_parallel(root,db,name,space,settings,device,remaining,workers,candidates):
    import subprocess
    import torch
    from learning import ppo_study
    display=Progress(remaining)
    if workers==1:
        return ppo_study(root/'checkpoints',db,name,space,settings,device,remaining,candidates,
                         display.rollout,display.trial)
    first=torch.device(device).index or 0
    if first+workers>torch.cuda.device_count() or remaining<workers:
        raise ValueError('Workerごとに別GPUと少なくとも1 Trialが必要です。')
    ppo_study(root/'checkpoints',db,name,space,settings,device,0,candidates)
    import optuna
    from datetime import datetime
    work=root/'workers'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    work.mkdir(parents=True,exist_ok=False)
    processes=[]
    try:
        for index in range(workers):
            payload=dict(root=str(root/'checkpoints'),db=db,name=name,space=space,
                         settings=settings|{'worker_id':index+1},device=f'cuda:{first+index}',
                         trials=remaining//workers+(index<remaining%workers),offline=None)
            job=work/f'{index}.json'
            write(job,payload)
            with job.with_suffix('.log').open('w') as output:
                child=subprocess.Popen([sys.executable,'-m','notebook_workflow',str(job)],
                                       cwd=HERE,stdout=output,stderr=subprocess.STDOUT)
            processes.append(child)
        while any(p.poll() is None for p in processes):
            study=optuna.load_study(study_name=name,storage=db)
            trials=study.get_trials(deepcopy=False)
            active={t.number:t.user_attrs.get('progress',0) for t in trials if t.state.name=='RUNNING'}
            stats=Counter(t.state.name for t in trials)
            display.show(f'{dict(stats)} | Trialごとの遷移 {active} | Workerログ {work}')
            time.sleep(5)
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in processes:
            proc.wait()
    if any(p.returncode for p in processes):
        raise RuntimeError(f'Workerログを参照してください: {work}')
    return optuna.load_study(study_name=name,storage=db)


def video_settings():
    from shutil import which
    import matplotlib
    executable=which('ffmpeg')
    if executable is None:
        from imageio_ffmpeg import get_ffmpeg_exe
        executable=get_ffmpeg_exe()
    return matplotlib.rc_context({'animation.ffmpeg_path':executable})


def diagnostic_video(root):
    from runtime import load
    _,config,_,_,_=load()
    from single_pickplace.diagnostics_v20 import video
    out=root/'videos'/'v20_diagnostic_replay'
    out.mkdir(parents=True,exist_ok=True)
    evidence=read(HERE.parent/'reward_redesign_v20/witness.json')
    with video_settings():
        video({'transport_witness':evidence['fast_success']['rows']},config,out)
    return out/'transport_witness.mp4'


def evaluate_saved(checkpoint,root,seeds,device,video=False,weights=None):
    from stable_baselines3 import PPO
    from learning import evaluate
    from runtime import load
    _,config,region,sensors,_=load()
    provenance=checkpoint.parent/'provenance.json'
    saved=read(provenance) if provenance.exists() else {}
    if weights is None:
        weights=saved['weights']
    score_spec=saved.get('settings',{}).get('score_spec')
    policy=PPO.load(checkpoint,device=device)
    target=root/checkpoint.parent.name/checkpoint.stem
    if video:
        target.mkdir(parents=True,exist_ok=True)
        with video_settings():
            deterministic=evaluate(policy,config,region,sensors,weights,device,seeds,video_path=target,score_spec=score_spec)
        outcomes=dict(deterministic=deterministic)
    else:
        outcomes={name:evaluate(policy,config,region,sensors,weights,device,seeds,stochastic,score_spec=score_spec)
                  for name,stochastic in (('deterministic',False),('stochastic',True))}
    write(target/'evaluation.json',outcomes)
    return target,outcomes


def archive_results(root,db):
    import sqlite3
    from datetime import datetime
    from tempfile import TemporaryDirectory
    destination=root/f'v21_results_{datetime.now():%Y%m%d_%H%M%S_%f}.zip'
    with TemporaryDirectory() as tmp:
        snapshot=Path(tmp)/'optuna.sqlite3'
        if db.startswith('sqlite:///'):
            from contextlib import closing
            with closing(sqlite3.connect(db.removeprefix('sqlite:///'))) as source, closing(sqlite3.connect(snapshot)) as target:
                source.backup(target)
        with zipfile.ZipFile(destination,'x',zipfile.ZIP_DEFLATED,allowZip64=True) as export:
            if snapshot.exists():
                export.write(snapshot,'optuna.sqlite3')
            elif not db.startswith('sqlite:///'):
                import optuna
                summary={}
                for entry in optuna.get_all_study_summaries(storage=db):
                    study=optuna.load_study(study_name=entry.study_name,storage=db)
                    summary[entry.study_name]=study.trials_dataframe().to_json(orient='records')
                export.writestr('external_study_summary.json',json.dumps(summary))
            notebook=HERE/'planar_grasp_single_ppo_reward_redesign_v21.ipynb'
            export.write(notebook,'notebook/'+notebook.name)
            for config in sorted((HERE/'configs').glob('*.json')):
                export.write(config,config.relative_to(HERE))
            for path in sorted(root.rglob('*')):
                if path.is_file() and path.suffix not in ('.zip','.sqlite3','.db','.log') and not path.name.endswith(('-wal','-shm','-journal')):
                    export.write(path,path.relative_to(root))
                elif path.is_file() and path.suffix=='.zip' and 'checkpoint' in path.name:
                    export.write(path,path.relative_to(root))
    return destination


def visualize(root,db,name):
    import matplotlib.pyplot as plt
    import numpy as np
    import optuna
    import optuna.visualization as viz
    from IPython.display import Image, display
    from analysis import report
    folder=root/'figures'
    report(db,folder)
    study=optuna.load_study(study_name=name,storage=db)
    trials=study.get_trials(deepcopy=False,states=[optuna.trial.TrialState.COMPLETE])
    if len(trials)>1:
        target=lambda t:t.values[1]
        for title,build in [('parallel',lambda:viz.plot_parallel_coordinate(study,target=target,target_name='Exploration')),
                            ('contour',lambda:viz.plot_contour(study,params=['distance','safety'],target=target,target_name='Exploration'))]:
            fig=build()
            fig.write_html(folder/f'{name}_{title}.html',include_plotlyjs=True)
            from IPython.display import HTML
            display(HTML(fig.to_html(full_html=False,include_plotlyjs=True)))
    importance=read(folder/'importance.json').get(name,{}).get('importance',{}).get('1',{})
    terms={k:v for k,v in importance.items() if isinstance(v,(int,float))}
    if terms:
        fig,ax=plt.subplots()
        ax.barh(list(terms),list(terms.values()))
        ax.set_xlabel('fANOVA importance (exploration)')
        fig.tight_layout()
        fig.savefig(folder/f'{name}_importance.png')
        plt.close(fig)
    for path in sorted(folder.glob(f'{name}_*.png')):
        display(Image(filename=str(path)))


def compare_learning(root):
    from IPython.display import Image,display
    import matplotlib.pyplot as plt
    import numpy as np
    groups={}
    keys=('score','entry','grasp','success','ee_min','stop_fraction','unsafe')
    for parent in (root/'checkpoints',root/'finalists'):
        for path in parent.glob('**/evaluation_*.json'):
            suffix=path.stem.rsplit('_',1)[-1]
            if not suffix.isdigit():
                continue
            data=read(path)
            rows=data['rows']
            if not rows:
                continue
            groups.setdefault(path.parent.relative_to(root).as_posix(),[]).append((int(suffix),
               [data['score']]+[float(np.mean([r[k] for r in rows])) for k in keys[1:]]))
    if not groups:
        print('この出力先にPPO評価ログがありません。')
        return
    fig,axes=plt.subplots(2,4,figsize=(13,6))
    for label,values in sorted(groups.items()):
        values.sort()
        steps=[n for n,_ in values]
        metrics=np.asarray([r for _,r in values])
        for index,key in enumerate(keys):
            ax=axes.flat[index]
            ax.plot(steps,metrics[:,index],'.-',label=label)
            ax.set(xlabel='Training transitions',ylabel=key)
    axes.flat[-1].axis('off')
    if len(groups)<=8:
        axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(),loc='center',fontsize=7)
    fig.tight_layout()
    folder=root/'figures'
    folder.mkdir(exist_ok=True)
    path=folder/'notebook_ppo_comparison.png'
    fig.savefig(path)
    plt.close(fig)
    display(Image(filename=str(path)))


def analyze_learning(folder,out):
    import matplotlib.pyplot as plt
    import numpy as np
    from IPython.display import Image,display
    log=folder/'learning.jsonl'
    if not log.is_file():
        print('学習ログがありません。')
        return
    records=[json.loads(line) for line in log.read_text().splitlines()]
    out.mkdir(parents=True,exist_ok=True)
    events=[event for row in records for event in row['events']]
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for threshold in (.30,.15,.10):
        sample=[e['rollout_normalized'] for e in events if e['ee']<=threshold]
        if sample:
            axes[0].hist(sample,alpha=.4,label=f'≤{threshold:g} m')
    if axes[0].has_data():
        axes[0].legend()
    axes[0].set_xlabel('Rollout-normalized Advantage')
    components={}
    for row in records:
        for name,data in row.get('components',{}).items():
            components.setdefault(name,[]).append(data['rollout_lane_discounted_mean'])
    nonzero={k:float(np.mean(v)) for k,v in components.items() if any(v)}
    axes[1].barh(list(nonzero),list(nonzero.values()))
    axes[1].set_xlabel('Mean rollout discounted component')
    fig.tight_layout()
    path=out/f'{folder.parent.name}_{folder.name}_advantage.png'
    fig.savefig(path)
    plt.close(fig)
    display(Image(filename=str(path)))
    write(path.with_suffix('.json'),dict(events=len(events),components=nonzero,
          component_advantage=None,component_gradient=None))


if __name__=='__main__':
    from learning import ppo_study
    job=read(sys.argv[1])
    job['directory']=Path(job.pop('root'))
    import torch
    torch.set_num_threads(job['settings']['threads'])
    ppo_study(**job)
