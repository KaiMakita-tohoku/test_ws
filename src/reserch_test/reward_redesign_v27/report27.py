from datetime import datetime
from hashlib import file_digest
from zipfile import ZIP_DEFLATED, ZipFile

from runner27 import *


def records(name):
    file=OUT/f'{name}.json'
    return json.loads(file.read_text())['results'] if file.exists() else {}


def evidence_vector(result):
    s=result['summary']
    near=s['safe_windows']['0.3']
    return (s['grasp'],s['entry'],near['windows']['2.0'].get('safe',0),
            near['windows']['0.5'].get('safe',0),near['reached'],-s['unsafe'],s['mean_speed'])


def choose():
    screening=records('selection_5s')
    if set(screening)!=set(PROFILES):
        raise RuntimeError('Complete selection_5s before selecting independent profiles')
    # Pick one representative per family. Use progress events prior to safety
    # and movement as tie breakers, so immobility alone cannot win.
    one=max((k for k in screening if k.startswith('E1-')),key=lambda k:evidence_vector(screening[k]))
    multiple=max((k for k in screening if k.startswith(('E2-','E3'))),key=lambda k:evidence_vector(screening[k]))
    return save('selected_profiles.json',dict(reference='E0',cpu_diagnostics=[one,multiple],
                profiles={k:asdict(PROFILES[k]) for k in ('E0',one,multiple)},
                basis='Family representatives by grasp, entry, safety window and reach before safety and speed tie breaks.',
                optuna_run=False,optuna_reason='Predeclared parameter grid used; no extra optimization run.',
                gpu_recommended=False))


def row(key,result):
    s=result['summary']
    near=s['safe_windows']['0.3']
    return dict(condition=key,episodes=s['n'],unsafe=s['unsafe'],body_collision=s['reasons'].get('body_collision',0),
        penetration=s['reasons'].get('finger_penetration',0),out_of_bounds=s['reasons'].get('out_of_bounds',0),
        ee_min=s['ee'],safe_half=near['windows']['0.5'].get('safe',0),safe_two=near['windows']['2.0'].get('safe',0),
        reach30=near['reached'],entry=s['entry'],moving_grasp=s['grasp'],transport=s['success'],
        speed=s['mean_speed'],stopped=s['stopped'],transitions=s['steps'],mean_duration=s['mean_duration'],
        safe_half_per_1000=s['safe_half_per_1000'],wall_seconds=result['wall_seconds'])


def report():
    import csv
    independent={}
    for p in sorted(OUT.glob('independent_*.json')):
        independent.update(json.loads(p.read_text())['results'])
    outputs={'screening':records('selection_5s'),'independent':independent}
    status={'gpu_started':any((OUT/'gpu').glob('*/config.json')) or any((OUT/'gpu').glob('*/checkpoint_0.zip')),'cpu_completed':[p.parent.name for p in sorted(OUT.glob('cpu/*/summary_4096.json'))],
            'independent_completed':list(independent),'selected_profiles_present':(OUT/'selected_profiles.json').exists()}
    save('execution_status.json',status)
    for title,results in outputs.items():
        items=[row(k,v) for k,v in results.items()]
        if items:
            with (OUT/f'{title}.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(items[0]))
                writer.writeheader();writer.writerows(items)
    lines=['# v27 時間相関探索のCPU検証','',
           'F0相当の環境、147次元観測、5次元行動、V22-D報酬、V23-D学習構造。'
           '探索のCPU比較ではC2 numbaを共通化。GPU既定はreference。','']
    for title,results in outputs.items():
        lines.extend([f'## {title}','',
             '| 条件 | 件数 | 違反 | 車体衝突 | 指貫通 | 範囲外 | 30 cm | 0.5秒安全 | 2秒安全 | 進入 | 移動把持 | 搬送 | 速度 m/s | 停止 | 0.5秒安全 / 1,000遷移 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for key,result in results.items():
            m=row(key,result)
            lines.append(f'| {key} | {m["episodes"]} | {m["unsafe"]} | {m["body_collision"]} | {m["penetration"]}'
                         f' | {m["out_of_bounds"]} | {m["reach30"]} | {m["safe_half"]} | {m["safe_two"]}'
                         f' | {m["entry"]} | {m["moving_grasp"]} | {m["transport"]} | {m["speed"]:.3f}'
                         f' | {m["stopped"]:.1%} | {m["safe_half_per_1000"]:.3f} |')
        lines.append('')
    lines.extend(['## 4,096遷移CPU短時間学習','',
        '| 条件 | 遷移/秒 | 更新前ratio最大偏差 | PopArt更新数 |',
        '|---|---:|---:|---:|'])
    for name in status['cpu_completed']:
        r=json.loads((OUT/'cpu'/name/'summary_4096.json').read_text())
        ratio=r['consistency']['ratio_max_abs']
        ratio=f'{ratio:.2g}' if ratio is not None else '既存gSDE'
        lines.append(f'| {name} | {r["transitions_per_second"]:.2f} | {ratio} | {r["popart"]} |')
    lines.extend(['','## 検証範囲','',
        '初期探索の比較は同じ初期Actor・共通物理seed。物理比較の設定間では同じ乱数seedを使用し、'
        'gSDEの行列サンプリングと条件付きGaussianの乱数消費は異なる。固定観測試験で共通Gaussian射影を使用。',
        'Optunaは実施せず事前定義候補をスクリーニングした。CPUの速度は並行処理の影響を受ける。',
        'GPU比較は保留。E1は2秒安全例が1件増えたが、1,000遷移当たりの0.5秒安全接近はE0より少なかった。短時間学習はPPOと保存・復元の検証に用いた。'])
    (HERE/'reports'/'cpu_validation.md').write_text('\n'.join(lines)+'\n')
    return outputs


def plots():
    import matplotlib.pyplot as plt
    outputs=report()
    path=OUT/'figures'
    path.mkdir(exist_ok=True)
    fixed=json.loads((OUT/'fixed_distribution.json').read_text())['profile_results']
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for key in ('E0','E1-0.2','E2-0.5','E3'):
        acf=fixed[key]['acf']
        for axis,action in zip(axes,(0,2)):
            axis.plot([int(lag)*.1 for lag in acf],[v['empirical'][action] for v in acf.values()],
                      marker='o',label=key)
    for ax,title in zip(axes,('Forward','Arm joint 1')):
        ax.set(title=title,xlabel='Lag (seconds)',ylabel='Noise autocorrelation')
        ax.legend()
    fig.tight_layout();fig.savefig(path/'fixed_acf.png',dpi=150);plt.close(fig)
    for title,results in outputs.items():
        if not results:
            continue
        fig,axes=plt.subplots(1,3,figsize=(11,4))
        values=[row(key,result) for key,result in results.items()]
        for ax,key,label in zip(axes,('unsafe','safe_two','speed'),('Violations','30 cm and safe 2 s','Mean speed (m/s)')):
            ax.bar(results.keys(),[r[key] for r in values])
            ax.tick_params(axis='x',rotation=50)
            ax.set_title(label)
        fig.tight_layout();fig.savefig(path/f'{title}.png',dpi=150);plt.close(fig)
    return outputs


def gpu(approved,device='cuda:0'):
    if not approved or not device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('Explicit approval and a CUDA device are required')
    config=json.loads((OUT/'selected_profiles.json').read_text())
    if not config['gpu_recommended']:
        raise RuntimeError('CPU evidence does not currently recommend GPU comparison')
    for key in ('E0',*config['cpu_diagnostics'][:2]):
        smoke(key,'reference',device,65536,'gpu',evaluate_gpu=True)


def export():
    report()
    root=next(p for p in HERE.parents if (p/'knowledge').is_dir())
    paths={p.relative_to(HERE).as_posix():p for p in HERE.rglob('*')
           if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('reward_redesign_v27_')}
    for p in ('AGENTS.md','knowledge/index.md','knowledge/tasks/v27.md','knowledge/tasks/current.md',
              'knowledge/evidence/exploration.md','knowledge/evidence/experiments/v26.md',
              'knowledge/evidence/experiments/v27.md','knowledge/implementation/ppo.md'):
        f=root/p
        if f.is_file():
            paths[f'knowledge_snapshot/{p}']=f
    groups={'summary':{},'full_logs':{},'models_videos':{}}
    for name,p in paths.items():
        group='full_logs' if p.suffix=='.npz' else 'models_videos' if p.suffix in ('.zip','.rng','.mp4') else 'summary'
        groups[group][name]=p
    result={}
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    for group,items in groups.items():
        file=HERE/f'reward_redesign_v27_{stamp}_{group}.zip'
        manifest=[]
        with ZipFile(file,'w',ZIP_DEFLATED,compresslevel=4) as zip:
            for name,p in sorted(items.items()):
                zip.write(p,name)
                with p.open('rb') as f:
                    digest=file_digest(f,'sha256').hexdigest()
                manifest.append(dict(path=name,sha256=digest,bytes=p.stat().st_size))
            zip.writestr('manifest.json',json.dumps(manifest,indent=2))
        with ZipFile(file) as zip:
            assert zip.testzip() is None
            for row in manifest:
                with zip.open(row['path']) as f:
                    assert file_digest(f,'sha256').hexdigest()==row['sha256']
        result[group]=str(file)
    return result
