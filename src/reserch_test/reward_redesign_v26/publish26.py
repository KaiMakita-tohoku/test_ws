from datetime import datetime
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED

from diagnostics26 import *


def selected():
    f=OUT/'selected_filter.json'
    if not f.exists():
        raise RuntimeError('Generate or load an explicit CPU candidate selection')
    return Settings(**v25.read(f)['settings'])


def compare_gpu(approved,device='cuda:0'):
    if not approved:
        raise RuntimeError('Explicit GPU approval is required')
    if not device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for GPU comparison')
    selection=v25.read(OUT/'selected_filter.json')
    if not selection.get('recommend_gpu',False):
        raise RuntimeError('Review CPU evidence and explicitly record a GPU comparison recommendation')
    for condition in OBS:
        train(condition,selected(),device=device,budget=65536,tag='gpu',eval_seeds=tuple(v25.SEEDS))


def plot_export():
    import matplotlib.pyplot as plt
    paths=sorted(OUT.glob('branches_*.json'))
    output=OUT/'figures'
    output.mkdir(exist_ok=True)
    for path in paths:
        data=v25.read(path)
        comparison=data['comparison']
        fig, axes=plt.subplots(1,2,figsize=(9,4))
        axes[0].bar(list(comparison),[x['unsafe'] for x in comparison.values()])
        axes[0].set_ylabel('Unsafe episodes (matched anchors)')
        axes[1].bar(list(comparison),[x['mean_speed'] for x in comparison.values()])
        axes[1].set_ylabel('Mean vehicle speed (m/s)')
        fig.tight_layout()
        fig.savefig(output/f'{path.stem}.png',dpi=144)
        plt.close(fig)
    for path in sorted(OUT.glob('exploration_*.json')):
        item=v25.read(path)
        rows=item['results']
        fig,axes=plt.subplots(1,3,figsize=(10,3.5))
        for ax,label,values in (
          (axes[0],'Safety violations',[item['summary']['unsafe'] for item in rows.values()]),
          (axes[1],'30 cm and safe for 0.5 s',[item['summary']['safe_windows']['0.3']['windows']['0.5'].get('safe',0) for item in rows.values()]),
          (axes[2],'Mean speed (m/s)',[item['summary']['mean_speed'] for item in rows.values()])):
            ax.bar(list(rows),values)
            ax.set_ylabel(label)
        fig.suptitle(f"{item['horizon']:g} s, {next(iter(rows.values()))['summary']['n']} paired seeds")
        fig.tight_layout()
        fig.savefig(output/f'{path.stem}.png',dpi=144)
        plt.close(fig)
    return sorted(output.glob('*.png'))


def video_export():
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, FFMpegWriter
    from diagnostics25 import world_polygons, scan
    if not FFMpegWriter.isAvailable():
        try:
            import imageio_ffmpeg
            plt.rcParams['animation.ffmpeg_path']=imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError,RuntimeError):
            pass
    paths=sorted(OUT.glob('branches_*.json'))
    if not paths or not FFMpegWriter.isAvailable():
        return save('video_status.json',dict(status='unavailable',reason='Branch traces or ffmpeg missing'))
    preferred=OUT/('branches_v23_'+selected().geometry+'_4.json') if (OUT/'selected_filter.json').exists() else paths[0]
    data=v25.read(preferred if preferred.is_file() else paths[0])
    index=next((j for j in range(0,len(data['episodes']),4) if data['episodes'][j]['unsafe']
                and not data['episodes'][j+2]['unsafe']),0)
    paths=data['traces'][index:index+4]
    _,c,r,s,_=v25.load()
    env=fixture(c,r,s)
    g=v25.geometry(env)
    shape=g.polygons
    walls=env.geometry.tables.cpu().numpy()
    clouds=[]
    try:
        for series in paths:
            poses=np.array([row['base_pose'] for row in series])
            rays=scan(env,poses)
            local=g.origin+rays[...,None]*g.beams
            clouds.append([world_polygons(points[distance<g.range_max-1e-6],pose)
                           for points,distance,pose in zip(local,rays,poses)])
    finally:
        env.close()
    fig, ax=plt.subplots(figsize=(7,6))
    points=np.array([row['base_pose'][:2] for series in paths for row in series])
    target=points.mean(0)
    extent=max(np.ptp(points,axis=0))+.9
    def display_frame(tick):
        ax.clear()
        ax.set(xlim=(target[0]-extent/2,target[0]+extent/2),
               ylim=(target[1]-extent/2,target[1]+extent/2),aspect='equal',
               title=f'Matched CPU replay | t = {(tick+1)*c.dt:.1f} s')
        for polygon in walls:
            ax.add_patch(plt.Polygon(polygon,color='gray',alpha=.2))
        for i,series in enumerate(paths):
            j=min(tick,len(series)-1)
            row=series[j]
            contour=world_polygons(shape,row['base_pose'])
            diag=row['filter26']
            for k,polygon in enumerate(contour):
                ax.add_patch(plt.Polygon(polygon,fill=False,color=f'C{i}',linewidth=1.5,
                    label=f'F{i}: {diag["kind"]}, {row["base_speed"]:.2f} m/s' if k==0 else None))
            ax.scatter(*row['ee_xyz'][:2],color=f'C{i}',s=12)
            ax.scatter(*clouds[i][j].T,color=f'C{i}',s=4,alpha=.5)
        ax.legend(loc='upper right')
    video=OUT/'videos'/'matched_replay.mp4'
    video.parent.mkdir(exist_ok=True)
    movie=FuncAnimation(fig,display_frame,frames=max(map(len,paths)))
    movie.save(video,writer=FFMpegWriter(fps=5),dpi=110)
    plt.close(fig)
    return save('video_status.json',dict(status='generated',path=str(video.relative_to(HERE)),
                                         seed=data['episodes'][index]['seed'],scope='CPU diagnostic replay; sensor rays reconstructed at saved poses'))


def report():
    cpu={condition:(OUT/'cpu'/condition/'rollout_4096.json').is_file() for condition in OBS}
    gpu={condition:sorted(int(p.stem.split('_')[-1]) for p in (OUT/'gpu'/condition).glob('rollout_*.json'))
         for condition in OBS}
    status=save('execution_status.json',dict(cpu_smoke_completed=cpu,gpu_rollouts=gpu,
                    artifacts=sorted(p.name for p in OUT.glob('*.json')),
                    cuda_visible=torch.cuda.is_available()))
    summary=['# v26 CPU検証','',f'- CPU 4,096遷移完了条件 {", ".join(k for k,v in cpu.items() if v) or "未完了"}。',
             f'- GPU実行済み条件 {", ".join(k for k,v in gpu.items() if v) or "なし"}。','']
    if (OUT/'selected_filter.json').exists():
        item=v25.read(OUT/'selected_filter.json')
        summary.extend([f'- CPU候補 {item["settings"]}。',f'- GPU実施判断 {item["reason"]}。',''])
    summary.extend(['## CPU短時間学習','',
        '| 条件 | 遷移 | 秒 | 遷移/秒 | 介入 | 旋回のみ | 制動 | 偽安全 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for condition,done in cpu.items():
        if done:
            row=v25.read(OUT/'cpu'/condition/'rollout_4096.json')['filter26']
            summary.append(f'| {condition} | 4096 | {row["seconds"]:.2f} | {row["transitions_per_second"]:.2f}'
                f' | {row["interventions"]} | {row["turns"]} | {row["braked"]} | {row["false_safe"]} |')
    summary.append('')
    for path in sorted(OUT.glob('branches_*.json')):
        item=v25.read(path)
        summary.extend([f'## {path.stem}','',
            '| Filter | 違反 | 速度 m/s | 停止割合 | 旋回修正 | 減速修正 | 制動修正 | 偽安全 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for mode,row in item['comparison'].items():
            summary.append(f'| {mode} | {row["unsafe"]}/{row["n"]} | {row["mean_speed"]:.3f} | {row["stopped"]:.1%}'
                           f' | {row["turn"]} | {row["reduced"]} | {row["brake"]} | {row["false_safe"]} |')
        summary.append('')
    for path in sorted(OUT.glob('exploration_*.json')):
        item=v25.read(path)
        summary.extend([f'## {path.stem}', '', f'評価時間 {item["horizon"]:.0f}秒。','',
            '| Filter | 違反 | 30 cm到達 | 0.5秒安全 | 2秒安全 | 速度 m/s | 停止割合 | 進入 | 移動把持 | 搬送 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for mode,out in item['results'].items():
            row=out['summary']
            near=row['safe_windows']['0.3']
            summary.append(f'| {mode} | {row["unsafe"]}/{row["n"]} | {near["reached"]}'
                f' | {near["windows"]["0.5"].get("safe",0)} | {near["windows"]["2.0"].get("safe",0)}'
                f' | {row["mean_speed"]:.3f} | {row["stopped"]:.1%} | {row["entry"]}'
                f' | {row["grasp"]} | {row["success"]} |')
        summary.append('')
    summary.extend(['## 判断の範囲','',
        '分岐では同じ初期seed・固定行動のプレフィックスと、観測、姿勢、関節、速度、LiDARの一致を確認した。'
        '乱数内部状態まではハッシュ化していない。元Actorの指令を保持する1秒間の比較である。',
        '既存Actor診断は6共通seed、各5秒の予備比較。45秒の独立探索も小規模確認である。',
        '到達可能性は過去軌跡の実測範囲で調べた。全可達集合の検証は未実施。',
        'シミュレータ上の偽安全が残る。GPU学習および実機適用の判断は保留。',''])
    (HERE/'reports'/'cpu_validation.md').write_text('\n'.join(summary)+'\n')
    return status


def export():
    report()
    backend_report()
    workspace=next(p for p in HERE.parents if (p/'knowledge').is_dir())
    own=[p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts
         and not p.name.endswith('_summary.zip') and p.name!='manifest.json'
         and not p.name.startswith('reward_redesign_v26_')]
    knowledge=[workspace/'AGENTS.md',*(workspace/'knowledge'/p for p in
       ('index.md','decisions/current.md','tasks/current.md','tasks/v26.md','evidence/safety.md',
        'evidence/experiments/v26.md','implementation/safety_filter.md','implementation/ppo.md'))]
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    groups={'summary':[],'full_logs':[],'models_videos':[]}
    for path in own:
        name=path.relative_to(HERE).as_posix()
        suffix=path.suffix
        if suffix in ('.zip','.rng','.mp4'):
            group='models_videos'
        elif suffix=='.npz':
            group='full_logs'
        else:
            group='summary'
        groups[group].append((name,path))
    kernel_path=HERE.parent/'performance_v25_c2'/'optimized'/'kernels.py'
    groups['summary'].append(('source/p2_kernels.py',kernel_path))
    groups['summary'] += [(f'knowledge_snapshot/{p.relative_to(workspace)}',p) for p in knowledge if p.is_file()]
    outputs={}
    for kind,items in groups.items():
        archive=HERE/f'reward_redesign_v26_{stamp}_{kind}.zip'
        manifest=[]
        with ZipFile(archive,'w',ZIP_DEFLATED,compresslevel=3) as z:
            for name,path in sorted(items):
                data=path.read_bytes()
                z.writestr(name,data)
                manifest.append(dict(path=name,bytes=len(data),sha256=sha256(data).hexdigest()))
            z.writestr('manifest.json',json.dumps(manifest,indent=2))
        with ZipFile(archive) as z:
            assert z.testzip() is None
            for row in manifest:
                assert sha256(z.read(row['path'])).hexdigest()==row['sha256']
        outputs[kind]=str(archive)
    return outputs


def backend_report():
    from c2_validation26 import _csv
    from c2_backend import manifest
    c2=OUT/'c2_backend'
    c2.mkdir(exist_ok=True)
    v25.load()
    save('c2_backend/backend_configuration.json',dict(reference=manifest('reference'),
         numba=manifest('numba'),notebook_default='reference',cuda_training='reference',
         cuda_paired_protocol='Both use CPU certifier, tensor simulator and PPO remain CUDA'))
    if not (c2/'device_comparison.csv').exists():
        _csv('device_comparison.csv',[dict(status='unmeasured',reason='No matched CUDA measurements',
                                           cuda_visible=torch.cuda.is_available())])
    import csv
    eq=v25.read(c2/'c2_backend_equivalence.json') if (c2/'c2_backend_equivalence.json').is_file() else {}
    events=v25.read(c2/'additional_event_regression.json') if (c2/'additional_event_regression.json').is_file() else {}
    bench=[]
    if (c2/'backend_benchmark.csv').is_file():
        with (c2/'backend_benchmark.csv').open() as f:
            bench=list(csv.DictReader(f))
    with (c2/'device_comparison.csv').open() as stream:
        device_rows=list(csv.DictReader(stream))
    cuda_measured=any(row.get('backend')=='numba' for row in device_rows)
    phases=dict(cpu_ppo_rows=len(bench),cuda=torch.cuda.is_available(),comparison_cuda_completed=cuda_measured,
                reference_default=True,ppo_pair_complete=len(bench)>=2,three_cpu_repetitions_completed=len(bench)>=6)
    save('c2_backend/integration_status.json',phases)
    report=['# C2 P2バックエンド統合検証','',
            'NumbaPlanは基準Quinticを継承する。再計画と制動の元実装を、'
            '候補軌道の生成型だけを指定した専用名前空間で使用する。別環境のクラスや名前空間には作用しない。',
            '係数は読み取り専用、durationは不変。再構成・deepcopyではキャッシュを再作成する。',
            'P2の倍精度カーネル、元の根計算、外向き丸め、区間認証、制約とfallbackを維持する。',
            '',f'候補比較は{eq.get("candidates","未実行")}件、認証不一致は{eq.get("certification_mismatches","未計測")}件、'
            f'連続量の最大絶対差は{eq.get("numeric_max_abs_error","未計測")}。',
            '', '## 人工イベント直前状態','']
    for label,row in events.get('results',{}).items():
        happened=', '.join(k for k,v in row['events'].items() if v) or '未発生'
        report.append(f'- {label}の再現イベント {happened}。比較一致 {row["equal"]}。')
    report.extend(['','## PPO込み計測',''])
    for row in bench:
        report.append(f'- {row["backend"]} ({row["device"]}) {float(row["seconds"]):.2f}秒、'
                      f'{float(row["transitions_per_second"]):.2f}遷移/秒。')
    report.extend(['','アイドル条件での3反復およびCUDAは未計測。Notebookで再計測できる。'
         'CUDAの既存実装が使用するネイティブ認証と、CPU認証に揃えたP2対照は別の比較。'])
    (c2/'c2_backend_integration_report.md').write_text('\n'.join(report)+'\n')
    return phases
