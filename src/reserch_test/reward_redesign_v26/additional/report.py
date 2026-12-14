from datetime import datetime
from hashlib import file_digest, sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import statistics

from additional.workflow import *


def summarize():
    data={}
    for scenario in ('5s_selection','45s_independent'):
        with (OUT/f'exploration_{scenario}.json').open() as f:
            d=json.load(f)
        results={}
        rows=[]
        for option,run in d['results'].items():
            m=run['summary']
            row=dict(option=option,n=m['n'],violations=m['unsafe'],body_collision=m['reasons'].get('body_collision',0),
                out_of_bounds=m['reasons'].get('out_of_bounds',0),false_safe=m['false_safe'],speed=m['mean_speed'],
                stopped=m['stopped'],turn=m['turn'],reduced=m['reduced'],brake=m['brake'],
                forward_maintained=m['forward_maintained'],interventions=m['interventions'],entry=m['entry'],
                moving_grasp=m['grasp'],transport=m['success'],near_30=m['safe_windows']['0.3']['reached'],
                safe_half=m['safe_windows']['0.3']['windows']['0.5'].get('safe',0),
                safe_two=m['safe_windows']['0.3']['windows']['2.0'].get('safe',0),
                filter_seconds=run['filter_seconds'],wall_seconds=run['wall_seconds'],
                transitions=m['steps'],transitions_per_second=m['steps']/run['wall_seconds'])
            results[option]=row
            rows.append(row)
        table(f'exploration_{scenario}_summary.csv',rows)
        data[scenario]=results
    d=data['45s_independent']
    a,b=d['F2'],d['F4']
    reason=(f'F4 reduced braking {a["brake"]}→{b["brake"]}, but body collisions '
            f'{a["body_collision"]}→{b["body_collision"]} and false-safe events '
            f'{a["false_safe"]}→{b["false_safe"]} increased. Retain F2 as the comparison reference.')
    dump('selected_filter.json',dict(cpu_candidate=asdict(CANDIDATE),reference=asdict(BASE),
         adopted=None,gpu_recommended=False,reason=reason))
    lines=['# v26 追加CPU検証','',
           'F4はP3連続線分・0.8秒・2 cm・境界付近の追加探索。45秒評価は20独立共通seed、C2 numbaを共通化した。',
           '線分と矩形の距離は固定姿勢で幾何学的に計算し、時間方向には既存のサブステップ変位上限を使用した。',
           '線分接続には距離差・弦長の条件を使う。未観測領域の安全性は確定できない。','']
    for scenario,results in data.items():
        lines.extend([f'## {scenario}','',
          '| 条件 | 違反 | 車体衝突 | 範囲外 | 偽安全 | 0.5秒安全 | 2秒安全 | 速度 m/s | 停止率 | 旋回・減速・制動 | 正常進入・移動把持 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for mode,x in results.items():
            lines.append(f'| {mode} | {x["violations"]}/{x["n"]} | {x["body_collision"]} | {x["out_of_bounds"]} |'
                         f' {x["false_safe"]} | {x["safe_half"]} | {x["safe_two"]} | {x["speed"]:.3f} |'
                         f' {x["stopped"]:.1%} | {x["turn"]} / {x["reduced"]} / {x["brake"]} |'
                         f' {x["entry"]} / {x["moving_grasp"]} |')
        lines.append('')
    lines.extend(['## 判断','',
        'GPU比較は保留。範囲外終了、近接後の安全と速度維持、把持の発生を合わせて判断する。',
        '候補解像度は129点の有限探索を診断用に使った。干渉回避可能な連続制御が存在しないことの証明は未実施。',
        '到達可能性は実機寸法と元の指進入判定を用いた固定関節・正の直進速度の配置サンプルで評価した。'
        '学習や経路指令には使っていない。',
        '衝突前分岐は各開始時刻内で観測状態の一致を確認した。時刻をまたぐ状態一致や乱数内部のハッシュは行っていない。',
        'P0/P3で結論が変わった偽安全は表現感度として記録した。遮蔽とビーム間見逃しの一意な分離は未確認。',
        'サマリCSVの秒数は別のCPU診断と共存した実行時の参考値。GPU性能は未計測。'])
    (OUT/'additional_validation_report.md').write_text('\n'.join(lines)+'\n')
    return data


def plot_and_video(data):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, FFMpegWriter
    from diagnostics25 import world_polygons
    dirs=(OUT/'figures',OUT/'videos')
    for path in dirs:
        path.mkdir(parents=True,exist_ok=True)
    values=data['45s_independent']
    fig,axes=plt.subplots(1,3,figsize=(10,4))
    for ax,key,label in zip(axes,('body_collision','stopped','safe_two'),('Body collisions','Stopped fraction','30 cm / safe 2 s')):
        ax.bar(values.keys(),[i[key] for i in values.values()])
        ax.set_title(label)
    fig.suptitle('20 independent seeds, 45 s limit')
    fig.tight_layout()
    fig.savefig(dirs[0]/'independent_exploration.png',dpi=150)
    plt.close(fig)
    oob=json.loads((OUT/'out_of_bounds_analysis.json').read_text())['records']
    seed=next((a['seed'] for a in oob if sum(r['seed']==a['seed'] for r in oob)>1),None)
    if seed is not None:
        fig,axes=plt.subplots(3,1,figsize=(9,8),sharex=True)
        for record in (r for r in oob if r['seed']==seed):
            rows=record['trace']
            t=[r['time'] for r in rows]
            axes[0].plot(t,[r['object_distance'] for r in rows],label=record['mode'])
            axes[1].plot(t,[r['command'][0] for r in rows],linestyle=':',label=record['mode']+' requested')
            axes[1].plot(t,[r['applied'][0] for r in rows],label=record['mode']+' applied')
            axes[2].plot(t,[r['yaw_rate'] for r in rows],label=record['mode'])
        for ax,label in zip(axes,('Object distance (m)','Forward command (m/s)','Yaw rate (rad/s)')):
            ax.set_ylabel(label)
            ax.legend()
        axes[-1].set_xlabel('Time (s)')
        fig.suptitle(f'Boundary exit | paired seed {seed}')
        fig.tight_layout()
        fig.savefig(dirs[0]/'out_of_bounds_paired.png',dpi=150)
        plt.close(fig)
    cases=json.loads((OUT/'false_safe_replays.json').read_text())['events']
    if not cases:
        return
    item=cases[0]
    _,cfg,r,s,_=v25.load()
    env=environment('V25-A',cfg,r,s,1,'cpu',OPTIONS['F0'])
    g=v25.geometry(env)
    env.close()
    rays=np.asarray(item['rays'])
    local=g.origin+rays[:,None]*g.beams
    cloud=world_polygons(local[rays<g.range_max-1e-6],item['pre_pose'])
    path=np.array(item['predicted_path'])
    actual=np.asarray(item['actual_path'])
    fig,ax=plt.subplots(figsize=(7,6))
    point=path[0,:2]
    def draw(i):
        ax.clear()
        ax.set(xlim=(point[0]-1.1,point[0]+1.1),ylim=(point[1]-1.1,point[1]+1.1),aspect='equal',
               title=f"Replayed false-safe event | seed {item['seed']}")
        for poly in item['walls']:
            ax.add_patch(plt.Polygon(poly,color='gray',alpha=.2))
        ax.scatter(*cloud.T,s=12,label='pre-step LiDAR')
        ax.plot(*path[:i+1,:2].T,color='C1',label='predicted hold')
        ax.plot(*actual[:,:2].T,'o-',color='C3',label='measured endpoints')
        for p in world_polygons(g.polygons,path[i]):
            ax.add_patch(plt.Polygon(p,fill=False,edgecolor='C1'))
        ax.legend(loc='best')
    draw(len(path)-1)
    fig.savefig(dirs[0]/'false_safe_geometry.png',dpi=150)
    try:
        import imageio_ffmpeg
        plt.rcParams['animation.ffmpeg_path']=imageio_ffmpeg.get_ffmpeg_exe()
        animation=FuncAnimation(fig,draw,frames=len(path))
        animation.save(dirs[1]/'false_safe_replay.mp4',writer=FFMpegWriter(fps=12),dpi=100)
    finally:
        plt.close(fig)


def previous_integrity():
    import re
    matches={}
    for archive in sorted(HERE.parent.glob('reward_redesign_v26_20261213_210230_*.zip')):
        with ZipFile(archive) as z:
            for row in json.loads(z.read('manifest.json')):
                f=HERE.parent/row['path']
                if row['path'].startswith('results/') and f.is_file():
                    with f.open('rb') as src:
                        matches[row['path']]=file_digest(src,'sha256').hexdigest()==row['sha256']
    return dump('previous_integrity.json',dict(file_count=len(matches),mismatches=[k for k,v in matches.items() if not v]))


def export():
    workspace=next(p for p in HERE.parents if (p/'knowledge').is_dir())
    knowledge=[workspace/'knowledge'/p for p in ('tasks/v26.md','evidence/experiments/v26.md',
              'implementation/safety_filter.md','evidence/safety.md','implementation/performance.md')]
    groups={'summary':{},'full_logs':{},'models_videos':{}}
    long={'exploration_5s_selection.json','exploration_45s_independent.json','historical_replay_45s.json',
          'branch_traces.json','out_of_bounds_analysis.json'}
    for path in sorted(OUT.rglob('*')):
        if not path.is_file() or path.name=='manifest.json':
            continue
        name=path.relative_to(HERE).as_posix()
        if path.name in long or path.name.startswith('late_'):
            groups['full_logs'][name]=path
            if path.name.startswith('exploration_'):
                stripped=json.loads(path.read_text())
                for result in stripped['results'].values():
                    result.pop('traces',None)
                groups['summary'][name]=json.dumps(stripped,ensure_ascii=False,indent=2).encode()
        else:
            groups['models_videos' if path.suffix=='.mp4' else 'summary'][name]=path
    for p in knowledge:
        groups['summary'][f'knowledge_snapshot/{p.relative_to(workspace)}']=p
    for p in (HERE/'workflow.py',HERE/'report.py',HERE.parent/'filter26.py',HERE.parent/'continuous26.py',
              HERE.parent/'runner26.py',HERE.parent/'planar_grasp_single_ppo_reward_redesign_v26.ipynb'):
        groups['summary'][f'source/{p.name}']=p
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    output={}
    for kind,files in groups.items():
        zip_path=HERE/f'reward_redesign_v26_additional_{stamp}_{kind}.zip'
        with ZipFile(zip_path,'w',ZIP_DEFLATED,compresslevel=4) as z:
            manifest=[]
            for name,source in files.items():
                if isinstance(source,Path):
                    z.write(source,name)
                    with source.open('rb') as f:
                        digest=file_digest(f,'sha256').hexdigest()
                    length=source.stat().st_size
                else:
                    z.writestr(name,source)
                    digest,length=sha256(source).hexdigest(),len(source)
                manifest.append(dict(path=name,sha256=digest,bytes=length))
            z.writestr('manifest.json',json.dumps(manifest,indent=2))
        with ZipFile(zip_path) as z:
            assert z.testzip() is None
            for row in manifest:
                with z.open(row['path']) as f:
                    assert file_digest(f,'sha256').hexdigest()==row['sha256']
        output[kind]=str(zip_path)
    dump('manifest.json',output)
    return output
