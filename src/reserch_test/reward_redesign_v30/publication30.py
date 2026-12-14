"""Local reports and three checksum-verified bundles."""
import csv
import hashlib
import json
import zipfile
from collections import Counter
from datetime import datetime

import numpy as np

from diagnostic30 import HERE, OUT, MODES, save

NOTEBOOK='planar_grasp_single_ppo_reward_redesign_v30.ipynb'
ROOT=HERE.parents[2]
KNOWLEDGE=('tasks/current.md','tasks/v30.md','decisions/current.md','index.md',
           'implementation/action_adapter.md','evidence/action_space.md','evidence/grasp_and_transport.md',
           'evidence/experiments/v29.md','evidence/experiments/v30.md','archive/completed_tasks/v30.md')


def read(name):
    return json.loads((OUT/name).read_text())


def video():
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.patches import Circle, Polygon
    from imageio_ffmpeg import get_ffmpeg_exe
    from adapter30 import build
    mpl.rcParams['animation.ffmpeg_path']=get_ffmpeg_exe()
    d=read('replay_traces.json')
    _,e,_=build('A',1)
    footprints=[p.numpy() for name,p in zip(e.geometry.names,e.geometry.polygons)
                if 'wheel' in name or 'chassis' in name]
    radius=e.reward_cfg.radius
    e.close()
    fig,axs=plt.subplots(2,2,figsize=(10,8))
    trajectory=[d['A_R0'],d['B_R2'],d['C_R2'],d['D_R2']]
    allpoints=np.array([p for rows in trajectory for r in rows for p in
                        (r['after']['pose'][:2],r['after']['ee'],r['after']['object'],r['after']['goal'])])
    path=OUT/'v30_reconstruction.mp4'
    with FFMpegWriter(fps=10).saving(fig,path,105) as writer:
        for i in range(max(map(len,trajectory))):
            for mode,ax,rows in zip(MODES,axs.flat,trajectory):
                k=min(i,len(rows)-1)
                r=rows[k]
                pose=r['after']['pose']
                th=pose[2]
                rot=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
                ax.clear()
                cropped=np.array([x['after']['pose'][:2] for x in rows[:k+1]])
                ax.plot(*cropped.T,color='tab:blue')
                for foot in footprints:
                    ax.add_patch(Polygon(foot@rot.T+pose[:2],color='tab:blue',alpha=.5))
                ax.plot(*r['after']['ee'],'o',color='tab:orange')
                ax.plot(*r['after']['object'],'x',color='tab:green')
                ax.add_patch(Circle(r['after']['goal'],radius,fill=False,linestyle=':'))
                ax.set_xlim(allpoints[:,0].min()-.5,allpoints[:,0].max()+.5)
                ax.set_ylim(allpoints[:,1].min()-.5,allpoints[:,1].max()+.5)
                ax.set_aspect('equal')
                ax.set_title(f"{mode} {'reference' if mode=='A' else 'R2'} | {r['after']['t']:.2f} s | {r['reason']} | held={r['held']}")
            writer.grab_frame()
    plt.close(fig)
    return path


def report():
    tracking=list(csv.DictReader((OUT/'tracking_comparison.csv').open()))
    replay=read('dynamic_feasibility.json')['rows']
    ranges=read('command_range_analysis.json')['phase_ranges']
    response=read('action_response_summary.json')
    bench=read('performance_benchmark.json')['runs']
    rows=list(csv.DictReader((OUT/'c2_rejection_details.csv').open()))
    evidence={}
    for mode in 'BCD':
        selected=[r for r in rows if r['mode']==mode and r['replay']=='R1']
        evidence[mode]=dict(Counter((r['phase'], cause) for r in selected for cause in r['causes'].split(';')))
    status=save('execution_status.json',dict(physical='complete',tracking='complete',regression='complete',
                replay='complete',exploration='held by physical gate',cpu_ppo='held by physical gate',
                gpu='not run',independent_reference=read('independent_witnesses.json'),
                video=(OUT/'v30_reconstruction.mp4').exists(),independent_new_modes_r1='0/9 successful'))
    lines=['# v30 CPU物理検証','',
           '通常初期状態のseed 90016を固定診断で再現。3.20秒に正常移動把持し、保持した状態で2.0192 m走行し、7.02秒で搬送成功。R0は保存接近指令と従来の搬送診断ドライバ。R1は実測平均速度からの逆算。R2は各ステップ7候補の診断専用の関節終端近似。学習データへの混入はない。','',
           '## 成功軌跡で必要な速度','',
           '| 区間 | 制御ステップ | 台車軸x [m/s] | 台車軸y [m/s] | yaw [rad/s] |',
           '|---|---:|---:|---:|---:|']
    for label,r in ranges.items():
        if r['n']:
            a,b=r['body_average']['min'],r['body_average']['max']
            show=[f'{x:.3f}〜{y:.3f}' for x,y in zip(a,b)]
            lines.append(f"| {label} | {r['n']} | "+' | '.join(show)+' |')
        else:
            lines.append(f"| {label} | 0 | — | — | — |")
    lines += ['', '独立した正常進入区間は制御ステップ集約では0。正常進入と把持は同じ制御ステップ。物理サブステップのイベントをCSVに含める。従来範囲外はx 52、y 12、yaw 9、重複を含む。搬送の34ステップすべてでx範囲外。平均速度・開始瞬間・終端瞬間・台車成分・アーム成分を別々に保存した。','',
              '## 再現と認証','',
              '| 条件 | 方法 | 範囲外 | IK飽和 | C2 fallback | EE位置RMSE m | EE速度RMSE m/s | 正常進入 / 把持 / 搬送 | 終端 |',
              '|---|---|---:|---:|---:|---:|---:|---:|---|']
    for r in replay:
        lines.append(f"| {r['mode']} | {r['replay']} | {r['outside_count']}/{r['steps']} | {r['saturation_rate']:.1%} | "
                     f"{r['fallback_rate']:.1%} | {r['ee_position_rmse']:.3f} | {r['ee_velocity_rmse']:.3f} | "
                     f"{int(r['entry'])}/{int(r['grasp'])}/{int(r['success'])} | {r['reason']} |")
    lines+=['','独立4保存witnessではAが3/4搬送成功。成功した3軌跡を追加のR1に使用した結果、B/C/Dで搬送0/9。','']
    lines+=['','C/Dは暫定尺度 (0.80, 0.65 m/s, 1.80 rad/s) 共通。独立バンクの制約付きQPサンプルの約86%を含み、従来尺度は約33%。最大尺度は同バンクの全サンプルを含んだが、同じ正規化行動での速度誤差も増加した。バンクは実行可能集合の全境界を表さない。','',
            '棄却CSVは最初に直接観測したサンプルにおける違反を同時に記録する。連続区間で認証できなかったケースの厳密な根本原因は未確定。候補の棄却件数と制御ステップのfallbackは別。','']
    for m in 'BCD':
        top=Counter(evidence[m]).most_common(5)
        lines.append(f"- {m}（R1）の主な棄却記録 "+'、'.join(f'{phase}/{cause} {n}' for (phase,cause),n in top))
    lines+=['','## 応答と処理負荷','','| 条件 | 共通世界要求の固定診断RMSE m/s | 隣接行動の平均速度差 m/s | 中央値 遷移/秒 |',
            '|---|---:|---:|---:|']
    for m in MODES:
        a=[r for r in tracking if r['mode']==m]
        rmse=np.sqrt(np.average([float(r['rmse'])**2 for r in a],weights=[int(r['n']) for r in a]))
        lines.append(f"| {m} | {rmse:.3f} | {response[m]['mean_adjacent_velocity_change']:.6f} | "
                     f"{np.median([r['transitions_per_second'] for r in bench[m]]):.1f} |")
    lines+=['','固定追従は最大1秒。Aは関節位置保持対照。応答性は3 seed、17点の同一状態分岐で前後EE行動のみを変えた。Aの末尾3次元は関節角で、速度軸としての感度比較には制限がある。',
            '性能は固定48遷移のウォームアップを除いた3反復。計測中に別の物理診断が並行した場合がある。PPO性能は測定対象外。','',
            '## 判断と限界','',
            'GPU比較は保留。Aを基準として維持する。範囲拡大と候補認証だけでは、通常初期状態からの正常移動把持・搬送を新方式で再現できた証拠が得られなかった。CPU探索とPPOは物理診断の判定に従い見送った。R2は有限候補で、到達不能の証明にはならない。']
    (OUT/'cpu_validation.md').write_text('\n'.join(lines)+'\n')
    (OUT/'gpu_recommendation.md').write_text('# GPU比較判断\n\n保留。Aを基準にする。候補は、既存制約のまま通常初期状態の独立witnessで正常進入と把持が再現でき、応答性と計算負荷を確認してから再評価する。\n')
    return status


def archive():
    report()
    summary_omissions={'replay_traces.json','witness_reference.json','v30_reconstruction.mp4'}
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    paths={}
    for category in ('summary','full_logs','models_videos'):
        files={}
        if category=='summary':
            files.update({f'results/{p.name}':p for p in OUT.iterdir() if p.is_file() and p.name not in summary_omissions})
            files.update({f'source/{p.name}':p for p in HERE.glob('*.py')})
            files.update({f'knowledge_snapshot/{k}':ROOT/'knowledge'/k for k in KNOWLEDGE})
            files.update({f'notebook/{NOTEBOOK}':HERE/NOTEBOOK,'README.md':HERE/'README.md',
                          'knowledge_snapshot/AGENTS.md':ROOT/'AGENTS.md'})
        elif category=='full_logs':
            for k in ('replay_traces.json','witness_reference.json','successful_witness_audit.csv','c2_rejection_details.csv'):
                files['results/'+k]=OUT/k
        else:
            files['videos/v30_reconstruction.mp4']=OUT/'v30_reconstruction.mp4'
        files['execution_status.json']=OUT/'execution_status.json'
        prefix='reward_redesign_v30_results/'
        path=HERE/f'reward_redesign_v30_{stamp}_{category}.zip'
        manifest={}
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
            for key,p in files.items():
                data=p.read_bytes()
                manifest[key]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
                z.writestr(prefix+key,data)
            z.writestr(prefix+'manifest.json',json.dumps(dict(kind=category,files=manifest),indent=2))
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            assert all(hashlib.sha256(z.read(prefix+k)).hexdigest()==v['sha256'] for k,v in manifest.items())
        paths[category]=path.name
    return paths
