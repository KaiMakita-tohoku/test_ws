"""Summarize measured CPU/GPU evidence and seal three local archives."""
from collections import Counter
import csv
from datetime import datetime
from hashlib import sha256
import json
import zipfile

import numpy as np

from diagnostics31 import summarize_evaluation, table
from runner31 import HERE, OUT, STAGES, base, write

ROOT=HERE.parents[2]
NOTEBOOK='planar_grasp_single_ppo_reward_redesign_v31.ipynb'
KFILES=('index.md','decisions/current.md','tasks/current.md','tasks/v31.md','implementation/ppo.md',
        'evidence/grasp_and_transport.md','evidence/experiments/v30.md','evidence/experiments/v31.md','archive/completed_tasks/v31.md')
REPORTS=('experiment_protocol.md','gpu_execution_guide.md','cpu_report.md')


def benchmark():
    hist=HERE.parent/'reward_redesign_v25'/'runs'/'gpu'/'V25-A'
    records=[json.loads(row) for row in (hist/'rollouts.jsonl').read_text().splitlines()]
    rollout=[r['ppo']['runtime']['wall_seconds'] for r in records if 'runtime' in r['ppo']]
    assess=[base.read(hist/f'evaluation_timing_{t}.json')['seconds'] for t in (16384,32768,49152)]
    typical_rollout=float(np.median(rollout))
    typical_eval=float(np.median(assess))
    approx=dict(historical_rollout_seconds=typical_rollout,historical_regular_eval_seconds=typical_eval,
                historical_stage1_wall_seconds=base.read(hist/'complete.json')['seconds'],
                approximate_cumulative_hours_including_regular_eval=[
                    (limit/4096*typical_rollout+(limit/16384+2)*typical_eval)/3600 for limit in STAGES],
                caveat='Historical same baseline only, no v31 GPU measurement. Hardware, longer trajectories, checkpoint size, diagnostics and stochastic/independent evaluations affect runtime.')
    cpu=OUT/'cpu'/'rollout_4096.json'
    if cpu.exists():
        d=base.read(cpu)
        approx['cpu_v31_4096']={k:d[k] for k in ('seconds','transitions_per_second','environment_profile_delta')}
    return write(OUT/'performance_benchmark.json',approx)


def aggregate():
    paths=[p for p in sorted(OUT.glob('*/evaluation_*.json'))]
    stage_rows=[]
    funnel=[]
    for p in paths:
        a,b=summarize_evaluation(p)
        stage_rows.append(dict(run=p.parent.name,**a))
        funnel.extend(dict(run=p.parent.name,**r) for r in b)
    for p in sorted(OUT.glob('*/rollout_*.npz')):
        with np.load(p) as d:
            near=d['distance']<=.3
            entry=d['entry'].astype(bool)
            grasp=d['moving_grasp'].astype(bool)
            for name,x,second,y in [('reach30','near','entry',entry),('entry','entry','moving_grasp',grasp),
                                    ('held','held','transport',d['success'])]:
                pred=near if x=='near' else d[x]
                denom=int(pred.sum())
                num=int((pred&y).sum())
                funnel.append(dict(run=p.parent.name,file=p.name,unit='same_transition',given=name,outcome=second,
                                   numerator=num,denominator=denom,rate=num/denom if denom else None))
    if stage_rows:
        table(OUT/'stage_evaluation.csv',stage_rows)
    if funnel:
        table(OUT/'event_funnel.csv',funnel)
    mappings={'critic':'critic_diagnostics','gradient':'gradient_diagnostics','retention':'success_retention_analysis'}
    for src,dst in mappings.items():
        rows=[]
        fields=None
        for p in sorted(OUT.glob(f'*/{src}_*.csv')):
            with p.open() as f:
                reader=csv.DictReader(f)
                fields=['run',*reader.fieldnames]
                rows.extend(dict(run=p.parent.name,**x) for x in reader)
        if fields:
            table(OUT/f'{dst}.csv',rows,fields)
    return stage_rows


def report():
    evaluations=aggregate()
    performance=benchmark()
    cpu=OUT/'cpu'
    status=write(OUT/'execution_status.json',dict(
        cpu_smoke=(cpu/'checkpoint_4096.zip').exists(),
        cpu_resume=(OUT/'checkpoint_resume_validation.json').exists(),
        artificial_event=(OUT/'success_event_diagnostics.json').exists(),
        gpu_stages=[bool((OUT/'gpu'/f'stage_{i}_complete.json').exists()) for i in range(1,5)],
        gpu_result='not run' if not (OUT/'gpu').exists() else 'see gpu stage files'))
    if (cpu/'validation_4096.json').exists():
        d=base.read(cpu/'validation_4096.json')
        packet=base.read(cpu/'rollout_4096.json')
        d.update(stage='CPU integration, 4096 transitions',actor_update_norm=packet['ppo']['actor_update_norm'],
                 critic_update_norm=packet['ppo']['critic_update_norm'],popart_updates=packet['ppo']['critic_fit']['popart_updates'],
                 pcgrad_changed=packet['ppo']['surgery']['batches_changed'],
                 reliability=packet['normalization']['reliability'],event_history=packet['normalization']['event_history'])
        write(OUT/'cpu_validation.json',d)
    else:
        d={}
    note=['# v31 CPU統合検証','',
          'V25-A相当を新規初期化して使用。台車・関節角度指令、147次元観測、C2基準実装、V22-D報酬とV23-D学習構造を維持。保存された成功軌跡は診断用。','']
    if d:
        note += [f"通常45秒環境、64環境×64ステップのCPU学習 {d['n']:,} 遷移。"
                 f"時間 {performance['cpu_v31_4096']['seconds']:.1f} 秒、Actor更新ノルム {d['actor_update_norm']:.4g}、"
                 f"Critic更新ノルム {d['critic_update_norm']:.4g}、PCGrad射影で変化したバッチ {d['pcgrad_changed']}。"
                 f"更新前の生行動log-prob最大差 {d['pre_update_log_prob_max_error']:.3g}。自然イベント窓 {d['events']} 件。",'']
    for row in evaluations:
        note.append(f"- {row['run']} / {row['file']}、{row['n']} seed。平均最短EE {row['mean_min_ee_m']:.3f} m、"
                    f"正常進入 {row['entry']}、正常移動把持 {row['valid_moving_grasp']}、搬送 {row['success']}、"
                    f"平均前進 {row['mean_speed']:.3f} m/s、停止率 {row['stop_fraction']:.1%}。")
    note += ['', '## Checkpointと診断', '',
             '学習ネットワークと両Optimizer、PopArt、Mixing履歴、RNG、gSDE行列、VecEnvテンソルとレーン別C2参照軌道を保存。'
             '評価・イベント履歴は同じrunの隣接ファイルに保存。CPU分割検証は128遷移から256遷移までの更新で比較。'
             'C2の純粋な係数キャッシュとランタイムの関数は起動時に再構築する。ライブラリ版違い、CUDA上、任意の中間サブステップからの完全一致は未検証。','',
             'Criticは全状態／近傍／保持別に記録し、Return分散が小さくEVを評価できない場合は空欄。'
             '勾配は固定サンプルの生Advantage診断と、実更新ミニバッチのMixing後・射影後を区別。'
             '成功イベントの尤度はgSDEの周辺Gaussianによる。同一時系列の探索行列や成功確率の推定は対象外。'
             '人工把持は診断専用で、学習・定着評価に含めない。', '',
             'V12-Dでは262,144遷移後に共通20 seedの停止割合99.27%、把持・搬送0件。今回の学習予算不足は検証仮説。']
    (OUT/'cpu_report.md').write_text('\n'.join(note)+'\n')
    return status


def archive():
    from stage1_review import analyse
    analyse()
    report()
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    paths={}
    members=[p for p in OUT.rglob('*') if p.is_file() and not any(part.startswith('gpu_failed_initial_save_') for part in p.relative_to(OUT).parts)]
    for kind in ('summary','full_logs','models_videos'):
        picked={}
        for p in members:
            is_model=p.suffix in ('.zip','.state','.mp4')
            is_raw=p.suffix=='.npz'
            if kind=='summary' and not is_model and not is_raw or kind=='full_logs' and is_raw or kind=='models_videos' and is_model:
                picked['results/'+str(p.relative_to(OUT))]=p
        picked['execution_status.json']=OUT/'execution_status.json'
        if kind=='summary':
            picked.update({f'knowledge_snapshot/{k}':ROOT/'knowledge'/k for k in KFILES})
            picked.update({f'knowledge_snapshot/AGENTS.md':ROOT/'AGENTS.md',f'notebook/{NOTEBOOK}':HERE/NOTEBOOK})
            picked.update({f'source/{p.name}':p for p in HERE.glob('*.py')})
        archive_path=HERE/f'reward_redesign_v31_{stamp}_{kind}.zip'
        prefix='reward_redesign_v31_results/'
        manifest={}
        with zipfile.ZipFile(archive_path,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for rel,p in picked.items():
                data=p.read_bytes()
                manifest[rel]=dict(bytes=len(data),sha256=sha256(data).hexdigest())
                z.writestr(prefix+rel,data)
            z.writestr(prefix+'manifest.json',json.dumps(dict(kind=kind,files=manifest),indent=2))
        with zipfile.ZipFile(archive_path) as z:
            assert z.testzip() is None
            assert all(sha256(z.read(prefix+k)).hexdigest()==x['sha256'] for k,x in manifest.items())
        paths[kind]=archive_path.name
    return paths
