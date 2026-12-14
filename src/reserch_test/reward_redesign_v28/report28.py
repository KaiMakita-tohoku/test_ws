from datetime import datetime
from hashlib import file_digest
from zipfile import ZIP_DEFLATED,ZipFile

from diagnostics28 import *


def read_if(path):
    return json.loads(path.read_text()) if path.is_file() else None


def render():
    results={}
    lines=['# v28 CPU検証','',
           '同一の新規Actor、gSDE 4 step、V22-D外発的報酬、既存C2制御。'
           '主比較はSafety Filterなし、Z2をB/Cに共通化した。','',
           '| 条件 | 評価件数 | 違反 | 車体衝突 | 範囲外 | 30 cm後0.5秒安全 | 1,000遷移当たり | 正常進入 | 移動把持 | 速度 m/s | 停止率 | Z2セル |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for kind in CONDITIONS:
        local=OUT/'cpu_matched'/kind
        training=read_if(local/'summary_4096.json')
        post=read_if(local/'post_coverage.json')
        results[kind]=dict(training=training,post=post)
        if post is None:
            continue
        row=post['metrics']
        safe=row['safe_windows']['0.3']['windows']['0.5'].get('safe',0)
        freq=1000*safe/row['steps']
        row['safe_0p5_per_1000']=freq
        row['entry_per_1000']=1000*row['entry']/row['steps']
        row['grasp_per_1000']=1000*row['grasp']/row['steps']
        row['collision']=row['reasons'].get('body_collision',0)
        row['oob']=row['reasons'].get('out_of_bounds',0)
        lines.append(f'| {kind} | {row["n"]} | {row["unsafe"]} | {row["collision"]} | {row["oob"]} |'
                     f' {safe} | {freq:.3f} | {row["entry"]} | {row["grasp"]} | {row["mean_speed"]:.3f} |'
                     f' {row["stopped"]:.1%} | {post["coverage"]["occupied"]} |')
    save('cpu_training_comparison.json',results)
    status=dict(cpu_complete=[k for k,x in results.items() if x['training']],
        evaluation_complete=[k for k,x in results.items() if x['post']],
        gpu_started=(OUT/'gpu').exists(),cuda_visible=torch.cuda.is_available(),
        optuna_run=False,optional_16384=False,v28_D_run=False)
    save('execution_status.json',status)
    lines.extend(['','評価は4,096遷移の1回の更新後、共通の未使用20 seedで確率的に実行した。'
                  '訓練時の訪問セルは初回更新前、評価時の訪問セルは更新後。セル数は評価遷移数にも依存する。',
                  '初回パイロットでは5ヘッドモデルの構築が乱数を消費した。修正版では構築前後で基準乱数状態を復元し、'
                  '比較は修正版のみで行った。パイロット出力は本集計に含めない。',
                  '固定軌跡の探索報酬はハッキングの誘因を調べる診断で、学習方策によるハッキングの確認ではない。'])
    (HERE/'reports'/'cpu_validation.md').write_text('\n'.join(lines)+'\n')
    return results


def recommend():
    results=render()
    msg=('GPU比較は保留。Bの固定軌跡では範囲外終了やアーム往復に大きな新規性が蓄積した。'
         '終端除外を使っても、危険な終端に至る前の訪問に報酬が残る。'
         'CはGPU候補の確定に必要な再現性がまだ不足している。')
    path=OUT/'gpu_recommendation.md'
    path.write_text('# GPU比較の判断\n\n'+msg+'\n')
    return save('gpu_decision.json',dict(recommended=False,reason=msg,gpu_candidates=['A','B','C'],
         budget_per_condition=65536,conditions_completed=[x for x,v in results.items() if v['post']]))


def export(stamp=None):
    render()
    root=next(p for p in HERE.parents if (p/'knowledge').is_dir())
    groups={'summary':{},'full_logs':{},'models_videos':{}}
    for p in HERE.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts or p.name.startswith('reward_redesign_v28_'):
            continue
        name=p.relative_to(HERE).as_posix()
        # Preserve pilot files on disk while sharing the corrected comparison.
        if name.startswith('results/cpu/'):
            continue
        group='full_logs' if p.suffix=='.npz' else 'models_videos' if p.suffix in ('.zip','.rng','.pt','.mp4') else 'summary'
        groups[group][name]=p
    for name in ('AGENTS.md','knowledge/index.md','knowledge/tasks/current.md','knowledge/tasks/v28.md',
                 'knowledge/evidence/experiments/v28.md','knowledge/evidence/experiments/v27.md',
                 'knowledge/implementation/reward.md','knowledge/implementation/ppo.md'):
        path=root/name
        if path.exists():
            groups['summary']['knowledge_snapshot/'+name]=path
    status={}
    stamp=stamp or datetime.now().strftime('%Y%m%d_%H%M%S')
    for group,members in groups.items():
        manifest=[]
        archive=HERE/f'reward_redesign_v28_{stamp}_{group}.zip'
        with ZipFile(archive,'w',ZIP_DEFLATED,compresslevel=4) as out:
            for name,p in sorted(members.items()):
                out.write(p,name)
                with p.open('rb') as f:
                    digest=file_digest(f,'sha256').hexdigest()
                manifest.append(dict(path=name,sha256=digest,bytes=p.stat().st_size))
            out.writestr('manifest.json',json.dumps(manifest,indent=2))
        with ZipFile(archive) as check:
            assert check.testzip() is None
            for row in manifest:
                with check.open(row['path']) as f:
                    assert file_digest(f,'sha256').hexdigest()==row['sha256']
        status[group]=str(archive)
    return save('archive_manifest.json',status)


def gpu(approved,device='cuda:0'):
    if not approved or not device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('Explicit approval and a CUDA device are required')
    decision=read_if(OUT/'gpu_decision.json')
    if not decision or not decision.get('recommended'):
        raise RuntimeError('CPU validation has not recommended GPU comparison')
    for kind in CONDITIONS:
        train(kind,'reference',device,65536,'gpu')


def plots(results):
    import matplotlib.pyplot as plt
    folder=OUT/'figures'
    folder.mkdir(exist_ok=True)
    keys=[k for k,r in results.items() if r['post']]
    if not keys:
        return
    fig,axes=plt.subplots(1,3,figsize=(10,3.5))
    data=[results[k]['post'] for k in keys]
    axes[0].bar(keys,[x['coverage']['occupied'] for x in data])
    axes[0].set_title('Occupied Z2 cells')
    axes[1].bar(keys,[x['metrics']['reasons'].get('body_collision',0) for x in data])
    axes[1].set_title('Body collisions / 20')
    axes[2].bar(keys,[x['metrics']['mean_speed'] for x in data])
    axes[2].set_title('Mean speed (m/s)')
    fig.suptitle('Shared held-out seeds after one PPO update')
    fig.tight_layout()
    fig.savefig(folder/'post_update.png',dpi=150)
    plt.close(fig)
