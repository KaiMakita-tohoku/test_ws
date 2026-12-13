"""Refresh reports from the run tree, then archive and verify a snapshot."""
import csv
import hashlib
import json
import sqlite3
import zipfile
from contextlib import closing
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from runner23 import HERE, OLD, CONDITIONS, BASE, SPEC, DEFAULT_CRITIC, DEFAULT_NORMALIZER, DEFAULT_SURGERY, read, write

ROOT=HERE/'runs'

def configs():
    config=dict(reward=SPEC,weights=BASE['weights'],gamma=.995,gae_lambda=.95,
                actor_lr=.0001,actor_epochs=3,batch=64,n=64,steps=64,sde=4,seed=42,duration=45)
    choices={}
    for condition in CONDITIONS:
        choices[condition]=dict(config,condition=condition,critic=None if condition=='V23-A' else DEFAULT_CRITIC,
           normalization=BASE['mixing'] if condition in ('V23-A','V23-B') else DEFAULT_NORMALIZER,
           projection=DEFAULT_SURGERY if condition=='V23-D' else dict(mode='sum'))
        write(ROOT/'configs'/f'{condition}.json',choices[condition])
    write(ROOT/'optuna/selected_parameters.json',choices)
    return choices

def reports():
    settings=configs()
    status={}
    episodes=[]
    for suite in ('cpu','gpu','extended'):
        status[suite]={}
        for condition in CONDITIONS:
            folder=ROOT/suite/condition
            evaluations={}
            for path in sorted(folder.glob('evaluation_*.json')):
                counts={}
                for mode,rows in read(path).items():
                    counts[mode]=dict(episodes=len(rows),success=sum(x['success'] for x in rows),
                                      unsafe=sum(x['unsafe'] for x in rows),grasp=sum(x['valid_moving_grasp'] for x in rows))
                    episodes.extend(dict(x,suite=suite,condition=condition,mode=mode,step=int(path.stem.split('_')[-1])) for x in rows)
                evaluations[path.stem]=counts
            checkpoint=folder/'latest.json'
            complete=folder/'complete.json'
            latest=read(checkpoint) if checkpoint.exists() else {}
            result=read(complete) if complete.exists() else {}
            status[suite][condition]=dict(state='completed' if result and max(latest.get('steps',0),result['steps'])==result['steps']
                   else 'in_progress' if latest else 'not_run',steps=latest.get('steps',result.get('steps',0)),
                   seconds=result.get('seconds'),evaluations=evaluations,settings=read(folder/'config.json') if (folder/'config.json').exists() else None)
    write(ROOT/'execution_status.json',status)
    write(ROOT/'experiment_config.json',settings)
    write(ROOT/'evaluation/summary.json',{'by_suite':status,'episodes':episodes})
    if episodes:
        with (ROOT/'evaluation/comparison.csv').open('w',newline='') as stream:
            fields=['suite','condition','mode','step','seed','ee_min','mean_base_speed','stop_fraction','unsafe','valid_moving_grasp','success']
            writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
            writer.writeheader()
            writer.writerows(episodes)
    def saved(name,default=None):
        p=ROOT/name
        return read(p) if p.exists() else default
    audit=saved('v22_audit.json',{})
    fixed=saved('fixed_critic.json',{})
    actor=saved('fixed_actor.json',{})
    valid=saved('validation.json',{})
    optuna={key:saved(f'optuna/{key}_trials.json',{}) for key in 'KNG'}
    study_text=' / '.join(f"{k} {sum(t['state']=='COMPLETE' for t in v.get('trials',[]))}完了" for k,v in optuna.items())
    validation='\n'.join(f'- {x}' for x in valid.get('checks',[]))
    fixed_table='\n'.join('| '+k+' | '+ ' | '.join(f'{x:.4f}' for x in x['valid']['rmse'])+' |'
                          for k,x in fixed.get('mixed',{}).items())
    cpu='\n'.join(f"- {k} {v['state']}, {v['steps']:,}遷移, {v['seconds']}秒"
                  for k,v in status['cpu'].items())
    gpu='\n'.join(f"- {k} {v['state']}, {v['steps']:,}遷移, 所要秒 {v['seconds']}, 評価 {json.dumps(v['evaluations'],ensure_ascii=False)}"
                  for k,v in status['gpu'].items())
    out={
      'executive_summary':f'全条件でV22-D報酬を固定し、再現対照、Critic安定化、Head正規化、勾配射影を順に比較する。CPU実行状態\n\n{cpu}\n\nGPU実行状態\n\n{gpu}',
      'design_specification':'Aはv22既存更新。B〜DではActorを3 epoch更新し、収集時GAEを固定したままCriticを独立更新する。C/DはHead別統計を使う。DのPCGradは混合Advantageのclippingを共有し、Actorに限り適用する。暫定設定の完全な値はconfigsを参照。',
      'v22_audit':'各条件で保存された16 rolloutを再計算。'+'\n\n'+'\n'.join(f"- {k} EE {v['ee_min']:.6f} m、速度 {v['velocity']:.6f} m/s、安全性違反 {v['unsafe']}/{v['episodes']}" for k,v in audit.items()),
      'critic_audit':'v22はFlatten、Actor/Critic別の64×64 tanh MLP（直交初期化）、4出力でCriticのMLPを共有。最終層は1 Headあたり65パラメータ。共通Adam（1e-4、eps 1e-5）、4つのMSE平均×0.5、共有勾配クリップ0.5。Head別勾配ノルムの旧値はActor側の256点一次近似とCritic出力層で別々。旧EVは更新前・収集rollout上のGAE Return。対応する更新後CheckpointをCPUで再評価した。V22-Dの更新前→後の全16 rolloutのEV中央値はApproach 0.00120→0.00209、Safety/Time −0.00307→−0.00031。最終Grasp/TransportのReturn分散は2.50e-6 / 3.66e-6で、RMSEは0.00400 / 0.00458。負のEVは小さな分母にも拡大された。Dの各rolloutで保存されたミニバッチ合算勾配平均は1.79〜6.65（クリップ閾値0.5）。因果の切り分けはv23比較で行う。全64 rolloutのRMSE、MAE、分散、分位点と保存ログをv22_audit.jsonに収録。各グループの旧クリップ率や未使用データのEVは原ログでは取得不能。',
      'critic_fixed_data_report':'48環境レーンで学習、未使用16レーンで検証。複数方策のReturnを混ぜた診断。K0/K1ではCritic単体なので共通クリップの実学習差を再現しない。K4の中心化されたMSEは平均項が差分で相殺される。PopArtは最終層を補正して実スケールの予測を保ち、Adamの一次・二次モーメントを変換した。診断モデルは本学習に移さない。W2の別診断では実把持の3レーンのうち1レーンを保持した。ゼロtailの部分リターンで、K7はTransportの検証RMSEを0.1624から0.0561へ改善し、Graspは1.6890から1.7039へ悪化した。独立した把持例の数が少なく一般化には不十分。\n\n| 候補 | Approach RMSE | Grasp | Transport | Safety/Time |\n|---|---:|---:|---:|---:|\n'+fixed_table,
      'critic_optuna_report':'Kは未使用レーンRMSEと計算時間、N/Gは固定Actor一回更新後の接近・違反行動log-prob変化を評価。Trialごとの詳細とPareto番号はoptunaに保存。固定軌跡上のスコアから安全性改善を判定しない。 '+study_text,
      'head_normalization_report':'C/Dは標準偏差下限 [.10,.50,.50,.25]、クリップ [5,3,3,5]、係数1、Grasp/Transportには独立イベントを含むエピソードの履歴と予測誤差による信頼度を使用する。既存方式に加え下限のみ、イベント、Critic、複合を比較した。',
      'gradient_diagnostics':'PPOの共通clippingから成分勾配を分解し、射影無しで加算一致を試験。通常設定CPUのDでは192ミニバッチ中191で射影が働き、Approach成分の変更ノルム比の平均は0.218、射影後勾配の降下方向とAdam更新の平均余弦は0.086。物理的安全性は評価1 seedから推定しない。seed固定PCGrad、Safety/Time優先、CAGrad、ノルム調整を固定rolloutで比較。5分割はSafetyとTime/Otherにゼロ基準の割引TD列を使う補助診断で主比較には混ぜない。',
      'fixed_rollout_actor_test':f'V22-Dの{len(actor)} rolloutと対応する更新前Checkpointを使用した一回更新。サンプルへ希少イベントを追加したため、経験全体での平均を推定するものではない。',
      'validation_report':f"既存回帰 {valid.get('legacy_tests','未実施')}件。報酬再集計 {valid.get('archive_steps','未実施')}件、最大誤差 {valid.get('reward_max_error','未実施')}。\n\n{validation}",
      'gpu_training_report':gpu,
      'final_evaluation_report':f'集計した評価エピソード {len(episodes)} 件。条件、時点、評価方式、seedをevaluation/summary.jsonとCSVに記録した。\n\n{gpu}',
      'limitations':'固定rolloutは診断用。単一学習seed、別初期状態での希少イベントへの一般化、希少経験の維持、実CUDA性能および物理的安全性の改善は別に確認が必要。Checkpoint再開時は環境をresetする。',
    }
    folder=ROOT/'reports'
    folder.mkdir(exist_ok=True)
    for name,body in out.items():
        (folder/f'{name}.md').write_text('# '+name.replace('_',' ')+'\n\n'+body+'\n')
    assert all(f"{k} {v['state']}, {v['steps']:,}遷移" in (folder/'gpu_training_report.md').read_text()
               for k,v in status['gpu'].items())
    return status

def plots():
    import matplotlib.pyplot as plt
    data=read(ROOT/'v22_audit.json')
    folder=ROOT/'figures'
    folder.mkdir(exist_ok=True)
    for key in ('rmse','ev','return_var'):
        fig,axes=plt.subplots(2,2,figsize=(10,6),sharex=True)
        for name in ('V22-B','V22-C','V22-D'):
            runs=data[name]['rollouts']
            for i,ax in enumerate(axes.flat):
                ax.plot([x['steps'] for x in runs],[x['accuracy'][key][i] for x in runs],label=name)
                ax.set_title(('Approach','Grasp','Transport','Safety/Time')[i])
                ax.set_xlabel('Transitions (4096 per rollout)')
                ax.set_ylabel(key)
        axes.flat[0].legend()
        fig.tight_layout()
        fig.savefig(folder/f'v22_{key}.png')
        plt.close(fig)
    write(folder/'source.json',data)
    from plots23 import training_figures
    training_figures(ROOT)

def archive(kind='summary'):
    if kind not in ('summary','full_logs','models_videos'):
        raise ValueError(kind)
    from events23 import summarize_events
    for suite in ('cpu','gpu','extended'):
        summarize_events(ROOT/suite)
    status=reports()
    now=datetime.now().astimezone()
    dest=HERE/f'reward_redesign_v23_{now:%Y%m%d_%H%M%S}_{kind}.zip'
    from experiment import hardware
    write(ROOT/'environment_info.json',hardware())
    paths={f'source/{p.name}':p for p in HERE.glob('*.py')}
    paths.update({f'notebook/{p.name}':p for p in HERE.glob('*.ipynb')})
    paths['README.md']=HERE/'README.md'
    v21=OLD.parent/'reward_redesign_v21'
    for filename in ('learning.py','runtime.py','reward.py','common.py','notebook_workflow.py','vendor/v20_runtime.json.gz',
                     'configs/baseline.json','configs/default.json','configs/stage2_initial.json'):
        candidate=v21/filename
        if candidate.exists():
            paths[f'source/v21/{filename}']=candidate
    for filename in ('core.py','experiment.py','rewards22.py','evaluation22.py','provenance.py'):
        paths[f'source/v22/{filename}']=OLD/filename
    for name in ('runs/optuna/selected_reward.json','runs/gpu/V22-D/config.json'):
        paths[f'source/v22/{name}']=OLD/name
    omitted=[]
    for p in ROOT.rglob('*'):
        if not p.is_file() or p.suffix in ('.tmp','.log') or p.name.endswith(('-wal','-shm','-journal')):
            continue
        rel=p.relative_to(ROOT)
        scope='models_videos' if p.suffix in ('.zip','.rng','.mp4') else 'full_logs' if p.suffix=='.npz' or 'evaluation_traces' in rel.parts else 'summary'
        if kind==scope:
            paths[rel.as_posix()]=p
        else:
            omitted.append(rel.as_posix())
    with TemporaryDirectory() as temporary:
        for name,path in list(paths.items()):
            if path.suffix in ('.sqlite3','.db'):
                snapshot=Path(temporary)/path.name
                with closing(sqlite3.connect(f'file:{path.resolve()}?mode=ro',uri=True)) as src, closing(sqlite3.connect(snapshot)) as target:
                    src.backup(target)
                    assert target.execute('PRAGMA integrity_check').fetchone()==('ok',)
                paths[name]=snapshot
        entries=[]
        with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as out:
            prefix='reward_redesign_v23_results/'
            for name,path in sorted(paths.items()):
                parts=Path(name).parts
                condition=next((c for c in CONDITIONS if c in parts),None)
                run=status.get(parts[0],{}).get(condition,{})
                with path.open('rb') as stream:
                    digest=hashlib.file_digest(stream,'sha256').hexdigest()
                out.write(path,prefix+name)
                entries.append(dict(path=name,size=path.stat().st_size,sha256=digest,format=path.suffix,
                    condition=condition,transitions=[0,run['steps']] if run else None,
                    evaluation_seeds=(run.get('settings') or {}).get('evaluation_seeds') if 'evaluation' in name else None,
                    description=Path(name).stem,complete=True))
            out.writestr(prefix+'manifest.json',json.dumps(dict(kind=kind,entries=entries,omitted=omitted,
                        omitted_location=str(ROOT),generated_at=now.isoformat()),indent=2))
        with zipfile.ZipFile(dest) as verification:
            assert verification.testzip() is None
            for e in entries:
                with verification.open(prefix+e['path']) as stream:
                    assert hashlib.file_digest(stream,'sha256').hexdigest()==e['sha256']
    return dict(path=str(dest),size=dest.stat().st_size,files=len(entries))
