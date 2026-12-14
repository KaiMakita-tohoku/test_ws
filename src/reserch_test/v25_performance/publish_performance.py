"""Generate a self-contained performance summary without touching v25 runs."""
import hashlib
import json
from datetime import datetime
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from profile_environment import HERE,OUT,json_out,csv_out,fingerprints
from device_profile import archival_reference


def read(name,default=None):
    file=OUT/name
    return json.loads(file.read_text()) if file.exists() else default


def charts(profile,scaling):
    import matplotlib.pyplot as plt
    folder=OUT/'figures'
    folder.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(9,4))
    names=[x['stage'] for x in profile['top']]
    ax.barh(names[::-1],[x['exclusive_s'] for x in profile['top']][::-1])
    ax.set(xlabel='Exclusive span time (s)',title=f"{profile.get('device','cpu')} V25-C · {profile['lanes']} lanes × {profile['steps']} steps")
    fig.tight_layout()
    fig.savefig(folder/'environment_exclusive.png',dpi=150)
    plt.close(fig)
    if scaling:
        fig,ax=plt.subplots()
        for thread in sorted({r['torch_threads'] for r in scaling}):
            rows=[r for r in scaling if r['torch_threads']==thread]
            ax.plot([r['lanes'] for r in rows],[r['transitions_s'] for r in rows],'o-',label=f'{thread} threads')
        ax.legend()
        ax.set(xlabel='Environment lanes',ylabel='Transitions / s',title='Environment only, median of 3 runs')
        fig.tight_layout()
        fig.savefig(folder/'cpu_scaling.png',dpi=150)
        plt.close(fig)


def publish():
    profile=read('profile.json')
    if not profile:
        raise RuntimeError('Run the environment profile before exporting')
    raw=read('parallel_scaling_details.json',{})
    scaling=raw.get('rows',[])
    numeric=read('numerical_equivalence.json',{'status':'not_run'})
    candidates=read('paired_device.json') or archival_reference()
    best=max(scaling,key=lambda row:row['transitions_s'],default=None)
    reference=next((row for row in scaling if row['lanes']==1 and row['torch_threads']==1),None)
    ratio=best['transitions_s']/reference['transitions_s'] if best and reference else None
    total=profile['timing']['detail']['seconds']
    top=[dict(row,share=row['exclusive_s']/total) for row in profile['top'][:3]]
    current_hashes=fingerprints()
    changes={key:dict(before=digest,after=current_hashes[key]) for key,digest in profile['code_sha256'].items() if current_hashes[key]!=digest}
    checked=not changes
    result=dict(status='preliminary CPU measurement',top_exclusive=top,profile=profile,scaling=scaling,
         best=best,speedup_vs_1_lane_1_thread=ratio,numerical_equivalence=numeric,devices=candidates,
         gpu_ranking='not established' if candidates['status']!='paired' else 'see repeated matched measurements',
         optimized_implementation_speedup=None,v25_sources_unchanged=checked,v25_hash_differences=changes,cuda_environment_profile=read('profile_cuda.json'),
         v25_learning_modified=False,condition='V25-C')
    json_out('performance_summary.json',result)
    choices=[
        ('C2制約検証','試行軌道ごとの拘束上限・許容範囲・区間分割を調べる。現在の合否と照合してから、固定幾何・区間係数の再利用と反復のバッチ化を検討する。'),
        ('区間境界計算','Bernstein等の区間係数計算を先にプロファイルし、候補の開始・終了時刻や次数が同じ場合の共通部分を取り出す。境界誤差が認証結果を変えないことを確認する。'),
        ('軌道多項式評価','C2認証中の多数評価、軌道前進の評価、FK状態読出しを分離し、同一入力の小配列割当や重複評価を削減できるか検証する。Numbaはwarmupと変換コスト込みで測る。'),
    ]
    (OUT/'optimization_candidates.md').write_text('# 高速化候補\n\n'+
        '\n'.join(f'- **{name}**。{body}' for name,body in choices)+
        '\n\n次点はinfo生成、動的リスク。個別環境のマルチプロセス化はC2 CPU支配を別PCで再現した後に、IPC・バッチ処理の損失を含めて検討。独立実装を作る場合は同一seed・行動の許容誤差を事前に登録し、終了と接触も含む固定ケースで一致を確認する。今回は高速化実装を加えていない。\n')
    scaling_lines='\n'.join(f"| {r['lanes']} | {r['torch_threads']} | {r['repeats']} | {r['transitions_s']:.2f} |"
                            for r in scaling)
    t=profile['timing']
    lines=[
      '# v25 環境計算性能',
      '',
      f"代表V25-C、{profile.get('device','cpu')} {profile['lanes']}環境、{profile['steps']}制御ステップ、ウォームアップ1。保存済みGPU初回のクリップ後行動列、seed 42。短い予備計測。現在の学習設定は維持。", '',
      '| 順位 | 対象 | 呼び出し回数 | 排他秒 | 包含秒 | 排他割合 |', '|---:|---|---:|---:|---:|---:|',
      *[f"| {i} | {r['stage']} | {r['calls']} | {r['exclusive_s']:.4f} | {r['inclusive_s']:.4f} | {r['share']:.1%} |" for i,r in enumerate(top,1)], '',
      f"詳細ラップ {t['detail']['seconds']:.3f}秒、粗いラップ {t['coarse']['seconds']:.3f}秒、無計装 {t['unprofiled']['seconds']:.3f}秒、cProfile {round(t.get('cProfile',{}).get('seconds',0),3) if 'cProfile' in t else '未計測'}。実行ごとの負荷差を含むため差を計装の純費用として解釈しない。排他時間は計装子区間を差し引いた集計。cProfileの関数別結果は別CSV。ログはこの計測ではinfo生成までで、学習ログのファイル書き込みを含まない。", '',
      '## 実行方式',
      '単一プロセスのVecEnv。step_asyncは指令をキューし、step_waitで処理する。台車・衝突・センサはTorchテンソルのバッチ演算。角度指令のアーム処理はCPUでレーンごとのループ。CUDAでは条件により認証のバッチ経路もある。並列環境間のプロセス間通信は使用していない。', '',
      f"ホスト可視 {profile['hardware']['physical']}物理/{profile['hardware']['logical']}論理コア、affinity {profile['hardware']['affinity']}。詳細計測ではプロセスCPU時間 {t['detail']['process_cpu_seconds']:.2f}秒 / {t['detail']['seconds']:.2f}秒、約1コア相当。RSS {t['detail']['rss_bytes']/2**20:.0f} MiB。システム全体のコア別利用率、コンテキストスイッチ、可視cgroup quota、スレッド設定はJSON。CPUスレッドのライブラリ別実効値の未取得分は設定値と区別。", '',
      '## 環境単体のスケーリング', '',
      '| 環境数 | Torch演算スレッド | 反復 | 遷移/s（中央値） |', '|---:|---:|---:|---:|',scaling_lines,'',
      f'1環境・1スレッドとの最大比は {ratio:.2f}倍。計測範囲内の環境バッチ・スレッド構成の差。' if ratio is not None else '比較倍率は未計測。','',
      '## CPU/CUDAの対照', '',
      'この場ではCUDAを利用できず、64×64の同条件比較は未実施。device_comparison.csvに過去の参考値と未計測状態を分けて記載。Notebookの同条件比較は既存benchmark_device25.pyを使用し、同一Checkpointと64×64で主計測と同期内訳を分離する。固定観測・固定行動の演算単体も別計測。GPU側の支配工程と速度順位は保留。', '',
      '## 等価性と未計測',
      f"計測ラップ有無の固定行動列比較は {numeric['status']}。観測・報酬・姿勢・関節位置/速度/加速度・EE・LiDAR・IR・把持・終了結果を照合。終了イベント {numeric.get('termination_events')} 件、終了ケースの網羅検証は未実施。プローブで測定中のIK・静的クリアランス・resetなど未発火の処理はCSVに測定値なし。GPU環境移植、学習比較、最適化版の速度倍率は未実施。既存v25の主要ファイルハッシュ照合 {checked}。", '',
      f"スナップショット差分 {', '.join(changes) or 'なし'}。性能調査はv25側のファイルや学習出力へ書き込まない。外部の変更は復元せず、観測した差分だけ記録する。", '',
      '次の実装順は [optimization_candidates.md](optimization_candidates.md)。まずGPUの本条件で支配工程が再現されるか確かめ、再現した箇所を独立実装で最適化する。',
    ]
    (OUT/'performance_report.md').write_text('\n'.join(lines)+'\n')
    charts(profile,scaling)
    dest=HERE/f'v25_performance_{datetime.now():%Y%m%d_%H%M%S}_summary.zip'
    files=[p for p in OUT.rglob('*') if p.is_file() and p.suffix in ('.md','.csv','.json','.png')]
    files+=list(HERE.glob('*.ipynb'))+list(HERE.glob('*.py'))
    manifest=[]
    with ZipFile(dest,'x',ZIP_DEFLATED) as z:
        for p in files:
            name=str(p.relative_to(HERE))
            z.write(p,name)
            manifest.append(dict(path=name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    with ZipFile(dest) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(x['path'])).hexdigest()==x['sha256'] for x in manifest)
    return str(dest)
