from statistics import median
import csv
import json

from workflow import OUT, save, table


def read_json(name, default):
    path = OUT / name
    return json.loads(path.read_text()) if path.exists() else default


def read_table(name):
    path = OUT / name
    if not path.exists():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def summarize():
    import matplotlib.pyplot as plt
    def median_by_variant(name, field):
        rows = read_table(name)
        return {variant: median(float(r[field]) for r in rows if r.get('variant')==variant)
                for variant in dict.fromkeys(r['variant'] for r in rows if r.get('variant') and r.get(field))}
    results = dict(
        kernels=median_by_variant('kernel_benchmark.csv','batch_seconds'),
        certification=median_by_variant('certificate_benchmark.csv','seconds'),
        environment=median_by_variant('environment_benchmark.csv','seconds'),
        ppo=median_by_variant('ppo_benchmark.csv','seconds'),
        mixed_candidate_work=median_by_variant('candidate_comparison_timing.csv','seconds'),
    )
    ratios = {key: {name: times['P0']/value for name,value in times.items()} if 'P0' in times else {}
              for key,times in results.items()}
    numeric = read_json('numerical_equivalence.json',{})
    regression = read_json('regression_results.json',{})
    audit = read_json('reference_audit.json',{})
    legacy = read_json('legacy_regression.json',{})
    output = dict(results_seconds=results,speedup_over_baseline=ratios,numerical_equivalence=numeric,
                  regression=regression,legacy_regression=legacy,resources=audit.get('resources'),
                  cuda=audit.get('cuda'),device_comparison=read_table('device_comparison.csv'),
                  ppo_equivalence=read_json('ppo_equivalence.json',{}),
                  fixed_ppo_update=read_json('fixed_ppo_update.json',{}),
                  edge_polynomials=read_json('edge_polynomials.json',{}),
                  integration_status='experimental only')
    stages = ['区間境界カーネル（64件）','連続区間の認証全体','数値検証の混合処理','環境全体（64環境）','PPO込み']
    order = ['kernels','certification','mixed_candidate_work','environment','ppo']
    lines = ['# v25 C2性能比較','', 'V25-C、CPU、seed 42。各測定範囲のP0に対する速度比。','',
             '| 測定範囲 | P1 | P2 | P3 |','|---|---:|---:|---:|']
    for stage, key in zip(stages, order):
        values = [f'{ratios[key][name]:.3f}倍' if name in ratios[key] else '未計測' for name in ('P1','P2','P3')]
        lines.append('| '+' | '.join([stage,*values])+' |')
    core_usage = read_table('environment_benchmark.csv')
    cpu_load = {}
    for name in ('P0','P1','P2'):
        measurements = [row for row in core_usage if row.get('device')=='cpu' and row.get('variant')==name]
        if measurements:
            cpu_load[name] = dict(average_occupied_cores=median(float(r['process_cpu_seconds'])/float(r['seconds'])
                   for r in measurements),threads_after_step=median(int(r['threads']) for r in measurements),
                   rss_bytes=median(int(r['rss_bytes']) for r in measurements))
    output['cpu_usage'] = cpu_load
    cold = numeric.get('jit_cold_seconds')
    if cold and results['kernels'].get('P2') is not None:
        serial_setup = cold[0]+cold[1]+cold[3]
        output['first_use_seconds'] = dict(P2_kernels=serial_setup,
            P2_setup_plus_sample_64_bounds_batch=serial_setup+results['kernels']['P2'],
            P3_extra_parallel_kernel=cold[2])
    save('optimization_summary.json',output)
    lines.extend(['',
        '区間境界は64件、Numba 1スレッドの比較。環境全体は64環境で同一の2制御ステップを'
        '各5回実行した中央値。計測中に別のCPU検証も実行されていた。',
        'P3のレーン並列化は区間境界に適用した。P0〜P2は元の根計算、連続区間の安全制約、'
        '候補探索とfallbackを使用する。','',
        '## 同等性と回帰','',
        f'連続量を{numeric.get("candidates","未計測")}候補で比較し、認証判定を'
        f'{numeric.get("certifications","未計測")}候補で確認した。'
        f'不一致は{len(numeric["mismatches"]) if numeric else "未計測"}件。'
        f'最大絶対差は{max(numeric.get("max_abs_error",{}).values(),default="未計測")}。',
    ])
    for name,row in regression.get('variants',{}).items():
        events = ', '.join(f'{reason} {count}件' for reason,count in row['termination_events'].items())
        lines.append(f'- {name}は{events}。認証済み軌道継続{row.get("continuing_certified_plan_steps","未計測")}ステップ。'
                     f'比較項目の不一致は{sum(row["mismatches"].values()) if name!="P0" else "基準"}。')
    if regression.get('unverified_events'):
        lines.append(f'- 未検証イベントは{", ".join(regression["unverified_events"])}。')
    fixed = output['fixed_ppo_update'].get('max_abs_error','未計測')
    lines.extend(['',f'既存回帰テストは{legacy.get("legacy_tests","未計測")}件。'
        f'固定rolloutのPPO更新後テンソルの最大絶対差は{fixed}。'
        'この試験では環境を実行しないため、更新単体の時間差はC2短縮に算入しない。',
        '', '## 計算環境',''])
    for name,row in cpu_load.items():
        lines.append(f'- {name}の環境処理はプロセスCPU約{row["average_occupied_cores"]:.2f}コア、'
                     f'RSS {row["rss_bytes"]/2**20:.0f} MiB、OSスレッド{row["threads_after_step"]:.0f}本。')
    cold = numeric.get('jit_cold_seconds')
    if cold:
        lines.extend(['',f'JIT初回呼び出しは多項式評価 {cold[0]:.2f}秒、区間境界 {cold[1]:.2f}秒、'
            f'並列区間境界 {cold[2]:.2f}秒、区間係数 {cold[3]:.2f}秒。定常計測から除外した。',
            f'P2の3カーネルの初回呼び出し合計は{cold[0]+cold[1]+cold[3]:.2f}秒。'])
    lines.extend(['',f'CUDA利用可否は{audit.get("cuda","未確認")}。CUDAの比較はdevice_comparison.csvを参照。',
        '', '## v25 Notebookの履歴','',
        '最新保存ZIPと現行Notebookの差は最後のセル出力と実行カウント。さらに古いZIPにはソース差分がある。'
        'セルごとの差はreference_audit.jsonを参照。'])
    (OUT/'optimization_report.md').write_text('\n'.join(lines)+'\n')
    if not output['device_comparison']:
        table('device_comparison.csv',[dict(status='unmeasured',reason='No paired CUDA run')])
    if not read_table('ppo_benchmark.csv'):
        table('ppo_benchmark.csv',[dict(status='unmeasured',reason='No paired production-size rollout result')])
    available = {key: value for key,value in ratios.items() if value}
    if available:
        plt.figure(figsize=(7,4))
        for key, values in available.items():
            plt.plot(list(values),list(values.values()),marker='o',label=key)
        plt.axhline(1, color='gray', linewidth=1)
        plt.yscale('log')
        plt.ylabel('Speedup vs. P0 (log scale)')
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT/'figures/speedup.png',dpi=140)
        plt.close()
    return output
