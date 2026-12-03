"""Build the standalone v2 without changing the v1 notebook or experiment files."""
import ast,copy,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DESTINATION=ROOT.parent/'planar_grasp_colab_single_ppo_curriculum_v2.ipynb'

def read_sources():
    sources={};packages=[]
    for p in sorted((ROOT/'src').rglob('*.py')):
        name='.'.join(p.relative_to(ROOT/'src').with_suffix('').parts)
        if name.endswith('.__init__'):name=name[:-9];packages.append(name)
        sources[name]=p.read_text()
    return sources,packages

def build():
    template=ROOT/'baseline/planar_grasp_colab_single_ppo_curriculum.ipynb'
    n=json.loads(template.read_text());archive=json.loads((ROOT/'baseline/archive.json').read_text())
    archive['baseline_sources']={k.replace('single_pickplace','baseline_pickplace'):v.replace('single_pickplace','baseline_pickplace') for k,v in archive['sources'].items()}
    archive['baseline_packages']=[k.replace('single_pickplace','baseline_pickplace') for k in archive['packages']]
    archive['sources'],archive['packages']=read_sources();archive['loader']=(ROOT/'tools/loader.py').read_text()
    # Portable validation tests use embedded numeric assets, never local paths.
    tests=(ROOT/'tests/test_v2.py').read_text()
    tests=tests.replace("ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))",'ROOT=None')
    tests=tests.replace("json.loads((ROOT/'configs/default_config.json').read_text())",repr(json.loads((ROOT/'configs/default_config.json').read_text())))
    tests=tests.replace("json.loads((ROOT/'configs/reference_samples.json').read_text())",repr(json.loads((ROOT/'configs/reference_samples.json').read_text())))
    archive['sources']['single_pickplace.validation_tests']=tests
    for cell in n['cells']:
        s=''.join(cell['source'])
        if cell['cell_type']=='code' and s.startswith('ARCHIVE=json.loads'):
            s="ARCHIVE=json.loads("+repr(json.dumps(archive,ensure_ascii=False))+")\n"+s[s.index('_loader='):]
            anchor="BUNDLE_LOADER=_loader['NotebookBundleLoader'](ARCHIVE['sources'],ARCHIVE['packages']).install()\n"
            reset="if not BUNDLE_LOADER.install_report['reused']:\n    globals().update({key:None for key in ('CONFIG','PHASES','MODEL','REPORT','TRAIN_BANK','VALIDATION_BANK','OPTUNA_REPORT','OPTUNA_CONFIRMATION')})\n"
            s=s.replace(anchor,anchor+reset,1)
        elif cell['cell_type']=='code' and 'RUN_TRAINING=' in s:
            tree=ast.parse(s)
            for node in sorted(tree.body,key=lambda x:x.lineno,reverse=True):
                if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id.startswith('RUN_') for t in node.targets):
                    lines=s.splitlines(True);lines[node.lineno-1:node.end_lineno]=[ast.unparse(ast.fix_missing_locations(ast.Assign(targets=node.targets,value=ast.Constant(False)))).replace(' = ','=')+'\n'];s=''.join(lines)
            s=s.replace("'single_ppo_curriculum_'","'single_ppo_curriculum_v2_'")
            s += '\nRUN_V2_TESTS=False\nRUN_SHORT_TRAINING=False\nRUN_BENCHMARK=False\nCONFIRMATION_SEEDS=list(range(100000,100100))\nENVIRONMENT_OPTIONS=dict(max_bank=128,reset_attempts=8,relocate_attempts=32,bank_config=dict(probabilities=(.25,.5,.25)),reset_warning_rate=.1,reset_stop_rate=.8,reset_stop_windows=3)\n'
        if cell['cell_type']=='code':cell['execution_count']=None;cell['outputs']=[]
        # Remove outdated fixed-64 evaluation claims only; training stays 64.
        s=s.replace('64台を保ちます','学習64台を保ちます').replace('独立評価も64台','独立評価は最大64台')
        s=s.replace('single_ppo_curriculum.ipynb','single_ppo_curriculum_v2.ipynb')
        if 'if RUN_TRAINING or RUN_MULTI_SEED or RUN_FUNCTIONAL_SMOKE or RUN_OPTUNA' in s:
            s=s.replace(' or RUN_PPO_STABILITY:', ' or RUN_PPO_STABILITY or RUN_SHORT_TRAINING or RUN_V2_TESTS:')
        if "MODEL,REPORT=train(" in s:
            s=s.replace('seed=TRAINING_SEEDS[0],device=DEVICE,robots=NUM_ROBOTS,','seed=TRAINING_SEEDS[0],device=DEVICE,robots=NUM_ROBOTS,confirmation_seeds=CONFIRMATION_SEEDS,environment_options=ENVIRONMENT_OPTIONS,')
        cell['source']=s.splitlines(True)
    def md(s):return {'cell_type':'markdown','metadata':{},'source':s.splitlines(True)}
    def code(s):return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.splitlines(True)}
    n['cells'].insert(1,md('''## v2: 終了・報酬・初期状態の整合性

元Notebookと実験結果を保持した別版です。単一Actor-Critic・全パラメータ学習・Phase間のOptimizer維持・97観測/5行動・64並列学習を維持します。変更した環境での性能は再評価が必要です。既存checkpointは評価用に読み込めますが、保存時と環境が異なる場合は再評価と明記されます。報酬係数やPPOの既定ハイパーパラメータは変更していません。

終了優先順位は body_collision > finger_penetration > holding_failure > stopped_grasp > out_of_bounds > placement success > pickup_complete > timeout です。同一サブステップで判定し、報酬とPBRS終端補正・累積値・terminal_observationを確定した後に自動リセットします。観測に残り時間を含む有限時間課題のtimeoutはterminated=True、TimeLimit.truncated=Falseです。動画上限は環境終了と別扱いです。

残り時間特徴は `(episode_limit-time)/config.duration` です。Phase1の15秒期限でも終了時に0となり、全Phase共通の秒スケールで正規化します。この点は旧Phase1の観測値からの意味の是正で、旧モデルの同条件再現とは異なります。

B/Cの物理時刻とC2軌道を保持し、搬送・制動・配置時間の楽観的下界が残り時間を超える状態を拒否します。これは障害物回避や到達可能性の十分条件ではありません。評価はseedごとの独立RNG、固定された評価バンク、最大64件のバッチで行い、20seedなら20環境です。終了済み評価環境は更新・自動リセットしません。

通常評価の移行閾値を満たした場合だけ、別の固定100seedで確認してPhaseを移行します。rollout丸めの要求値/実効値、Wilson区間、移行理由、A/B/C別のrollout遷移数を記録します。学習用バンクは固定/履歴Reservoir/最近FIFO、総容量128です。生成失敗時は学習のみ再試行後Aへフォールバックし、評価は失敗を報告して停止します。

保持物体は既存の剛体拘束モデルです。慣性による滑り・脱落や把持力の妥当性を評価する物理モデルではありません。
'''))
    n['cells'] += [md('''## v2機能テスト・短時間学習・計測（個別に任意実行）

設定セルで対象フラグだけをTrueにし、内蔵ソース/CONFIG/バンク生成セルを実行した後、このセルを実行します。既定フラグはすべてFalseです。RUN_SHORT_TRAININGはテスト専用の0.2秒環境・256遷移・2Phaseでモデル継続を確認し、本学習や成功率測定の代用にはしません。RUN_BENCHMARKは修正前後それぞれ64環境・128遷移の実rollout/PPO更新・2seed評価・B/C生成を計測し、さらに通常設定の4制御stepをProfilerへ記録します。初回コンパイルと定常性能を区別してください。
'''),code('''if RUN_V2_TESTS:
    import unittest
    from single_pickplace import validation_tests
    suite=unittest.defaultTestLoader.loadTestsFromModule(validation_tests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():raise AssertionError('v2 tests failed')
if RUN_SHORT_TRAINING:
    from single_pickplace.functional_checks import short_training_check
    print(short_training_check(CONFIG,TRAIN_BANK,OUTPUT/'short_training',DEVICE))
if RUN_BENCHMARK:
    from single_pickplace.performance import profile_steps,benchmark_suite
    BASELINE_LOADER=_loader['NotebookBundleLoader'](ARCHIVE['baseline_sources'],ARCHIVE['baseline_packages']).install()
    before=benchmark_suite(CONFIG,OUTPUT/'benchmark_before',DEVICE,'baseline_pickplace',ARCHIVE['reference_samples'])
    after=benchmark_suite(CONFIG,OUTPUT/'benchmark_after',DEVICE,'single_pickplace',ARCHIVE['reference_samples'])
    dump(OUTPUT/'benchmark_comparison.json',{'before':before,'after':after})
    print({'before':before,'after':after})
    print(profile_steps(CONFIG,OUTPUT/'benchmark_profile',DEVICE))
''')]
    for i,c in enumerate(n['cells']):
        c['id']=f'v2-{i}'
        if c['cell_type']=='code':compile(''.join(c['source']),f'v2_cell_{i}','exec')
    n['metadata']['colab']={'name':DESTINATION.name}
    DESTINATION.write_text(json.dumps(n,ensure_ascii=False,indent=1)+'\n')
    return DESTINATION
if __name__=='__main__':print(build())
