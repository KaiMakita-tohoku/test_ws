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
            s+='\nfrom single_pickplace.experiment_logs import start_experiment,export_results,save_json\nEXPERIMENT_LOGS=start_experiment(OUTPUT)\nprint("ログ保存先:",EXPERIMENT_LOGS.logs)\n'
        elif cell['cell_type']=='code' and 'RUN_TRAINING=' in s:
            tree=ast.parse(s)
            for node in sorted(tree.body,key=lambda x:x.lineno,reverse=True):
                if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id.startswith('RUN_') for t in node.targets):
                    lines=s.splitlines(True);lines[node.lineno-1:node.end_lineno]=[ast.unparse(ast.fix_missing_locations(ast.Assign(targets=node.targets,value=ast.Constant(False)))).replace(' = ','=')+'\n'];s=''.join(lines)
            s=s.replace("'single_ppo_curriculum_'","'single_ppo_curriculum_v2_'")
            s += '\nRUN_V2_TESTS=False\nRUN_SHORT_TRAINING=False\nRUN_MIXED_CURRICULUM_SMOKE=False\nRUN_BENCHMARK=False\nCONFIRMATION_SEEDS=list(range(100000,100100))\nENVIRONMENT_OPTIONS=dict(max_bank=128,reset_attempts=8,relocate_attempts=32,bank_config=dict(probabilities=(.25,.5,.25)),reset_warning_rate=.1,reset_stop_rate=.8,reset_stop_windows=3)\n'
        if cell['cell_type']=='code':cell['execution_count']=None;cell['outputs']=[]
        # Remove outdated fixed-64 evaluation claims only; training stays 64.
        s=s.replace('64台を保ちます','学習64台を保ちます').replace('独立評価も64台','独立評価は最大64台')
        s=s.replace('single_ppo_curriculum.ipynb','single_ppo_curriculum_v2.ipynb')
        if 'if RUN_TRAINING or RUN_MULTI_SEED or RUN_FUNCTIONAL_SMOKE or RUN_OPTUNA' in s:
            s=s.replace(' or RUN_PPO_STABILITY:', ' or RUN_PPO_STABILITY or RUN_SHORT_TRAINING or RUN_V2_TESTS or RUN_MIXED_CURRICULUM_SMOKE:')
        if "MODEL,REPORT=train(" in s:
            s=s.replace('seed=TRAINING_SEEDS[0],device=DEVICE,robots=NUM_ROBOTS,','seed=TRAINING_SEEDS[0],device=DEVICE,robots=NUM_ROBOTS,confirmation_seeds=CONFIRMATION_SEEDS,environment_options=ENVIRONMENT_OPTIONS,')
        if cell['cell_type']=='code' and 'CONFIG=TwistConfig(' in s:
            s+='\nfrom dataclasses import asdict\nsave_json(EXPERIMENT_LOGS.logs/"settings.json",{"config":asdict(CONFIG),"phases":[asdict(p) for p in PHASES],"source_sha256":__import__("hashlib").sha256(json.dumps(ARCHIVE["sources"],sort_keys=True).encode()).hexdigest()})\n'
        if cell['cell_type']=='code' and 'PPO_STABILITY_CONFIG_PATH=' in s:
            s=s.replace("PPO_STABILITY_CONFIG_PATH='auto'  # auto: latest saved training config; None: CONFIG", "PPO_STABILITY_CONFIG_PATH=None  # current v2 CONFIG is fixed; no v1 config/model reuse")
            s+='\nPPO_STABILITY_DIRECTORY=None  # automatically resume latest protocol-matching v2 study\nPPO_STABILITY_SELECTION_SEEDS=list(range(80000,80020))\nPPO_STABILITY_HOLDOUT_SEEDS=list(range(90000,90020))\nRUN_PPO_STABILITY_ANALYSIS=False  # plots/CSV only; never trains\n'
        if cell['cell_type']=='markdown' and s.startswith('## 6.5.'):
            s="""## 6.5. PPO更新安定性比較（任意・長時間）

RUN_PPO_STABILITY=Trueだけを有効にしてください。baseline=(3e-4,10,None)、gentle=(1e-4,3,None)、gentle_kl=(1e-4,3,0.01)、各seed42/142・397312遷移・64環境・rollout_steps=64です。全ケースは新規単一PPOで開始し、v1モデルは使いません。現在のv2 CONFIGと固定状態バンクを使い、報酬・物理・network・元の本学習PHASESは変更しません。既存比較と同じPhase1把持のみ課題です。epoch/learning_rate/target_kl以外のPPO設定は共通です。

同じ学習seedの初期重みhashを検査し、選択用80000～80019、別seed確認90000～90019を全条件で統一します。20件評価は粗く、2学習seedは予備比較です。小さいKL/clipだけで最良とは判断しません。

PPO_STABILITY_DIRECTORY=Noneなら設定・ソース・Torch/SB3版・bank hashが一致する過去のv2 studyを自動選択します。再開時は完了済みcaseのファイルhashを検査してスキップします。途中の学習は環境/rollout/RNGを含む完全復元を保証しないため、旧partialディレクトリを保存してそのcaseだけ同じseedで最初から再実行します。fit完了が検証できる場合だけ、そのv2 checkpointを評価に読み込み、学習せず未完了の別seed評価を行います。

各case完了時にcomparison、raw CSV、8種のPNG/SVG、結果ZIPを更新します。通常のPPO/mixtureログを再利用し、stability_updates.jsonlへ実epoch・完了epoch・部分epoch・KL早期停止・Optimizer step・同期済み収集/更新時間を追加します。SB3のPPO.train計算は変更しません。case中断時もJSONL/途中経過を保存します。

学習をせず再集計する場合はRUN_PPO_STABILITY=False、RUN_PPO_STABILITY_ANALYSIS=Trueにして同じセルを実行します。出力先はPPO_STABILITY_DIRECTORYで指定でき、未指定なら最新のv2 studyを探します。末尾の回収セルは、この過去studyも同じZIPに含めます。Colabローカル領域が消える前にZIP/Driveへ保存してください。Drive自動認証はしません。
"""
        if cell['cell_type']=='code' and s.startswith('PPO_STABILITY_REPORT=None'):
            s="""PPO_STABILITY_REPORT=None
if RUN_PPO_STABILITY:
    conflicts=(RUN_TRAINING,RUN_MULTI_SEED,RUN_OPTUNA,RUN_OPTUNA_CONFIRMATION,RUN_V2_TESTS,
               RUN_MIXED_CURRICULUM_SMOKE,RUN_SHORT_TRAINING,RUN_FUNCTIONAL_SMOKE,RUN_BENCHMARK,
               RUN_VIDEO,RUN_FINAL_EVALUATION,RUN_BEST_CHECKPOINT_EVALUATION)
    if any(conflicts):raise ValueError('安定性比較ではRUN_PPO_STABILITY以外の実験フラグをFalseにしてください。')
    if torch.device(DEVICE).type!='cuda' or not torch.cuda.is_available():raise RuntimeError('長時間比較はGPU runtimeで実行してください。')
    from single_pickplace.update_stability import run_update_stability
    from single_pickplace.stability_study import study_protocol,select_stability_directory
    if PPO_STABILITY_CONFIG_PATH is not None:
        if PPO_STABILITY_CONFIG_PATH=='auto':raise ValueError('旧実験からの設定自動読込は使用しません。PPO_STABILITY_CONFIG_PATH=Noneにしてください。')
        supplied=json.loads(Path(PPO_STABILITY_CONFIG_PATH).read_text())['config']
        if json.loads(json.dumps(asdict(CONFIG)))!=supplied:raise ValueError('現在のv2 CONFIGと異なる設定はこの比較へ読み込めません。')
    stability_protocol=study_protocol(CONFIG,TRAIN_BANK,VALIDATION_BANK,PHASES[0],
        training_seeds=PPO_STABILITY_TRAIN_SEEDS,selection_seeds=PPO_STABILITY_SELECTION_SEEDS,
        holdout_seeds=PPO_STABILITY_HOLDOUT_SEEDS,steps=PPO_STABILITY_STEPS,device=DEVICE,
        rollout_steps=64,eval_updates=EVALUATION_INTERVAL_UPDATES,environment_options=ENVIRONMENT_OPTIONS)
    stability_directory=select_stability_directory(stability_protocol,OUTPUT,PPO_STABILITY_DIRECTORY,[Path.cwd(),OUTPUT.parent])
    EXPERIMENT_LOGS.include_directory(stability_directory)
    print('PPO比較ディレクトリ（再開時も同じ）:',stability_directory)
    PPO_STABILITY_REPORT=run_update_stability(CONFIG,TRAIN_BANK,VALIDATION_BANK,PHASES[0],
        stability_directory,training_seeds=PPO_STABILITY_TRAIN_SEEDS,
        selection_seeds=PPO_STABILITY_SELECTION_SEEDS,holdout_seeds=PPO_STABILITY_HOLDOUT_SEEDS,
        steps=PPO_STABILITY_STEPS,device=DEVICE,rollout_steps=64,
        eval_updates=EVALUATION_INTERVAL_UPDATES,show_progress=SHOW_PROGRESS,resume=True,
        environment_options=ENVIRONMENT_OPTIONS)
    print(PPO_STABILITY_REPORT['summary'])
if RUN_PPO_STABILITY_ANALYSIS:
    from single_pickplace.stability_analysis import generate_stability_analysis,find_stability_directory
    analysis_directory=find_stability_directory(PPO_STABILITY_DIRECTORY,[OUTPUT,Path.cwd()])
    EXPERIMENT_LOGS.include_directory(analysis_directory)
    print(generate_stability_analysis(analysis_directory)['summary'])
"""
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
    from single_pickplace.experiment_logs import JsonTestResult,recorded
    @recorded('functional_tests')
    def execute_suite():return unittest.TextTestRunner(verbosity=2,resultclass=JsonTestResult).run(suite)
    result=execute_suite()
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
    n['cells'] += [md('''## CUDA上のA/B/C初期化・混合学習 統合テスト（任意）

`RUN_MIXED_CURRICULUM_SMOKE=True`のときだけ実行します。既存CUDA比較も行う場合は`RUN_V2_TESTS=True`にします。他の学習/探索/動画フラグはFalseを推奨します。

通常CONFIGとPPO設定のまま、固定評価バンクを使ってA/B/Cそれぞれ100seed（110000～110099）を検証します。評価にfallbackはありません。続いて学習seed42、64環境、rollout_steps=64、各2rollout×4Phase＝32768遷移だけ学習します。Test 1=100/0/0、Test 2=40/60/0、Test 3=30/40/30、Test 4=70/10/20。Test 1の把持のみ設定を含め、元Phaseの時間/距離設定をコピーし、本学習PHASESは変更しません。PPOのn_epochsはCONFIGの値のままで、ここでの「2更新」は2つのPPO rollout更新を意味します。

成功率によるPhase移行はこの専用経路だけ無効です。モデル/Optimizerは新規1回、その後ロード/置換しません。報酬/接触/認証は通常環境を継承し、テスト用に変更しません。CUDAなしでは自動でCPUへ落とさず停止します。数分以上かかる可能性があるためCodex側ではこの32768遷移を実行していません。

initial_state_validation/に初期状態サンプルと検証結果、mixed_curriculum_smoke/に統合レポート、rollout/PPO/performanceを保存します。CUDA個別結果はOUTPUT直下cuda_test_results.jsonです。partial JSON/JSONLは逐次保存され、最後の回収セルでZIPへ取得できます。成功率の高さは合否に使いません。生成失敗率とfallback率は別々に数値で確認してください。
'''),code('''if RUN_MIXED_CURRICULUM_SMOKE:
    if torch.device(DEVICE).type!='cuda' or not torch.cuda.is_available():
        raise RuntimeError('混合統合テストはCUDA環境で実行してください。CPUへの自動切替はしません。')
    if RUN_TRAINING or RUN_MULTI_SEED or RUN_OPTUNA or RUN_OPTUNA_CONFIRMATION or RUN_PPO_STABILITY:
        raise ValueError('統合テストでは他の学習フラグをFalseにしてください。')
    from single_pickplace.mixed_integration import validate_initial_states,run_mixed_curriculum_smoke
    INITIAL_STATE_VALIDATION=validate_initial_states(CONFIG,VALIDATION_BANK,PHASES,
        OUTPUT/'initial_state_validation',DEVICE)
    print('初期状態生成:',INITIAL_STATE_VALIDATION['by_kind'])
    MIXED_SMOKE_REPORT=run_mixed_curriculum_smoke(CONFIG,TRAIN_BANK,VALIDATION_BANK,PHASES,
        OUTPUT/'mixed_curriculum_smoke',DEVICE,environment_options=ENVIRONMENT_OPTIONS)
    print('統合テスト合否:',MIXED_SMOKE_REPORT['passed'])
    print('CUDA個別検証も含む合否:',MIXED_SMOKE_REPORT['validation_bundle_passed'])
    print('実遷移数:',MIXED_SMOKE_REPORT['transitions_by_kind'])
''')]
    n['cells'] += [md('''## 実験ログの一括取得（失敗後も実行可能）

各セルの終了/例外時にOUTPUT内の既存JSON/JSONL/CSV/checkpoint/traceをZIPへまとめます。GPU種類・torch/CUDA/SB3、テスト個別結果・CPU/GPU誤差、初期化試行/理由/残り時間、Phase継続性を追加記録します。既存PPO診断と遷移数は既存ファイルを再利用します。失敗したセルを再実行する前に、この回収セルだけを実行できます。CUDAテストはRUN_V2_TESTS=Trueで実行し、未実行/skipを合格扱いにはしません。

ランタイム切断/強制終了でColabのローカル領域が消えた場合は回収できません。ログの書込は逐次ですが、ファイル保持のためOUTPUTとZIPを適宜ダウンロードするか、設定セルでOUTPUTをマウント済みDrive配下にしてください。自動Drive認証/アップロードは行いません。メモリのallocated/reservedはPyTorchの値で、全GPUプロセス使用量とは異なります。
'''),code('''from single_pickplace.experiment_logs import export_results
RESULTS_ZIP=export_results()
print('実験結果ZIP:',RESULTS_ZIP)
from IPython.display import display,FileLink
try:
    from google.colab import files
except ImportError:
    display(FileLink(str(RESULTS_ZIP)))
else:
    files.download(str(RESULTS_ZIP))
''')]
    for i,c in enumerate(n['cells']):
        c['id']=f'v2-{i}'
        if c['cell_type']=='code':compile(''.join(c['source']),f'v2_cell_{i}','exec')
    n['metadata']['colab']={'name':DESTINATION.name}
    DESTINATION.write_text(json.dumps(n,ensure_ascii=False,indent=1)+'\n')
    return DESTINATION
if __name__=='__main__':print(build())
