"""Execute the distributed notebook in a fresh cwd and without development imports."""
import json,os,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
nb=json.loads((ROOT.parent/'planar_grasp_colab_single_ppo_curriculum_v2.ipynb').read_text())
namespace={'__name__':'__standalone__'}
with tempfile.TemporaryDirectory() as directory:
    os.chdir(directory)
    sys.path=[p for p in sys.path if 'reserch_test' not in p]
    for i,cell in enumerate(nb['cells']):
        if cell['cell_type']!='code':continue
        source=''.join(cell['source'])
        if source.startswith('# Automatic bootstrap'):continue # Dependencies already installed in test venv.
        exec(compile(source,f'<notebook-cell-{i}>','exec'),namespace)
    flags={k:v for k,v in namespace.items() if k.startswith('RUN_')}
    assert flags and all(v is False for v in flags.values()),flags
    from single_pickplace.functional_checks import short_training_check
    result=short_training_check(namespace['CONFIG'],[],Path(directory)/'short','cpu')
    from single_pickplace.training import evaluate_component
    result.update({'standalone_without_local_modules':True,'default_flags_false':flags,
                   'short_training_success_rate_claim':False,'bootstrap_skipped':'compatible dependencies already installed'})
    from single_pickplace import env
    assert env.__file__.startswith('<reuse-bundle:'),env.__file__
    # Changed bundled source must evict stale classes; same source reuses loader.
    loader_cls=namespace['_loader']['NotebookBundleLoader'];archive=namespace['ARCHIVE']
    current=env.MixedTaskEnv
    same=loader_cls(archive['sources'],archive['packages']).install();assert same.install_report['reused']
    changed=dict(archive['sources']);changed['single_pickplace.env']+='\nBUNDLE_RELOAD_TEST=True\n'
    loader_cls(changed,archive['packages']).install()
    from single_pickplace import env as new_env
    assert new_env.MixedTaskEnv is not current and new_env.BUNDLE_RELOAD_TEST
    result['stale_module_eviction_verified']=True
(ROOT/'standalone_validation.json').write_text(json.dumps(result,indent=2));print(result)
