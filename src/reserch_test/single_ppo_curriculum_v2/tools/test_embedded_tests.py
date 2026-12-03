"""Run portable tests from the notebook source archive, with no source tree on sys.path."""
import ast,json,sys,os,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
n=json.loads((ROOT.parent/'planar_grasp_colab_single_ppo_curriculum_v2.ipynb').read_text())
for cell in n['cells']:
 source=''.join(cell['source'])
 if cell['cell_type']=='code' and source.startswith('ARCHIVE=json.loads'):
  archive=json.loads(ast.literal_eval(ast.parse(source).body[0].value.args[0]));break
loader={};exec(archive['loader'],loader);loader['NotebookBundleLoader'](archive['sources'],archive['packages']).install()
with tempfile.TemporaryDirectory() as directory:
 os.chdir(directory);sys.path=[p for p in sys.path if 'reserch_test' not in p]
 from single_pickplace import validation_tests
 result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(validation_tests))
 report={'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
         'skipped':len(result.skipped),'skip_reasons':[reason for test,reason in result.skipped],
         'no_development_import_path':True,'successful':result.wasSuccessful()}
(ROOT/'embedded_tests_validation.json').write_text(json.dumps(report,indent=2))
if not result.wasSuccessful():raise SystemExit(1)
