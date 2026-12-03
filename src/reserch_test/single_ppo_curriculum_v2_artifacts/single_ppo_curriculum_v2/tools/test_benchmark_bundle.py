"""Exercise the Colab before/after benchmark using only embedded source bundles."""
import ast,json,os,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
nb=json.loads((ROOT.parent/'planar_grasp_colab_single_ppo_curriculum_v2.ipynb').read_text())
for c in nb['cells']:
 s=''.join(c['source'])
 if c['cell_type']=='code' and s.startswith('ARCHIVE=json.loads'):
  archive=json.loads(ast.literal_eval(ast.parse(s).body[0].value.args[0]));break
namespace={};exec(archive['loader'],namespace)
namespace['NotebookBundleLoader'](archive['sources'],archive['packages']).install()
namespace['NotebookBundleLoader'](archive['baseline_sources'],archive['baseline_packages']).install()
from single_pickplace.performance import benchmark_suite
from single_pickplace.rl.planar_grasp.config import TwistConfig
c=TwistConfig(**archive['audit']['default_config'])
with tempfile.TemporaryDirectory() as d:
 os.chdir(d);sys.path=[p for p in sys.path if 'reserch_test' not in p]
 result={key:benchmark_suite(c,Path(d)/key,'cpu',package,archive['reference_samples'])
         for key,package in [('before','baseline_pickplace'),('after','single_pickplace')]}
(ROOT/'bundled_benchmark_validation.json').write_text(json.dumps(result,indent=2));print(result)
