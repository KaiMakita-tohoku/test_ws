"""Regression fixtures use expanded v2 sources, with immutable v1 safety witnesses."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
DESTINATION=ROOT.parent/'planar_grasp_colab_single_ppo_curriculum_v2.ipynb'
def prepare():
    sources={};packages=set()
    for path in (ROOT/'src').rglob('*.py'):
        name='.'.join(path.relative_to(ROOT/'src').with_suffix('').parts)
        if name.endswith('.__init__'):name=name[:-9];packages.add(name)
        sources[name]=path.read_text()
    before=json.loads((ROOT/'baseline/archive.json').read_text())['sources']
    original={k.replace('single_pickplace','inline_planar'):v.replace('single_pickplace','inline_planar') for k,v in before.items()}
    return sources,packages,original,original

def audit(*args):return {'default_config':json.loads((ROOT/'configs/default_config.json').read_text())}

class BundleLoader:
    # No module replacement required when tests import the expanded tree.
    def __init__(self,*args):pass
    def install(self):return self
    def uninstall(self):pass
