"""Build the self-contained v19 notebook from the preserved v18 runtime."""
import ast
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE='planar_grasp_colab_single_ppo_reward_redesign_v18.ipynb'
OUT=ROOT/BASE.replace('v18','v19')


def build():
    path=ROOT/BASE
    if not path.exists():
        path=ROOT/'archive/reward_redesign/v18'/BASE
    nb=json.loads(path.read_text())
    loader=''.join(nb['cells'][1]['source'])
    bundle=json.loads(ast.literal_eval(ast.parse(loader).body[1].value.args[0]))
    for name in ('reward','experiment','diagnostics'):
        code=(HERE/f'{name}.py').read_text()
        compile(code,name,'exec')
        bundle['sources'][f'single_pickplace.{name}_v19']=code
    codes=('import json\nARCHIVE=json.loads('+repr(json.dumps(bundle))+')\n_loader={}\n'+loader.split('_loader={}\n',1)[1],
           (HERE/'cell.py').read_text())
    for i,code in enumerate(codes,1):
        compile(code,f'v19 cell {i}','exec')
        nb['cells'][i].update(source=code.splitlines(True),outputs=[],execution_count=None,id=f'v19-{i}')
    OUT.write_text(json.dumps(nb,ensure_ascii=False))


if __name__=='__main__':
    build()
