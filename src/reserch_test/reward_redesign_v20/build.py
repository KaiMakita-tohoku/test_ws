"""Prepare a portable v20 bundle while preserving the previous notebooks."""
import ast
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD='planar_grasp_colab_single_ppo_reward_redesign_v19.ipynb'
OUT=ROOT/OLD.replace('v19','v20')


def replace_once(source,before,after):
    assert source.count(before)==1,before
    return source.replace(before,after)


def build():
    nb=json.loads((ROOT/OLD).read_text())
    loader=''.join(nb['cells'][1]['source'])
    bundle=json.loads(ast.literal_eval(ast.parse(loader).body[1].value.args[0]))
    sources=bundle['sources']
    path='single_pickplace.transport'
    source=sources[path]
    source=replace_once(source,"self.extended_control=velocity_mode in ('qp_observed','jerk','projected','jerk_average')",
        "self.extended_control=velocity_mode in ('qp_observed','angle_observed','jerk','projected','jerk_average')")
    source=replace_once(source,"self.velocity_mode='qp' if self.extended_control else velocity_mode",
        "self.velocity_mode='angle' if velocity_mode=='angle_observed' else ('qp' if self.extended_control else velocity_mode)")
    sources[path]=source
    path='single_pickplace.reward_v19'
    source=sources[path]
    source=replace_once(source,"form='legacy',kappa=0.,**kwargs","form='legacy',kappa=0.,velocity_mode='qp_observed',**kwargs")
    source=replace_once(
        source,"super().__init__(*args,velocity_mode='qp_observed',**kwargs)",
        "super().__init__(*args,velocity_mode=velocity_mode,**kwargs)")
    source=replace_once(source,"torch.where(control_end,gamma,1.)*current",
                        "torch.where(control_end,current*gamma,current)")
    sources[path]=source
    for name in ('reward','experiment','diagnostics'):
        sources[f'single_pickplace.{name}_v20']=(HERE/f'{name}.py').read_text()
    for name,code in sources.items():
        compile(code,name,'exec')
    codes=('import json\nARCHIVE=json.loads('+repr(json.dumps(bundle))+')\n_loader={}\n'+loader.split('_loader={}\n',1)[1],
           (HERE/'cell.py').read_text())
    for index,code in enumerate(codes,1):
        compile(code, f'v20 cell {index}','exec')
        nb['cells'][index].update(source=code.splitlines(True),outputs=[],execution_count=None,id=f'v20-{index}')
    OUT.write_text(json.dumps(nb,ensure_ascii=False))


if __name__=='__main__':
    build()
