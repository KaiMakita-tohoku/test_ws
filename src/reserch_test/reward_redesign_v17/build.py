"""Embed the unchanged v16 simulator and the v17 learning modules."""
import ast
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PREVIOUS='planar_grasp_colab_single_ppo_reward_redesign_v16.ipynb'
OUTPUT=ROOT/PREVIOUS.replace('v16','v17')


def build():
    source=ROOT/PREVIOUS
    if not source.exists():
        source=ROOT/'archive/reward_redesign/v16'/PREVIOUS
    notebook=json.loads(source.read_text())
    loader=''.join(notebook['cells'][1]['source'])
    archive=json.loads(ast.literal_eval(ast.parse(loader).body[1].value.args[0]))
    for name in ('replay','sac','off_policy','diagnostics','archive_v16'):
        file=HERE/(name+'.py')
        code=file.read_text()
        compile(code,str(file),'exec')
        archive['sources'][f'single_pickplace.{name}_v17']=code
    loader='import json\nARCHIVE=json.loads('+repr(json.dumps(archive))+')\n_loader={}\n'+loader.split('_loader={}\n',1)[1]
    for i,code in ((1,loader),(2,(HERE/'cell.py').read_text())):
        compile(code,f'cell {i}','exec')
        notebook['cells'][i].update(source=code.splitlines(True),id=f'v17-{i}',outputs=[],execution_count=None)
    OUTPUT.write_text(json.dumps(notebook,ensure_ascii=False))


if __name__=='__main__':
    build()
