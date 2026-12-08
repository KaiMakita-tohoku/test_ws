"""Append v13 GPU and v14 diagnostic evidence, leaving earlier cells intact."""
import base64
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
path=HERE.parent/'planar_grasp_research_history.ipynb'
nb=json.loads(path.read_text())
data=json.loads((HERE/'v13_analysis.json').read_text())
values={m:{k:r[k] for k in ('initial','evaluations','events','terminations','component_signs','ppo_updates')}
        for m,r in data['runs'].items()}
ids=('v14-v13-results','v14-v13-values','v14-design-result')
nb['cells']=[cell for cell in nb['cells'] if cell.get('id') not in ids]
nb['cells'].append(dict(id=ids[0],cell_type='markdown',metadata={},source=(HERE/'v13_analysis.md').read_text().splitlines(True)))
code="import json\nv13_gpu = json.loads("+repr(json.dumps(values,ensure_ascii=False))+")\n"
nb['cells'].append(dict(id=ids[1],cell_type='code',metadata={},source=code.splitlines(True),outputs=[],execution_count=None))
result=json.loads((HERE/'reward_validation.json').read_text())
design=(HERE/'expected_return_analysis.md').read_text()
figure=base64.b64encode((HERE/'expected_approach_vs_stop.png').read_bytes()).decode()
source=("from IPython.display import display, Image\n"
        "display(Image(data=__import__('base64').b64decode("+repr(figure)+")))\n")
nb['cells'].extend([
    dict(id=ids[2],cell_type='markdown',metadata={},source=design.splitlines(True)),
    dict(id='v14-expected-figure',cell_type='code',metadata={},source=source.splitlines(True),
         outputs=[dict(output_type='display_data',metadata={},data={'image/png':figure})],execution_count=1),
])
nb['cells']=[cell for i,cell in enumerate(nb['cells']) if cell.get('id')!='v14-expected-figure' or i==len(nb['cells'])-1]
path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
