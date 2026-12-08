"""Append only the V12 GPU results and an embedded reproducible comparison."""
import base64
import json
from pathlib import Path

import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
history = here.parent/'planar_grasp_research_history.ipynb'
data = json.loads((here/'gpu_analysis.json').read_text())['conditions']
report = (here/'v12_gpu_analysis.md').read_text()
plot_source = """import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 2, figsize=(9, 5), layout='constrained')
fields = [('body_collision_rate', 'Collision rate'), ('stop_fraction_mean', 'Stopped fraction'),
          ('mean_drive_m_s_mean', 'Mean speed (m/s)'), ('minimum_ee_m_mean', 'Minimum EE distance (m)')]
for ax, (field, label) in zip(axes.flat, fields):
    for name, run in v12_gpu.items():
        series = sorted((int(step), metrics[field]) for step, metrics in run['evaluation'].items())
        ax.plot(*zip(*series), marker='o', label=name)
    ax.set(xlabel='Transitions', ylabel=label)
axes[0,0].legend()
"""
scope = {'v12_gpu':data}
exec(plot_source,scope)
figure = here/'v12_gpu_comparison.png'
scope['fig'].savefig(figure,dpi=145)
plt.close(scope['fig'])
nb = json.loads(history.read_text())
plot = 'import json\nv12_gpu = json.loads('+repr(json.dumps(data,ensure_ascii=False))+')\n'+plot_source+'plt.show()\n'
nb['cells'] = [cell for cell in nb['cells'] if cell.get('id') not in ('v12-gpu-analysis','v12-gpu-chart')]
nb['cells'].extend([
    dict(id='v12-gpu-analysis',cell_type='markdown',metadata={},source=report.splitlines(True)),
    dict(id='v12-gpu-chart',cell_type='code',metadata={},execution_count=1,source=plot.splitlines(True),
         outputs=[dict(output_type='display_data',metadata={},data={
             'image/png':base64.b64encode(figure.read_bytes()).decode('ascii')})]),
])
history.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
