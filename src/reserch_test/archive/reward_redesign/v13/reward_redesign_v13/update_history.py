"""Append the extension result and v13 distance decisions to the history."""
import base64
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
path=HERE.parent/'planar_grasp_research_history.ipynb'
nb=json.loads(path.read_text())
report=(HERE/'v12_extension_analysis.md').read_text()
note=(HERE/'near_contact_analysis.md').read_text().split('| 環境・話')[0]
data=json.loads((HERE/'v12_extension_analysis.json').read_text())
evaluations=data['evaluations']
saved={k:data[k] for k in ('evaluations','continuity','rising_counts','termination_counts')}
figure=HERE/'extension_trends.png'
plot='''import json
import matplotlib.pyplot as plt
v12_extension = json.loads(DATA)
steps = sorted(map(int, v12_extension['evaluations']))
fig, axes = plt.subplots(2,3,figsize=(12,7),layout='constrained')
fields = ('mean_drive_m_s_mean','stop_fraction_mean','body_collision_rate','minimum_ee_m_mean','discounted_return_mean','normal_pickup_rate')
for ax, key in zip(axes.flat,fields):
    ax.plot(steps,[v12_extension['evaluations'][str(step)][key] for step in steps],marker='o')
    ax.set(title=key,xlabel='Transitions')
plt.show()
'''.replace('DATA',repr(json.dumps(saved)))
ids=('v13-extension','v13-extension-plot','v13-geometry')
nb['cells']=[c for c in nb['cells'] if c.get('id') not in ids]
nb['cells'].extend([
    dict(id=ids[0],cell_type='markdown',metadata={},source=(report+'\n'+note).splitlines(True)),
    dict(id=ids[1],cell_type='code',metadata={},execution_count=1,source=plot.splitlines(True),
         outputs=[dict(output_type='display_data',metadata={},data={'image/png':base64.b64encode(figure.read_bytes()).decode()})]),
    dict(id=ids[2],cell_type='markdown',metadata={},source=[
        '## v13の距離指標\n','\n','D0はv12の把持範囲距離。D1は開口幅を持つ入口を経由する。D2は指と根元をカタログ寸法で膨張させた2次元距離場。前方経由の進捗を明示し、PPOの探索条件・報酬係数は共通。\n',
        '近接11窓中6窓で貫通、指間進入0件。1件のIR窓は10 cm窓と重複していた。距離の変更で停止方策が解消するかはGPU比較で未検証。\n']),
])
path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
