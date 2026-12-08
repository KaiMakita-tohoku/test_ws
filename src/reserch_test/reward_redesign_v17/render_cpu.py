"""Render the representative initial Gaussian trajectory without stepping the simulator."""
import json
from pathlib import Path

here=Path(__file__).resolve().parent
notebook=here.parent/'planar_grasp_colab_single_ppo_reward_redesign_v17.ipynb'
scope={}
for cell in json.loads(notebook.read_text())['cells']:
    exec(''.join(cell['source']),scope)
from single_pickplace.exploration_v16 import render_movie
result=json.loads((here/'explore_gaussian_0.json').read_text())[0]
trace=[dict(r,pose=r['position'][:3],object_world=r['obj']) for r in result['trace']]
render_movie(trace,scope['CONFIG'],here/'representative_cpu.mp4')
