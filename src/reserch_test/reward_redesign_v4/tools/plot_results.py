import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parents[1]
modes=('R3-stop','R4a','R4b')
keys=('stop','reach','fast','fast_brake','low_tangent','high_tangent','turn','spin_collision','high_ee','away','random')
fig,ax=plt.subplots(figsize=(9,6))
for i,m in enumerate(modes):
 rows=json.loads((root/f'validation_{m}_main.json').read_text())[m]
 ax.barh(np.arange(len(keys))+(i-1)*.24,[rows[k]['horizons']['50']['mean'] for k in keys],height=.23,label=m)
ax.axvline(0,color='black',lw=.6)
ax.set_yticks(range(len(keys)),keys)
ax.set_xlabel('Mean 5 s discounted return, 20 matched seeds')
ax.legend()
fig.tight_layout()
fig.savefig(root/'safety_comparison.png',dpi=160)
