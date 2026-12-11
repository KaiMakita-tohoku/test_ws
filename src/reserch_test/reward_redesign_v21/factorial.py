"""Fixed-trajectory distance × safety sensitivity with all other weights held."""
from pathlib import Path
import sys

import numpy as np

from common import BASE, read, write
from offline import evaluate,pairs


def grid(root):
    directory=root/'datasets'
    data=read(directory/'dataset.json')['records']
    matrix=np.load(directory/'features.npz')['discounted']
    train=pairs(data,'optimization')
    validation=pairs(data,'validation')
    distances=(.1,.4,.8,2.,4.,8.,16.)
    costs=(5.,10.,20.,30.,45.,60.)
    rows=[]
    for distance in distances:
        for safety in costs:
            weights=BASE|dict(distance=distance,safety=safety)
            rows.append(dict(distance=distance,kappa=safety,kappa_over_distance=safety/distance,
                  optimization=evaluate(matrix,train,weights,data),
                  validation=evaluate(matrix,validation,weights,data)))
    write(root/'distance_safety_grid.json',rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(1,3,figsize=(12,3.5))
    for ax, array, label in zip(axes,(
            [row['optimization']['exploration']['mean'] for row in rows],
            [row['optimization']['exploration']['p10'] for row in rows],
            [row['optimization']['hack_max'] for row in rows]),('Mean exploration Δ','P10 exploration Δ','Worst constraint violation / 60')):
        colors=ax.imshow(np.array(array).reshape(len(distances),len(costs)),origin='lower',aspect='auto')
        ax.set(xticks=range(len(costs)),xticklabels=costs,yticks=range(len(distances)),
               yticklabels=distances,xlabel='κ',ylabel='Distance weight',title=label)
        fig.colorbar(colors,ax=ax)
    fig.tight_layout()
    fig.savefig(root/'figures'/'distance_safety_grid.png')
    plt.close(fig)


if __name__=='__main__':
    grid(Path(sys.argv[1]))
