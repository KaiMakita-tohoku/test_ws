"""Compare the TPE solution with a linear feasibility/expectation benchmark."""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linprog

from common import BASE, CONFIG, read, write
from offline import pairs, evaluate
from reward import GROUPS


def solve(root):
    dataset=root/'datasets'
    records=read(dataset/'dataset.json')['records']
    matrix=np.load(dataset/'features.npz')['discounted']
    selected=pairs(records,'optimization')
    ranking,explore,hacking=(matrix[p[:,0]]-matrix[p[:,1]] for p in selected)
    limits=read(CONFIG/'search_space_weights.json')
    bounds=[limits[k][:2] if k in limits else (BASE[k],BASE[k]) for k in GROUPS]
    bounds.append((1.,1.))
    result=linprog(-explore.mean(axis=0),A_ub=-np.concatenate((ranking,hacking)),
        b_ub=np.r_[np.full(len(ranking),-1.2),np.zeros(len(hacking))],bounds=bounds,method='highs')
    output=dict(success=result.success,message=result.message)
    if result.success:
        weights={k:float(x) for k,x in zip(GROUPS,result.x)}
        output.update(weights=weights,optimization=evaluate(matrix,selected,weights,records),
                      validation=evaluate(matrix,pairs(records,'validation'),weights,records))
    write(root/'linear_check.json',output)


if __name__=='__main__':
    solve(Path(sys.argv[1]))
