"""Quantify how much the apparent mean gain depends on the exploration mixture."""
from pathlib import Path
import sys

import numpy as np

from common import BASE, read, write
from offline import pairs
from reward import coefficients


def sensitivity(root):
    directory=root/'datasets'
    data=read(directory/'dataset.json')['records']
    matrix=np.load(directory/'features.npz')['discounted']
    candidates=read(directory/'v21_weights_pareto.json')['candidates']
    output={}
    for row in [dict(trial='R20-1',weights=BASE),*candidates]:
        output[str(row['trial'])]={}
        for split in ('optimization','validation'):
            _,cases,_=pairs(data,split)
            seeds=np.asarray([data[i]['seed'] for i in cases[:,0]])
            unique=np.unique(seeds)
            values=(matrix[cases[:,0]]-matrix[cases[:,1]])@coefficients(row['weights'])
            seed_means=np.asarray([values[seeds==seed].mean() for seed in unique])
            if len(seed_means)>1:
                omit_one=(seed_means.sum()-seed_means)/(len(seed_means)-1)
                rng=np.random.default_rng(42)
                boot=rng.choice(seed_means,(5000,len(seed_means))).mean(axis=1)
                interval=np.quantile(boot,[.025,.975]).tolist()
            else:
                omit_one=np.array([np.nan])
                interval=None
            categories={}
            for family in sorted({data[i]['family'] for i in cases[:,0]}):
                select=np.asarray([data[i]['family']==family for i in cases[:,0]])
                categories[family]=dict(count=int(select.sum()),mean=float(values[select].mean()),
                    unsafe_fraction=float(np.mean([data[i]['unsafe'] for (i,_), keep in
                                                 zip(cases,select) if keep])))
            output[str(row['trial'])][split]=dict(n_trajectories=len(values),n_initial_states=len(unique),
                mean=float(values.mean()),median=float(np.median(values)),bootstrap_seed_ci95=interval,
                mean_omit_highest_seed=float(omit_one.min()) if len(unique)>1 else None,actors=categories)
    write(root/'exploration_sensitivity.json',output)


if __name__=='__main__':
    sensitivity(Path(sys.argv[1]))
