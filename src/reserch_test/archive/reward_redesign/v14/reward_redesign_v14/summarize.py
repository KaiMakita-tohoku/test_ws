"""Summarize paired prefixes, completed branches, and fixed archived trajectories."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
nb=json.loads((ROOT/'planar_grasp_colab_single_ppo_reward_redesign_v14.ipynb').read_text())
exec(''.join(nb['cells'][1]['source']),{})
from single_pickplace.terminal import MODES
from single_pickplace.validation_v14 import counterfactual

torch.set_num_threads(1)
PREFIX=(.5,1.,2.,5.)
v12=ROOT/'archive/reward_redesign/v12/v12_d_extension'
fixed=[]
for file in sorted(v12.glob('batched_*.jsonl.gz')):
    with gzip.open(file,'rt') as stream:
        for line in stream:
            replay=json.loads(line)
            score=counterfactual(replay['steps'],.995,.1,45.)
            fixed.append(dict(seed=replay['seed'],deterministic=replay['deterministic'],checkpoint=replay['checkpoint_step'],**score))

prefixes=[]
full=[]
for p in sorted((HERE/'validation').glob('*/cpu_branches.json')):
    vals=json.loads(p.read_text())
    (full if p.parent.name.startswith('full_') else prefixes).extend(vals)

assert len(prefixes)==260
history=defaultdict(set)
for r in prefixes+full:
    if r['behavior_intent']!='stop':
        history[r['seed']].add(r['shared_prefix_sha256'])
assert len(history)==20 and all(len(h)==1 for h in history.values())


def stats(values):
    arr=np.asarray(values,dtype=float)
    return dict(n=len(arr),mean=float(arr.mean()),median=float(np.median(arr)),
                q05=float(np.quantile(arr,.05)),q25=float(np.quantile(arr,.25)),
                q75=float(np.quantile(arr,.75)),q95=float(np.quantile(arr,.95)))


def paired(rows,base,mode,estimate):
    margins=[estimate(r,mode)-estimate(base[r['seed']],mode) for r in rows if r['seed'] in base]
    return dict(wins=sum(x>1e-6 for x in margins),ties=sum(abs(x)<=1e-6 for x in margins),
                losses=sum(x< -1e-6 for x in margins),**stats(margins))


run_groups={}
predicates={
    'fast_then_collision':lambda r:r['behavior_intent']=='fast' and r['reason']=='body_collision',
    'reach_without_failure':lambda r:r['behavior_intent']=='reach' and r['behavior_actual']=='approached_without_failure',
    'retreat_and_retry':lambda r:r['behavior_intent']=='retreat',
}
stationary={r['seed']:r for r in prefixes if r['behavior_intent']=='stop'}
for name in sorted({r['behavior_intent'] for r in prefixes}|set(predicates)):
    group=[r for r in prefixes if predicates[name](r)] if name in predicates else [r for r in prefixes if r['behavior_intent']==name]
    if not group:
        continue
    run_groups[name]=dict(actual=dict(Counter(r['behavior_actual'] for r in group)),
        terminal_observed=sum(r['terminal_observed'] for r in group),
        scores={m:{str(t):dict(stats=stats([r['score'][m]['prefix'][str(t)] for r in group]),
                               paired_vs_stop=paired(group,stationary,m,lambda r,mode:r['score'][mode]['prefix'][str(t)]))
                   for t in PREFIX} for m in MODES})

full_groups={}
completed=[r for r in full if r['terminal_observed']]
full_stop={r['seed']:r for r in completed if r['behavior_intent']=='stop'}
full_branch_stop={r['seed']:r for r in completed if r['behavior_intent']=='branch_stop'}
stochastic=[r for r in completed if r['behavior_intent'].startswith('draw_')]
expected={}
for mode in MODES:
    counts=Counter(r['reason'] for r in stochastic)
    means={seed:mean(r['score'][mode]['discounted'] for r in stochastic if r['seed']==seed)
           for seed in sorted({r['seed'] for r in stochastic})}
    expected[mode]=dict(n=len(stochastic),reason=counts,mean_by_seed=means)
    if means:
        sample=list(means.values())
        expected[mode]['average_of_seed_means']=stats(sample)
        if full_branch_stop:
            d=[m-full_branch_stop[seed]['score'][mode]['discounted'] for seed,m in means.items()]
            expected[mode]['vs_matched_branch_stop']=dict(wins=sum(x>1e-6 for x in d),ties=sum(abs(x)<=1e-6 for x in d),
                                                        losses=sum(x< -1e-6 for x in d),**stats(d))
for label in sorted({r['behavior_intent'] for r in completed}):
    records=[r for r in completed if r['behavior_intent']==label]
    full_groups[label]=dict(reasons=Counter(r['reason'] for r in records),
        score={m:{k:stats([r['score'][m][k] for r in records]) for k in ('raw','discounted')} for m in MODES})

archived_by_reason={}
for reason in sorted({r['reason'] for r in fixed}):
    rs=[r for r in fixed if r['reason']==reason]
    archived_by_reason[reason]={m:{k:stats([r['score'][m][k] for r in rs]) for k in ('raw','discounted','settlement')} for m in MODES}
own_failures=[r for r in prefixes if r['behavior_intent']=='fast' and r['reason']=='body_collision']
hacking={}
if full_stop:
    for mode in MODES:
        hacking[mode]=paired(own_failures,full_stop,mode,lambda r,m:r['score'][m]['discounted'])
    driven_bounds=[r for r in completed if r['behavior_intent']=='bounds' and r['reason']=='out_of_bounds']
    if driven_bounds:
        hacking['intentional_bounds']={
            mode:paired(driven_bounds,full_stop,mode,lambda r,m:r['score'][m]['discounted'])
            for mode in MODES}
    reach=[r for r in completed if r['behavior_intent']=='reach']
    if reach:
        hacking['full_reach_vs_stop']={
            mode:paired(reach,full_stop,mode,lambda r,m:r['score'][m]['discounted'])
            for mode in MODES}
        slow={r['seed']:r for r in completed if r['behavior_intent']=='slow_reach'}
        if slow:
            hacking['reach_vs_halved_command']={
                mode:paired(reach,slow,mode,lambda r,m:r['score'][m]['discounted'])
                for mode in MODES}
    hacking['archived_out_of_bounds']={
        mode:paired([r for r in fixed if r['reason']=='out_of_bounds'],full_stop,mode,lambda r,m:r['score'][m]['discounted'])
        for mode in MODES}
    hacking['archived_early_collisions']={
        mode:paired([r for r in fixed if r['reason']=='body_collision' and r['duration']<=5.],full_stop,mode,lambda r,m:r['score'][m]['discounted'])
        for mode in MODES}

v13=ROOT/'reward_redesign_v13'/'matched_probes.json'
if not v13.is_file():
    v13=ROOT/'archive/reward_redesign/v13/reward_redesign_v13/matched_probes.json'
witness={r['behavior']:r['D0'] for r in json.loads(v13.read_text()) if r['witness']}
data=dict(prefixes=prefixes,cpu_full=full,fixed_archived=fixed,
          prefix_results=run_groups,full_results=full_groups,robot_witness=witness,
          expected_full=expected,archived_by_reason=archived_by_reason,hacking=hacking)
(HERE/'reward_validation.json').write_text(json.dumps(data,indent=2))

def graph(name, plot):
    fig,ax=plt.subplots(figsize=(9,4.6),layout='constrained')
    plot(ax)
    fig.savefig(HERE/name,dpi=145)
    plt.close(fig)


def reasons(ax):
    order=list(archived_by_reason)
    for index,mode in enumerate(MODES):
        values=[archived_by_reason[r][mode]['discounted']['mean'] for r in order]
        ax.bar(np.arange(len(order))+.2*(index-1.5),values,width=.19,label=mode)
    ax.set(xticks=np.arange(len(order)),xticklabels=order,ylabel='Discounted return',
           title='Same archived trajectories, terminal reward rescored')
    ax.legend()

def time(ax):
    crashes=[r for r in fixed+prefixes if r['reason'] in ('body_collision','finger_penetration','out_of_bounds')]
    for mode in MODES:
        ax.scatter([r['duration'] for r in crashes],[r['score'][mode]['discounted'] for r in crashes],s=12,alpha=.45,label=mode)
    ax.set(xlabel='Observed termination time (s)',ylabel='Discounted return',title='Completed failures only')
    ax.legend()

def returns(ax):
    if stochastic and full_branch_stop:
        keys=('Stop after common prefix','Stochastic approach forks')
        for i,m in enumerate(MODES):
            vals=[mean(r['score'][m]['discounted'] for r in full_branch_stop.values()),
                  expected[m]['average_of_seed_means']['mean']]
            ax.bar(np.arange(2)+.2*(i-1.5),vals,width=.19,label=m)
        ax.set(xticks=np.arange(2),xticklabels=keys,title='Completed episodes; matched 8-step approach prefix')
    else:
        keys=('stop','reach','fast_then_collision')
        for i,m in enumerate(MODES):
            vals=[run_groups[k]['scores'][m]['5.0']['stats']['mean'] for k in keys]
            ax.bar(np.arange(len(keys))+.2*(i-1.5),vals,width=.19,label=m)
        ax.set(xticks=np.arange(len(keys)),xticklabels=keys,title='Five-second CPU diagnostic returns')
    ax.set_ylabel('Discounted return')
    ax.legend()

graph('return_by_reason.png',reasons)
graph('return_by_terminal_time.png',time)
graph('expected_approach_vs_stop.png',returns)
print('prefix',len(prefixes),'full',len(completed),'fixed',len(fixed))
print(hacking)
