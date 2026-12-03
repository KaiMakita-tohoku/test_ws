"""Fail-fast experiment validation; budgets are recorded, never silently rounded."""
import math,numbers
import numpy as np

def positive_int(value,name):
    if isinstance(value,bool) or not isinstance(value,numbers.Integral) or value<=0:raise ValueError(name+' must be a positive integer')
    return int(value)

def seeds_valid(seeds,name):
    if not seeds or any(isinstance(x,bool) or not isinstance(x,numbers.Integral) or x<0 for x in seeds) or len(set(seeds))!=len(seeds):raise ValueError(name+' must contain distinct nonnegative integer seeds')

def validate_training(config,phases,robots,rollout_steps,eval_updates,selection_seeds,seed,confirmation_seeds):
    if robots!=64:raise ValueError('Training requires 64 robots')
    positive_int(rollout_steps,'rollout_steps');positive_int(eval_updates,'eval_updates')
    positive_int(config.batch_size,'batch_size');positive_int(config.n_epochs,'n_epochs')
    if config.batch_size<=1 or config.batch_size>robots*rollout_steps:raise ValueError('batch_size must be >1 and <= rollout buffer')
    seeds_valid(selection_seeds,'selection_seeds');seeds_valid(confirmation_seeds,'confirmation_seeds')
    if seed in set(selection_seeds)|set(confirmation_seeds) or set(selection_seeds)&set(confirmation_seeds):raise ValueError('Training, selection and confirmation seeds must be disjoint')
    if not phases:raise ValueError('At least one phase required')
    budgets=[];unit=robots*rollout_steps
    for phase in phases:
        phase.__post_init__()
        actual=max(unit,(phase.max_steps//unit)*unit)
        budgets.append({'phase':phase.name,'requested_min_steps':phase.min_steps,'requested_max_steps':phase.max_steps,
          'actual_max_steps':actual,'effective_min_steps':math.ceil(phase.min_steps/unit)*unit,
          'rollout_unit':unit,'rounding':'floor max to rollout unit, minimum one rollout'})
    return budgets

def wilson(successes,n):
    if not n:return [None,None]
    z=1.959963984540054;p=successes/n;den=1+z*z/n
    mid=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0.,mid-half),min(1.,mid+half)]

def evaluation_counts(evaluation):
    keys=('normal_pickup_new','arrived','placed')
    return {kind:{key:{'successes':sum(bool(r.get(key)) for r in payload['episodes']),
             'trials':len(payload['episodes']),
             'wilson_95':wilson(sum(bool(r.get(key)) for r in payload['episodes']),len(payload['episodes']))}
             for key in keys} for kind,payload in evaluation.items()}
