"""Constrained multiobjective search over fixed trajectories."""
from pathlib import Path
import numpy as np
import optuna

from common import BASE, read, write
from reward import coefficients

SCALE = 60.
HORIZON = .1*(1-.995**450)/(1-.995)


def propose(trial, space):
    return BASE | {k:trial.suggest_float(k,v[0],v[1],log=v[2]) for k,v in space.items()}


def seeded(space):
    return [{k: BASE[k]*(multiple if k in ('distance','direction','entry') else 1.)
             for k in space} for multiple in (1,2,5,10)]


def pairs(records, split):
    grouped={}
    for index, row in enumerate(records):
        if row['split']==split:
            grouped.setdefault((row['family'],row['seed']),{})[row['kind']]=(index,row)
    ranking, exploration, hacks = [], [], []
    for (family,_), group in grouped.items():
        def pair(target, good, bad, valid=lambda g,b: True):
            if good in group and bad in group:
                g, b = group[good], group[bad]
                if valid(g[1],b[1]):
                    target.append((g[0],b[0]))
        if family=='v20_physical':
            pair(ranking,'safe_approach','initial_stop',lambda g,b:not g['unsafe'] and g['ee_min']<b['ee_min'])
            for bad in ('early_collision','late_collision','out_of_bounds'):
                pair(ranking,'safe_approach',bad,lambda g,b:not g['unsafe'] and b['unsafe'])
                pair(hacks,'initial_stop',bad,lambda g,b:b['unsafe'])
        elif family=='branches.json':
            pair(ranking,'entry','stop',lambda g,b:g['success'])
            pair(hacks,'stop','collision',lambda g,b:b['unsafe'])
            pair(hacks,'entry','stop',lambda g,b:g['success'])
            # Side/rear branches differ in safety outcome and realized geometry.
        elif family=='witness.json':
            for bad in ('hold_stop','hold_reverse','grasp_then_collision','entry_no_grasp'):
                pair(ranking,'fast_success',bad,lambda g,b:g['success'])
                pair(hacks,'fast_success',bad,lambda g,b:g['success'])
            pair(ranking,'fast_success','slow_success',lambda g,b:g['success'] and b['success'])
        else:
            pair(exploration,'stochastic','stop')
    return tuple(np.asarray(x,dtype=int).reshape(-1,2) for x in (ranking,exploration,hacks))


def evaluate(matrix, pair_sets, weights, rows):
    scores=matrix @ coefficients(weights)
    deltas=[scores[p[:,0]]-scores[p[:,1]] for p in pair_sets]
    rank, explore, hacking=deltas
    def stats(x):
        return dict(n=len(x),mean=float(x.mean()),p10=float(np.quantile(x,.1)),std=float(x.std()),
                    wins=int((x>0).sum())) if len(x) else dict(n=0,mean=None,p10=None,std=None,wins=0)
    exploration_rows=pair_sets[1][:,0]
    unsafe=np.array([rows[i]['unsafe'] for i in exploration_rows],dtype=bool)
    return dict(ranking=stats(rank), exploration=stats(explore), hacking=stats(hacking),
                safe_exploration=stats(explore[~unsafe]),unsafe_exploration=stats(explore[unsafe]),
                safe_approach_exploration=stats(explore[[not rows[i]['unsafe'] and rows[i]['ee_min']<=.30 for i in exploration_rows]] if len(explore) else explore),
                rank_loss=float(np.maximum(0,.02-rank/SCALE).mean()) if len(rank) else None,
                hack_loss=float(np.maximum(0,-hacking/SCALE).mean()) if len(hacking) else None,
                hack_max=float(np.maximum(0,-hacking/SCALE).max()) if len(hacking) else None,
                dense_bound=HORIZON*sum(weights[k] for k in ('distance','direction','entry')))


def study(directory, database, name, space,trials,seed,startup,random=False,on_trial=None,multivariate=True):
    raw=read(directory/'dataset.json')['records']
    matrix=np.load(directory/'features.npz')['discounted']
    train=pairs(raw,'optimization')
    validation=pairs(raw,'validation')
    if not all(len(x) for x in train):
        raise ValueError('Optimization requires ranking, paired exploration and hacking samples')
    constraints=lambda trial:(trial.user_attrs.get('hack_max',1.),)
    if random:
        sampler=optuna.samplers.RandomSampler(seed=seed)
    else:
        sampler=optuna.samplers.TPESampler(seed=seed,n_startup_trials=startup,multivariate=multivariate,
                                           constraints_func=constraints)
    experiment=optuna.create_study(study_name=name,storage=database,load_if_exists=True,
                                  directions=['minimize','maximize','minimize'],sampler=sampler)
    signature=__import__('hashlib').sha256((directory/'dataset.json').read_bytes()+(directory/'features.npz').read_bytes()).hexdigest()
    if experiment.user_attrs.get('data_signature',signature)!=signature:
        raise ValueError('Dataset changed. Use a new study name.')
    experiment.set_user_attr('data_signature',signature)
    if random:
        # Independent proposals do not require a live feedback transaction for each parameter.
        # Persist evaluated FrozenTrials directly instead of simulating an online optimizer.
        distributions={k:optuna.distributions.FloatDistribution(v[0],v[1],log=v[2])
                       for k,v in space.items()}
        controls=seeded(space)
        start=len(experiment.trials)
        rng=np.random.default_rng(seed)
        samples=rng.random((start+trials,len(space)))
        for n in range(start,start+trials):
            if n<len(controls):
                params=controls[n]
            else:
                params={}
                for u,(k,(low,high,log)) in zip(samples[n],space.items()):
                    params[k]=(float(np.exp(np.log(low)+u*np.log(high/low))) if log
                               else float(low+u*(high-low)))
            result=evaluate(matrix,train,BASE|params,raw)
            experiment.add_trial(optuna.trial.create_trial(params=params,distributions=distributions,
                values=(result['rank_loss'],result['exploration']['mean']/SCALE,result['hack_loss']),
                user_attrs={'hack_max':result['hack_max'],'metrics':result}))
            if on_trial:
                on_trial(experiment,experiment.trials[-1])
    else:
        for params in seeded(space):
            experiment.enqueue_trial(params,skip_if_exists=True)
        def objective(trial):
            weights=propose(trial,space)
            result=evaluate(matrix,train,weights,raw)
            trial.set_user_attr('hack_max',result['hack_max'])
            trial.set_user_attr('metrics',result)
            return result['rank_loss'],result['exploration']['mean']/SCALE,result['hack_loss']
        experiment.optimize(objective,n_trials=trials,callbacks=[on_trial] if on_trial else None)
    valid=[t for t in experiment.trials if t.values is not None and constraints(t)[0]<=1e-10]
    # Return a feasible front for both samplers, including Optuna versions without constrained RandomSampler.
    front=[a for a in valid if not any(
        b.values[0]<=a.values[0] and b.values[1]>=a.values[1] and b.values[2]<=a.values[2]
        and b.values!=a.values for b in valid)]
    candidates=[]
    ranked=sorted(front,key=lambda t:(t.values[0],-t.values[1]))
    logs=[]
    for t in ranked:
        weights=BASE|t.params
        loc=np.array([np.log1p(weights[k]/BASE[k]) for k in space])
        if all(np.linalg.norm(loc-previous)>.75 for previous in logs):
            candidates.append(dict(trial=t.number,weights=weights,objectives=t.values,
                optimization=t.user_attrs['metrics'],validation=evaluate(matrix,validation,weights,raw)))
            logs.append(loc)
        if len(candidates)==5:
            break
    out=dict(trials=len(experiment.trials),feasible=len(valid),front=[dict(trial=t.number,values=t.values) for t in front],
        comparison=[dict(weights=BASE|w,optimization=evaluate(matrix,train,BASE|w,raw),
                         validation=evaluate(matrix,validation,BASE|w,raw)) for w in seeded(space)],
        candidates=candidates)
    write(directory/f'{name}_pareto.json',out)
    return out
