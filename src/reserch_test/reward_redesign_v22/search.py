"""Independent CPU reward replay (R) and on-policy gradient diagnostics (M)."""
import gzip
import json
from pathlib import Path
import numpy as np
import optuna
from provenance import HERE,OLD
from rewards22 import DistanceReward,DEFAULT,BASELINE
from experiment import W2,write
from reward import features,coefficients

GAMMA=.995
INGREDIENTS=('wide','signed','record','hybrid','pbrs')


def read_paths(path):
    with gzip.open(path,'rt') as f:
        raw=json.load(f)
    return {r['seed']:rows for r,rows in zip(raw['episodes'],raw['histories'],strict=True)}


def scored(rows,spec):
    model=DistanceReward(spec)
    total=0.
    initial=rows[0]['ee_distance_m']
    for k,row in enumerate(rows):
        value=float(features(row)@coefficients(W2))
        # The archived records do not always include reset observations; the
        # first observed distance seeds progress (zero progress on that step).
        if spec['form']!='baseline':
            revised=model.amount(initial,row['ee_distance_m'],row['step_elapsed'],row['task_phase'],
                                 row['reason']!='running',bool(row['cost']))
            if spec['form']!='pbrs':
                value-=5*row['broad_integral'][0]
            value+=revised
        total+=GAMMA**k*value
    return total


def replay_sets():
    p=OLD.parent/'reward_redesign_v20'
    pairs={}
    stop=read_paths(p/'physical_initial_stop.json.gz')
    for kind in ('safe_approach','approach_retreat','repeated_approach','early_collision','out_of_bounds'):
        paths=read_paths(p/f'physical_{kind}.json.gz')
        pairs[kind]=[(paths[s],stop[s]) for s in paths]
    diagnostic=OLD/'runs/stage2_diagnostics'
    stop=read_paths(diagnostic/'collection_initial_stop.json.gz')
    assert all(abs(r['base_speed'])<1e-6 and abs(r['base_angular_velocity'])<1e-6 for rows in stop.values() for r in rows)
    for horizon in (5,45):
        directory=OLD/'runs/datasets' if horizon==5 else diagnostic
        for actor in ('initial','V20-D_final'):
            paths=read_paths(directory/f'collection_{actor}_stochastic.json.gz')
            pairs[f'{actor}_{horizon}s']=[(paths[s],stop[s][:horizon*10]) for s in paths]
    witness=json.loads((p/'witness.json').read_text())
    branch=json.loads((p/'branches.json').read_text())
    assert len(set(branch['hashes'].values()))==1
    b={k:v['rows'] for k,v in branch['branch'].items()}
    first=next(i+1 for i,x in enumerate(b['entry']) if x['current_entry'])
    pairs['entry_minus_stop']=[(b['entry'][:first],b['stop'][:first])]
    pairs['transport_minus_near_stop']=[(b['entry'],b['stop'])]
    pairs['transport_minus_collision']=[(b['entry'],b['collision'])]
    pairs['transport_minus_hold']=[(witness['fast_success']['rows'],witness['hold_stop']['rows'])]
    return pairs


def prepare_replay(pairs):
    lookup={}
    for records in pairs.values():
        for pair in records:
            for rows in pair:
                if id(rows) in lookup:
                    continue
                d=np.array([r['ee_distance_m'] for r in rows])
                dt=np.array([r['step_elapsed'] for r in rows])
                end=np.array([r['reason']!='running' for r in rows])
                carry=np.array([r['task_phase']>=2 for r in rows])
                unsafe=np.array([bool(r['cost']) for r in rows])
                rewards=np.array([features(r)@coefficients(W2) for r in rows])
                orig=np.array([5*r['broad_integral'][0] for r in rows])
                lookup[id(rows)]=(d,dt,end,carry,unsafe,rewards,orig,GAMMA**np.arange(len(rows)))
    return lookup


def replay_report(pairs,spec,prepared=None):
    def total(rows):
        if prepared is None:
            return scored(rows,spec)
        d,dt,end,carry,unsafe,base,orig,discount=prepared[id(rows)]
        kind=spec['form']
        if kind=='baseline':
            return float(discount@base)
        shape=spec.get('shape','exp')
        scale=spec.get('scale',1.)
        score=(np.exp(-spec.get('beta',.5)*d*d) if shape=='exp' else
              1/(1+d/scale) if shape=='reciprocal' else np.maximum(0,1-d/scale))
        if kind=='pbrs':
            after=np.where(end|carry,0,2*score)
            return float(discount@(base+.995*after-np.r_[2*score[0],after[:-1]]))
        delta=np.r_[0,d[:-1]-d[1:]]
        record=np.minimum.accumulate(d)
        change=-np.diff(record,prepend=record[0])
        dense=2*dt*score
        factor=spec.get('progress',2.)
        repl=(dense if kind=='wide' else factor*delta if kind=='signed' else factor*change if kind=='record'
              else spec.get('dense',.2)*dense+factor*delta)
        return float(discount@(base-orig+np.where(carry|unsafe,0,repl)))
    output={}
    for name,series in pairs.items():
        values=np.array([total(a)-total(b) for a,b in series])
        output[name]=dict(mean=float(values.mean()),p10=float(np.quantile(values,.1)),n=len(values),
                          minimum=float(values.min()),maximum=float(values.max()))
    return output


def reward_search(root,trials=220):
    root.mkdir(parents=True,exist_ok=True)
    pairs=replay_sets()
    prepared=prepare_replay(pairs)
    ref={'baseline':replay_report(pairs,BASELINE,prepared)}
    for form in INGREDIENTS:
        spec=DEFAULT|{'form':form}
        ref[form]=replay_report(pairs,spec,prepared)
        a=ref[form]
        for k,series in pairs.items():
            # Check live implementation's scalar formula against the vectorized replay.
            expected=scored(series[0][0],spec)-scored(series[0][1],spec)
            got=replay_report({k:series[:1]},spec,prepared)[k]['mean']
            np.testing.assert_allclose(got,expected,atol=1e-9)
    write(root/'reward_replay.json',ref)
    storage=f'sqlite:///{(root/"studies.sqlite3").resolve()}'
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study=optuna.create_study(study_name='R',storage=storage,load_if_exists=True,
        directions=['maximize','maximize'],sampler=optuna.samplers.TPESampler(seed=42))
    # Confirm coverage of the structures before random/TPE proposals.
    for form in INGREDIENTS:
        for shape in ('exp','reciprocal','linear'):
            study.enqueue_trial({'form':form,'shape':shape,'beta':.5,'scale':1.,'progress':2.,'dense':.2},skip_if_exists=True)
    def loss(trial):
        spec=dict(form=trial.suggest_categorical('form',list(INGREDIENTS)),
            shape=trial.suggest_categorical('shape',['exp','reciprocal','linear']),
            beta=trial.suggest_float('beta',.05,2.,log=True),scale=trial.suggest_float('scale',.25,3.,log=True),
            progress=trial.suggest_float('progress',.25,5.),dense=trial.suggest_float('dense',.05,.5))
        result=replay_report(pairs,spec,prepared)
        margins=[result[k]['minimum'] for k in ('safe_approach','entry_minus_stop','transport_minus_near_stop',
                                                'transport_minus_hold','transport_minus_collision')]
        margins += [-result[k]['maximum'] for k in ('early_collision','out_of_bounds')]
        tail=min(result[k]['p10'] for k in result if k.endswith('45s'))
        trial.set_user_attr('safe_ordering',min(margins)>=0)
        return min(margins),tail
    def completed(s):
        return sum(t.state.is_finished() for t in s.get_trials(deepcopy=False))
    for target in (min(20,trials),trials):
        study.optimize(loss,n_trials=max(0,target-completed(study)))
    # Hybrid is a separate design decision, among candidates respecting the observed rankings.
    good=[t for t in study.trials if t.values and t.user_attrs['safe_ordering'] and t.params['form']=='hybrid']
    picked=max(good,key=lambda t:t.values[1]) if good else None
    selected=picked.params if picked else DEFAULT
    write(root/'selected_reward.json',dict(spec=selected,trial=picked.number if picked else None,
        evidence=replay_report(pairs,selected,prepared),
        note='CPU replay only; hybrid default if no observed-ordering-feasible hybrid'))
    write(root/'R_pareto.json',[dict(number=t.number,values=t.values,params=t.params) for t in study.best_trials])
    study.trials_dataframe().to_csv(root/'R_trials.csv',index=False)
    return selected


def mixing_search(root,rollout,checkpoint,trials=20):
    import torch
    from core import MultiPPO,MIXES,mix,flatten,gradients
    from experiment import load
    load()
    model=MultiPPO.load(checkpoint,device='cpu')
    with np.load(rollout,allow_pickle=False) as data:
        rows={k:data[k] for k in ('observations','actions','advantages','head_rewards')}
    probe=np.arange(min(256,rows['advantages'].shape[0]*rows['advantages'].shape[1]))
    obs=torch.from_numpy(flatten(rows['observations'])[probe])
    actions=torch.from_numpy(flatten(rows['actions'])[probe])
    advantage=torch.from_numpy(flatten(rows['advantages'])[probe])
    study=optuna.create_study(study_name='M',storage=f'sqlite:///{(root/"studies.sqlite3").resolve()}',
                              load_if_exists=True,directions=['maximize','maximize'],
                              sampler=optuna.samplers.TPESampler(seed=42))
    for i in range(6):
        for mode in ('always','confidence','clipped'):
            study.enqueue_trial(dict(coefficients=i,mode=mode,floor=.25,clip=5.),skip_if_exists=True)
    def objective(t):
        alpha=MIXES[t.suggest_int('coefficients',0,5)]
        mode=t.suggest_categorical('mode',['always','confidence','clipped'])
        opts=dict(alpha=list(alpha),mode=mode,floor=t.suggest_float('floor',.1,1.,log=True),
                  clip=t.suggest_float('clip',2.,8.))
        a,norm,stats=mix(rows['advantages'],rows['head_rewards'],**opts)
        result=gradients(model.policy,obs,actions,advantage,torch.from_numpy(flatten(a)[probe]))
        t.set_user_attr('gradient',result)
        t.set_user_attr('mixing',opts)
        t.set_user_attr('statistics',stats)
        rare=float(np.max(np.abs(norm[...,1:3])))
        return result['cosine'][3][5],-rare
    study.optimize(objective,n_trials=max(0,trials-sum(t.state.is_finished() for t in study.trials)))
    write(root/'M_pareto.json',[dict(number=t.number,values=t.values,settings=t.user_attrs['mixing'])
                              for t in study.best_trials])
    study.trials_dataframe().to_csv(root/'M_trials.csv',index=False)
    return study
